use super::super::{CategoricalPpo, Error, Labels, LatentAction, Ppo, PpoConfig, Rng, Update};
use crate::{Device, Mlp, Network, ResidualConfig, ResidualNet, ppo::CudaDistiller};
use arbolearn::{
    rl::{
        Discrete, Step, Transition,
        training::{Learner, ReplayConfig, ReplayTrainer},
    },
    root::TrainingTargets,
};
use cubecl_environment::stream::StreamId;
use std::sync::Arc;

type Example = Transition<Discrete<[f32; 2], usize>, usize, f64, TrainingTargets<usize>>;

fn config() -> PpoConfig {
    PpoConfig {
        epochs: 2,
        batch_size: 3,
        ..PpoConfig::default()
    }
}

fn learner() -> Result<CategoricalPpo<Mlp>, Error> {
    let d = Device::cuda(0);
    CategoricalPpo::new(Mlp::new(2, 7, 4, &d, 17)?, &d, config())
}

fn rows() -> Vec<Example> {
    (0usize..7)
        .map(|i| {
            let slot = if i.is_multiple_of(2) { 2 } else { 0 };
            Transition {
                observation: Discrete::new([i as f32 * 0.11, -0.4], [slot, 1]),
                action: 1,
                next: Step::terminal(Discrete::new([0.; 2], []), -7.),
                info: TrainingTargets {
                    policy: vec![(1, 0.25), (slot, 0.75)],
                    value: Some(i as f64 * 0.1),
                },
            }
        })
        .collect()
}

fn refs<T>(data: &[T]) -> Vec<&T> {
    data.iter().collect()
}

// Independent of EpochOrder, ActorCritic::epochs and its eager adapter.
// Keep the original in-place permutation between epochs, including the short tail.
fn reference(
    agent: &mut CategoricalPpo<Mlp>,
    data: &Labels<'_>,
    rng: &mut Rng,
) -> Result<Update, Error> {
    let config = agent.config();
    let samples = data.states.len();
    let mut order: Vec<_> = (0..samples).collect();
    let mut losses = Vec::new();
    let mut steps = 0;
    let inputs = agent.model().inputs();
    let width = agent.model().outputs() - 1;
    for _ in 0..config.epochs {
        rng.shuffle(&mut order);
        for chunk in order.chunks(config.batch_size) {
            let value = agent.devices.optimize(
                &mut agent.network,
                &mut agent.optimizer,
                config.learning_rate,
                chunk.len(),
                |range, device| {
                    assert_eq!(range, 0..chunk.len());
                    let batch = data.batch(inputs, width, chunk, &device.clone().autodiff())?;
                    Ok(move |net: &Mlp| batch.loss(net, config))
                },
            )?;
            if steps == 0 {
                agent.version = Arc::new(());
            }
            losses.extend(std::iter::repeat_n(f64::from(value), chunk.len()));
            steps += 1;
        }
    }
    Ok(Update {
        samples,
        steps,
        mean_loss: losses.iter().sum::<f64>() / losses.len() as f64,
    })
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} != {b}");
}

fn same(left: &CategoricalPpo<Mlp>, right: &CategoricalPpo<Mlp>) -> Result<(), Error> {
    let a = left.model().export()?.data;
    let b = right.model().export()?.data;
    assert_eq!(a.len(), b.len());
    for (x, y) in a.into_iter().zip(b) {
        close(x, y);
    }
    Ok(())
}

#[test]
fn preflight_consumes_no_draw_or_version() -> Result<(), Error> {
    let mut agent = learner()?;
    let mut rng = Rng::new(35);
    let before = agent.model().export()?;
    let version = agent.version.clone();
    let mut session = CudaDistiller::try_from(agent.distiller(&mut rng))?;
    let mut data = rows();
    let empty: [&Example; 0] = [];
    assert_eq!(session.update(&empty), Err(Error::EmptyBatch));
    let result = StreamId::allocate().executes(|| session.update(&refs(&data)));
    assert!(matches!(result, Err(Error::Cuda(_))));
    // The final observation fails after two complete batches of valid labels.
    let last = data.last_mut().ok_or(Error::EmptyBatch)?;
    last.info.policy = vec![(0, 1.)];
    assert_eq!(session.update(&refs(&data)), Err(Error::PolicyTarget));
    data.last_mut().ok_or(Error::EmptyBatch)?.info.value = None;
    assert_eq!(session.update(&refs(&data)), Err(Error::ValueTarget));
    assert_eq!(session.submitted, 0);
    drop(session);
    assert_eq!(rng, Rng::new(35));
    assert!(Arc::ptr_eq(&version, &agent.version));
    assert_eq!(agent.model().export()?, before);
    Ok(())
}

#[test]
fn incompatible_shards_and_oversize_batches_fail_before_recording() -> Result<(), Error> {
    let d = Device::cuda(0);
    let mut a = learner()?;
    let mut rng = Rng::new(37);
    a.set_replicas(std::slice::from_ref(&d));
    assert!(matches!(
        CudaDistiller::try_from(a.distiller(&mut rng)),
        Err(Error::Dimensions)
    ));
    let huge = PpoConfig {
        batch_size: usize::MAX,
        ..config()
    };
    let mut b = CategoricalPpo::new(Mlp::new(2, 7, 4, &d, 19)?, &d, huge)?;
    assert!(matches!(
        CudaDistiller::try_from(b.distiller(&mut rng)),
        Err(Error::Dimensions)
    ));
    assert_eq!(rng, Rng::new(37));
    Ok(())
}

#[test]
fn replay_resumes_with_live_moments_and_retry_preserves_sampling() -> Result<(), Error> {
    let (mut a, mut b) = (learner()?, learner()?);
    let (mut rng, mut peer) = (Rng::new(77), Rng::new(77));
    let mut stream = ReplayTrainer::new(
        ReplayConfig {
            capacity: 7,
            warmup: 7,
            every: 1,
            updates: 4,
            batch_size: 7,
        },
        73,
    )
    .map_err(|_| Error::Dimensions)?;
    stream.extend(rows());
    let mut control = stream.clone();
    // Open the recording after one eager fit. Drop it before the last fit.
    for mode in [false, true, true, false] {
        let result = if mode {
            let mut tape = CudaDistiller::try_from(a.distiller(&mut rng))?;
            let state = stream.state();
            assert!(matches!(
                StreamId::allocate().executes(|| stream.update(&mut tape)),
                Err(Error::Cuda(_))
            ));
            assert_eq!(stream.state(), state);
            let report = stream.update(&mut tape)?;
            assert_eq!(tape.submitted, 4);
            report
        } else {
            stream.update(&mut a.distiller(&mut rng))?
        };
        let actual = result.ok_or(Error::EmptyBatch)?;
        let expected = control
            .update(&mut b.distiller(&mut peer))?
            .ok_or(Error::EmptyBatch)?;
        assert_eq!((actual.samples, actual.steps), (7, 6));
        close(actual.mean_loss, expected.mean_loss);
        assert_eq!(stream.state(), control.state());
        assert_eq!(rng, peer);
        same(&a, &b)?;
    }
    assert_eq!(stream.pending(), 0);
    Ok(())
}

#[test]
fn partial_failures_and_retries_match_independent_permutations() -> Result<(), Error> {
    let (mut a, mut b) = (learner()?, learner()?);
    let (mut rng, mut peer) = (Rng::new(91), Rng::new(91));
    let mut tape = CudaDistiller::try_from(a.distiller(&mut rng))?;
    for position in [0, 3, 6] {
        let saved = tape.owner.agent.model().export()?;
        let version = tape.owner.agent.version.clone();
        let mut expected = peer.clone();
        let mut order = [0usize, 1, 2, 3, 4, 5, 6];
        expected.shuffle(&mut order);
        let bad = *order.get(position).ok_or(Error::Dimensions)?;
        let mut data = rows();
        data.get_mut(bad).ok_or(Error::Dimensions)?.info.value = Some(1e30);
        let labels = b.labels(data.iter().map(|r| (&r.observation, &r.info)))?;
        assert_eq!(
            reference(&mut b, &labels, &mut peer),
            Err(Error::NonFiniteLoss)
        );
        assert_eq!(tape.update(&refs(&data)), Err(Error::NonFiniteLoss));
        assert_eq!(*tape.owner.rng, expected);
        assert_eq!(peer, expected);
        assert_eq!(
            Arc::ptr_eq(&version, &tape.owner.agent.version),
            position == 0
        );
        assert_eq!(tape.owner.agent.model().export()? == saved, position == 0);
        same(tape.owner.agent, &b)?;

        let good = rows();
        let labels = b.labels(good.iter().map(|r| (&r.observation, &r.info)))?;
        let target = reference(&mut b, &labels, &mut peer)?;
        let report = tape.update(&refs(&good))?;
        assert_eq!(
            (report.steps, report.samples),
            (target.steps, target.samples)
        );
        close(report.mean_loss, target.mean_loss);
        assert_eq!(*tape.owner.rng, peer);
        same(tape.owner.agent, &b)?;
    }
    assert_eq!(tape.submitted, 17);
    Ok(())
}

#[test]
fn continuous_residual_matches_public_teacher() -> Result<(), Error> {
    let device = Device::cuda(0);
    let make = || {
        let shape = ResidualConfig {
            image: [1, 2, 1],
            width: 3,
            blocks: 1,
            actions: 2,
            values: 1,
        };
        Ppo::<_, 2>::new(ResidualNet::new(shape, &device, 53)?, &device, config())
    };
    let (mut a, mut b) = (make()?, make()?);
    let (mut rng, mut peer) = (Rng::new(71), Rng::new(71));
    let mut session = CudaDistiller::try_from(a.distiller(&mut rng))?;
    let data = rows()
        .into_iter()
        .map(|r| {
            let state = r.observation.state;
            let action = LatentAction::new(state)?;
            Ok::<_, Error>(Transition {
                observation: state,
                action: action.action(),
                next: Step::terminal([0.; 2], -2.),
                info: TrainingTargets {
                    policy: vec![(action, 1.)],
                    value: r.info.value,
                },
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Tail only, exact fit, mixed and then another full fit after a tail.
    for n in [1, 3, 7, 6] {
        let batch = refs(data.get(..n).ok_or(Error::Dimensions)?);
        let report = session.update(&batch)?;
        let target = b.distiller(&mut peer).update(&batch)?;
        assert_eq!((report.samples, report.steps), (n, n.div_ceil(3) * 2));
        assert_eq!(*session.owner.rng, peer);
        close(report.mean_loss, target.mean_loss);
        let x = session.owner.agent.model().export()?;
        let y = b.model().export()?;
        assert_eq!(x.len(), y.len());
        for (l, r) in x.into_iter().zip(y) {
            close(f64::from(l), f64::from(r));
        }
    }
    assert_eq!(session.submitted, 10);
    Ok(())
}
