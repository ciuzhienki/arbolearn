//! Measure one fixed fit without changing the network or its gradients.
//! This cannot continue an optimizer or accept a new replay.
use super::{Dqn, DqnConfig, PreparedBatch, Update};
use crate::{_capture::Recording, Device, Error, Mlp, MlpWeights};
use arbolearn::rl::Discrete;
use burn::tensor::Tensor;

/// Benchmark contract for a fresh fit. Only host copies of a completed
/// fit can leave the recording, including after an error or a retry.
pub trait Replay {
    fn fit(&mut self) -> Result<Vec<Update>, Error>;
    /// Score the completed model in place. Materialize only the legal
    /// scores on the host, with no weight export and re-upload.
    fn values(&self, observations: &[&Discrete<&[f32], usize>]) -> Result<Vec<Vec<f64>>, Error>;
    fn weights(&self) -> Result<MlpWeights, Error>;
    fn target_weights(&self) -> Result<MlpWeights, Error>;
}

pub(super) fn prepare(
    initial: &MlpWeights,
    device: &Device,
    config: DqnConfig,
    inputs: &[PreparedBatch],
) -> Result<Dqn<Mlp>, Error> {
    if *device != Device::cuda(0) {
        return Err(Error::Dimensions);
    }
    if inputs.is_empty() {
        return Err(Error::EmptyBatch);
    }
    for batch in inputs {
        batch.check_recording()?;
    }
    // Creating a learner checks all parameters and reads one status
    // from the device. Do that once, before starting stream capture.
    let initial = Dqn::new(Mlp::from_weights(initial, device)?, device, config)?;
    for batch in inputs {
        initial.compatible(batch)?;
    }
    Ok(initial)
}

type Training = (Dqn<Mlp>, Vec<Update>, Tensor<1>);

pub struct FixedReplay {
    run: Recording<Training>,
    _initial: Dqn<Mlp>,
    _batches: Vec<PreparedBatch>,
    #[cfg(feature = "cube-lt")]
    _joint: Vec<Option<Tensor<2>>>,
    complete: bool,
}

impl FixedReplay {
    fn completed(&self) -> Result<&Dqn<Mlp>, Error> {
        self.run.check_stream()?;
        self.complete
            .then_some(&self.run.output.0)
            .ok_or(Error::Output)
    }

    pub fn record(
        initial: &MlpWeights,
        device: &Device,
        config: DqnConfig,
        inputs: Vec<PreparedBatch>,
    ) -> Result<Self, Error> {
        let initial = prepare(initial, device, config, &inputs)?;
        #[cfg(feature = "cube-lt")]
        let joint = if config.rule == super::Rule::Double
            && config.sync_every > 0
            && crate::_cube::eager_cuda(device)
        {
            inputs
                .iter()
                .enumerate()
                .map(|(i, batch)| {
                    // A fresh fit may only reuse a copy made inside submit.
                    // This hint saves storage. The actual Target governs use.
                    if i > 0 && Update::new(i as u64, config.sync_every, 0.).synced {
                        return Ok(None);
                    }
                    let Some(data) = batch.data.single() else {
                        return Ok(None);
                    };
                    data.joint_rows(device)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let make = || -> Result<Training, Error> {
            // The immutable initial state pins the input buffers across replays.
            let learner = initial.clone();
            let batches = inputs.iter().collect::<Vec<_>>();
            let (learner, reports, pending) = learner.submit(
                &batches,
                crate::_adam::new_fit(),
                |_i, data, online, target| {
                    #[cfg(feature = "cube-lt")]
                    if let Some(Some(all)) = joint.get(_i) {
                        return data.joint_loss(online, target, all);
                    }
                    data.loss(online, Some(target), None)
                },
            )?;
            let losses = pending.into_vector(learner.model())?;
            Ok((learner, reports, losses))
        };
        let run = Recording::new(device, make)?;
        Ok(Self {
            run,
            _initial: initial,
            _batches: inputs,
            #[cfg(feature = "cube-lt")]
            _joint: joint,
            complete: false,
        })
    }
}

impl Replay for FixedReplay {
    fn fit(&mut self) -> Result<Vec<Update>, Error> {
        self.complete = false;
        self.run.check_stream()?;
        // SAFETY: Both the concrete Mlp and all prepared replay inputs
        // remain owned by self on the recording thread, as do the learner,
        // optimizer and detached losses. No tensor escapes from this runner.
        // Reading the loss vector waits for the graph on this stream.
        // Weight export is available only after that barrier and returns
        // host copies while the graph is idle.
        let losses = unsafe {
            self.run.read(|(_, updates, vector)| {
                let losses = vector
                    .clone()
                    .try_into_vec_as::<f32>()
                    .map_err(|_| Error::Output)?;
                if losses.len() != updates.len() || losses.is_empty() {
                    return Err(Error::Output);
                }
                if !losses.iter().all(|loss| loss.is_finite()) {
                    return Err(Error::NonFiniteLoss);
                }
                Ok(losses)
            })?
        };
        let mut reports = self.run.output.1.clone();
        for (report, loss) in reports.iter_mut().zip(losses) {
            report.loss = loss;
        }
        self.complete = true;
        Ok(reports)
    }

    fn values(&self, observations: &[&Discrete<&[f32], usize>]) -> Result<Vec<Vec<f64>>, Error> {
        // Replay may overwrite this policy's buffers after the borrow ends.
        self.completed()?
            .policy(arbolearn::root::Rule::Argmax)
            .values(observations)
    }

    fn weights(&self) -> Result<MlpWeights, Error> {
        self.completed()?.model().export()
    }

    fn target_weights(&self) -> Result<MlpWeights, Error> {
        self.completed()?.target().export()
    }
}

#[cfg(all(
    test,
    feature = "cube-lt",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
#[test]
fn recorded_joint_rows_preserve_live_order_and_skip_the_step_after_sync() -> Result<(), Error> {
    use arbolearn::rl::{Discrete, End, Step, Transition};
    use arbolearn::root::Rule::Argmax;

    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let config = DqnConfig {
        sync_every: 2,
        ..Default::default()
    };
    let model = Mlp::new(1, 7, 3, &d, 25)?;
    let initial = model.export()?;
    let mut learner = Dqn::new(model, &d, config)?;
    let live = |x, y| Transition {
        observation: Discrete::new(vec![x], [2, 1]),
        action: 2,
        info: (),
        next: Step {
            observation: Discrete::new(vec![y], [1, 2]),
            reward: 0.25,
            discount: 0.5,
            end: End::Truncated,
        },
    };
    let a = live(0.5f32, -0.5);
    let mut b = live(0.25, 0.);
    b.next = Step::terminal(Discrete::new(vec![], []), -1.);
    let c = live(-0.75, 1.25);
    let rows = [&a, &b, &c];
    let mut tracked = super::_batch::Batch::new(&rows, 1, 3, config, Argmax, &d)?;
    tracked.actions.current = tracked.actions.current.require_grad();
    assert!(tracked.joint_rows(&d)?.is_none());
    let batches = vec![
        learner.prepare_with_rule(&rows, Argmax)?,
        learner.prepare_with_rule(&[&b], Argmax)?,
        learner.prepare_with_rule(&rows, Argmax)?,
        learner.prepare_with_rule(&[&c, &a], Argmax)?,
    ];
    let expected = learner.fit_prepared(&batches)?;
    let mut graph = FixedReplay::record(&initial, &d, config, batches)?;
    let [Some(first), None, None, Some(last)] = graph._joint.as_slice() else {
        return Err(Error::Output);
    };
    assert!(!first.is_autodiff() && !last.is_autodiff());
    assert_eq!(first.dims(), [5, 1]);
    assert_eq!(last.dims(), [4, 1]);
    let values = first
        .clone()
        .try_into_vec_as::<f32>()
        .map_err(|_| Error::Output)?;
    assert_eq!(values, [0.5, 0.25, -0.75, -0.5, 1.25]);
    for _ in 0..2 {
        let actual = graph.fit()?;
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!((a.step, a.synced), (b.step, b.synced));
            assert!((a.loss - b.loss).abs() <= 2e-5 * (1. + b.loss.abs()));
        }
    }
    Ok(())
}

#[cfg(all(
    test,
    feature = "cube-lt",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
#[test]
fn joint_rows_reject_overflow_in_an_unchosen_online_successor() -> Result<(), crate::Error> {
    use crate::{
        Device, Error, Mlp, MlpWeights, Network,
        dqn::{Dqn, DqnConfig, profile::FixedReplay},
    };
    use arbolearn::{
        rl::{Discrete, Step, Transition},
        root::Rule::Argmax,
    };
    use burn::{module::Module, tensor::Tensor};

    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    // Initially h = relu(x), Q = [0, 1]. Step one moves only the first
    // output weight and bias to about -8. The frozen target stays finite.
    let initial = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 2,
        data: vec![1., 0., 0., 0., 0., 1.],
    };
    let config = DqnConfig {
        learning_rate: 8.,
        sync_every: 2,
        ..Default::default()
    };
    let mut learner = Dqn::new(Mlp::from_weights(&initial, &d)?, &d, config)?;
    let next = 2f32.powi(126);
    let row = Transition {
        observation: Discrete::new([1f32], [0, 1]),
        action: 0,
        info: (),
        next: Step::new(Discrete::new([next], [1, 0]), 0.),
    };
    let first = learner.prepare_returns(&[&row], &[-2.])?;
    let second = learner.prepare_with_rule(&[&row], Argmax)?;
    assert!(!learner.update_prepared(&first)?.synced);
    assert_eq!(learner.target().export()?, initial);
    let scores = learner
        .model()
        .valid()
        .forward(Tensor::<2>::from_data([[1f32], [next]], &d))
        .try_into_vec_as::<f32>()
        .map_err(|_| Error::Output)?;
    let [q, _, bad, best] = scores.as_slice() else {
        return Err(Error::Output);
    };
    assert!(q.is_finite() && *bad == f32::NEG_INFINITY && *best == 1.);

    let mut graph = FixedReplay::record(&initial, &d, config, vec![first, second])?;
    assert!(matches!(graph._joint.as_slice(), [None, Some(_)]));
    for _ in 0..2 {
        assert_eq!(graph.fit(), Err(Error::NonFiniteLoss));
        assert_eq!(graph.values(&[]), Err(Error::Output));
        assert_eq!(graph.weights(), Err(Error::Output));
        assert_eq!(graph.target_weights(), Err(Error::Output));
    }
    Ok(())
}
