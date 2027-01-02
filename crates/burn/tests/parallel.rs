//! Repeat with two distinct CUDA devices using `cargo test --test parallel -- --ignored`.
use arbolearn::rl::{Discrete, Step, Transition, collect_batch};
use arbolearn::rng::Rng;
use arbolearn_burn::{
    CategoricalPpo, Device, Dqn, DqnConfig, Error, Mlp, Network, Ppo, PpoConfig, default_device,
};
use arbolearn_envs::{CartPole, Pendulum, Task};
use burn::module::Module;
use burn::tensor::{Tensor, TensorData};

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 2e-4 * (1.0 + a.abs()),
        "{a} differs from {b}"
    );
}

fn outputs(model: &Mlp, device: &Device) -> Vec<f32> {
    let width = model.inputs();
    let rows = (0..width * 8).map(|i| i as f32 / 7.0 - 1.0).collect();
    model
        .valid()
        .forward(Tensor::from_data(TensorData::new(rows, [8, width]), device))
        .into_data()
        .try_into_vec::<f32>()
        .unwrap()
}

fn same(a: &Mlp, b: &Mlp, device: &Device) {
    for (x, y) in outputs(a, device).into_iter().zip(outputs(b, device)) {
        close(x.into(), y.into());
    }
}

fn replay(primary: &Device, extra: &[Device]) {
    let create = |seed| {
        Dqn::new(
            Mlp::new(2, 8, 3, primary, seed).unwrap(),
            primary,
            DqnConfig {
                sync_every: 2,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut serial = create(19);
    let mut parallel = create(19);
    parallel.set_replicas(extra);
    let samples: Vec<_> = (0..7)
        .map(|i| Transition {
            observation: Discrete::new([i as f32 / 5.0, -0.2], [2, 0]),
            action: if i % 2 == 0 { 2 } else { 0 },
            info: (),
            next: Step::new(
                Discrete::new([1.0, i as f32], [0, 1]),
                (i as f64 - 4.0) * 0.5,
            ),
        })
        .collect();
    let batch: Vec<_> = samples.iter().collect();
    let mut bad = samples[6].clone();
    bad.action = 1;
    let mut invalid = batch.clone();
    invalid[6] = &bad;
    assert!(parallel.update(&invalid).is_err());
    assert_eq!(parallel.updates(), 0);
    for len in [7, 5, 1, 6, 3, 7] {
        let a = serial.update(&batch[..len]).unwrap();
        let b = parallel.update(&batch[..len]).unwrap();
        close(a.loss.into(), b.loss.into());
        assert_eq!((a.step, a.synced), (b.step, b.synced));
        same(serial.model(), parallel.model(), primary);
        same(serial.target(), parallel.target(), primary);
        if len == 5 {
            let checkpoint = parallel.checkpoint().unwrap();
            parallel = create(93);
            parallel.restore(&checkpoint).unwrap();
        }
        if len == 6 {
            parallel.set_replicas(extra);
        }
    }
    let labels = [2., -0.5, 0., 0.75, 4., -3., 1.];
    let mut invalid = labels;
    invalid[6] = f64::MAX;
    assert_eq!(
        parallel.update_returns(&batch, &invalid),
        Err(Error::ValueTarget)
    );
    assert_eq!(serial.updates(), parallel.updates());
    for n in [7, 1, 5] {
        let a = serial.update_returns(&batch[..n], &labels[..n]).unwrap();
        let b = parallel.update_returns(&batch[..n], &labels[..n]).unwrap();
        close(a.loss.into(), b.loss.into());
        assert_eq!((a.step, a.synced), (b.step, b.synced));
        same(serial.model(), parallel.model(), primary);
        same(serial.target(), parallel.target(), primary);
    }
}

fn planning(primary: &Device, extra: &[Device]) {
    use arbolearn_burn::planning::{PolicyValue, Position, Target};
    let create = |devices: &[Device]| {
        let model = Mlp::new(3, 12, 6, primary, 29).unwrap();
        let mut agent = PolicyValue::indexed(model, 2, primary, 0.01).unwrap();
        agent.set_replicas(devices);
        agent
    };
    let mut a = create(&[]);
    let mut b = create(extra);
    let inputs: Vec<_> = (0..7).map(|i| [i as f32, 0.2, -0.1]).collect();
    let rows: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, x)| Target {
            position: Position {
                features: x,
                legal: &[3, 0, 2],
            },
            policy: if i < 4 {
                &[0.5, 0.0, 0.0, 0.5]
            } else {
                &[0.0, 0.0, 0.8, 0.2]
            },
            value: if i < 4 { &[0.25, 1.0] } else { &[-1.0, -0.1] },
        })
        .collect();
    let batch: Vec<_> = rows.iter().collect();
    for n in [7, 5, 1, 6] {
        let loss = a.update_indexed(&batch[..n]).unwrap();
        let other = b.update_indexed(&batch[..n]).unwrap();
        close(loss.into(), other.into());
        same(a.model(), b.model(), primary);
        let alternate: Vec<_> = inputs.iter().rev().take(n).map(|x| x.as_slice()).collect();
        let loss = a.update_indexed_pairs(&batch[..n], &alternate).unwrap();
        let other = b.update_indexed_pairs(&batch[..n], &alternate).unwrap();
        close(loss.into(), other.into());
        same(a.model(), b.model(), primary);
    }
}

fn on_policy(primary: &Device, extra: &[Device]) {
    let config = PpoConfig {
        epochs: 2,
        batch_size: 5,
        ..Default::default()
    };
    let discrete = |devices: &[Device]| {
        let mut p =
            CategoricalPpo::new(Mlp::new(4, 16, 3, primary, 34).unwrap(), primary, config).unwrap();
        p.set_replicas(devices);
        let mut lanes = Vec::new();
        let mut envs = [
            CartPole::default().runner(29),
            CartPole::default().runner(37),
        ];
        collect_batch(&mut envs, &mut p.policy(), 8, &mut lanes).unwrap();
        let report = p.update(&lanes, &mut Rng::new(11)).unwrap();
        assert_eq!((report.samples, report.steps), (16, 8));
        assert_eq!(
            p.update(&lanes, &mut Rng::new(11)).unwrap_err(),
            Error::StaleRollout
        );
        (p, report.mean_loss)
    };
    let (serial, loss) = discrete(&[]);
    let (parallel, loss2) = discrete(extra);
    close(loss, loss2);
    same(serial.model(), parallel.model(), primary);

    let continuous = |devices: &[Device]| {
        let mut p =
            Ppo::<_, 1>::new(Mlp::new(3, 12, 2, primary, 12).unwrap(), primary, config).unwrap();
        p.set_replicas(devices);
        let mut lanes = Vec::new();
        collect_batch(
            &mut [Pendulum::default().runner(50)],
            &mut p.policy(),
            13,
            &mut lanes,
        )
        .unwrap();
        let report = p.update(&lanes, &mut Rng::new(90)).unwrap();
        assert_eq!((report.samples, report.steps), (13, 6));
        (p, report.mean_loss)
    };
    let (serial, loss) = continuous(&[]);
    let (parallel, loss2) = continuous(extra);
    close(loss, loss2);
    same(serial.model(), parallel.model(), primary);
}

// The longest history and the longest unroll can belong to different replicas. Padding must be local to the shard and carry no loss.
fn recurrent(primary: &Device, extra: &[Device]) {
    use arbolearn::rl::Replay;
    use arbolearn_burn::latent::{Shape, Target, Trainer, Units};
    use std::num::NonZeroUsize;
    let mut buffer = Replay::new(NonZeroUsize::new(7).unwrap());
    for t in 0..7 {
        let frame = |i| Discrete::new([i as f32 * 0.1], [0, 1]);
        let a = t % 2;
        let next = if t == 6 {
            Step::terminal(Discrete::new([0.], []), 0.125)
        } else {
            Step::new(frame(t + 1), -0.0625)
        };
        buffer.push(Transition {
            observation: frame(t),
            action: a,
            next,
            info: Target {
                policy: vec![0.1, 0.9],
                value: 0.25,
            },
        });
    }
    let windows = (0..7)
        .map(|i| {
            buffer
                .sequence(i, 5, NonZeroUsize::new(3).unwrap())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let batch = windows.iter().collect::<Vec<_>>();
    let fit = |devices| {
        let units = Units {
            reward: 0.125,
            value: 0.5,
        };
        let mut learner =
            Trainer::new_with_units(Shape::gated(1, 4, 2).unwrap(), primary, 0.002, 852, units)
                .unwrap();
        learner.set_replicas(devices);
        let a = learner.update(&batch).unwrap();
        let b = learner.update(&batch[5..]).unwrap();
        (a, b, learner.snapshot().unwrap())
    };
    let (a, b, first) = fit(&[]);
    let (c, d, second) = fit(extra);
    close(a.into(), c.into());
    close(b.into(), d.into());
    for (&x, &y) in first.parameters().iter().zip(second.parameters()) {
        close(x.into(), y.into());
    }
}

#[test]
fn uneven_shards_short_batches_and_portable_optimizer() {
    let d = default_device();
    let extra = [d.clone(), d.clone()];
    replay(&d, &extra);
    on_policy(&d, &extra);
    planning(&d, &extra);
    recurrent(&d, &extra);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires two CUDA devices"]
fn two_gpus_match_one() {
    let d = Device::cuda(0);
    let extra = [Device::cuda(1)];
    replay(&d, &extra);
    on_policy(&d, &extra);
    planning(&d, &extra);
    recurrent(&d, &extra);
}
