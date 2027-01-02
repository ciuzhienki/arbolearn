//! Exercise the public inference snapshots. An empty request, a partial
//! last batch and invalid input all use the same policy checks as eager Burn.
use crate::{
    CategoricalPpo, Device, Dqn, Error, Mlp, PolicyValue, Ppo, PrepareCudaGraph, ResidualConfig,
    ResidualNet, planning::Position,
};
use arbolearn::{rl::Discrete, root::Rule};

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() < 5e-6 + 5e-5 * expected.abs(),
        "{x} != {expected}"
    );
}

#[test]
fn q_and_actor_snapshots_keep_their_masks_and_partial_batches() -> Result<(), Error> {
    let d = Device::cuda(0);
    let model = Mlp::new(2, 13, 4, &d, 7)?;
    let q = Dqn::new(model.clone(), &d, Default::default())?.policy(Rule::Argmax);
    assert!(matches!(
        q.clone().prepare_cuda_graph(0, 0),
        Err(Error::Dimensions)
    ));
    assert!(matches!(
        q.clone().prepare_cuda_graph(usize::MAX, 3),
        Err(Error::Cuda(_))
    ));
    let a = Discrete::new([1., 0.5], [2, 0, 1]);
    if !crate::_cube::eager_cuda(&d) {
        let expected = q.values(&[&a])?;
        assert!(matches!(
            q.clone().prepare_cuda_graph(0, 3),
            Err(Error::Cuda("graph capture requires eager CUDA"))
        ));
        assert_eq!(q.values(&[&a])?, expected);
        return Ok(());
    }
    let replay = q.clone().prepare_cuda_graph(0, 3)?;
    let b = Discrete::new([-0.75, 0.], [1, 0]);
    let c = Discrete::new([0., 1.], [2]);
    let bad = Discrete::new([1., -1.], [4]);
    assert!(matches!(replay.values(&[&bad]), Err(Error::ActionSlot)));
    let sequence = [&a, &b, &c, &b, &a, &c, &b];
    for n in [0, 7, 1, 3, 4, 2] {
        let rows = &sequence[..n];
        let expected = q.values(rows)?;
        let actual = replay.clone().values(rows)?;
        assert_eq!(actual.len(), expected.len());
        for (x, y) in actual.iter().zip(expected) {
            assert_eq!(x.len(), y.len());
            for (&a, b) in x.iter().zip(y) {
                close(a, b);
            }
        }
    }

    let policy = CategoricalPpo::new(model.clone(), &d, Default::default())?.policy();
    let recorded = policy.clone().prepare_cuda_graph(0, 3)?;
    let actions = recorded.predict(&sequence)?;
    assert_eq!(actions.len(), sequence.len());
    for (x, y) in actions.iter().zip(policy.predict(&sequence)?) {
        close(f64::from(x.value), f64::from(y.value));
        assert_eq!(x.probabilities.len(), y.probabilities.len());
        for (&p, q) in x.probabilities.iter().zip(y.probabilities) {
            close(p, q);
        }
    }

    let actor = Ppo::<_, 3>::new(model.with_reductions(), &d, Default::default())?.greedy();
    let recorded = actor.clone().prepare_cuda_graph(0, 3)?;
    let states = sequence.map(|o| &o.state);
    let actual = recorded.predict(&states)?;
    assert_eq!(actual.len(), states.len());
    for (x, y) in actual.iter().zip(actor.predict(&states)?) {
        close(f64::from(x.value), f64::from(y.value));
        for (a, b) in x.location.into_iter().zip(y.location) {
            close(f64::from(a), f64::from(b));
        }
    }
    Ok(())
}

#[test]
fn search_snapshot_owns_the_graph_for_both_residual_heads() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let config = ResidualConfig {
        image: [3, 5, 2],
        width: 7,
        blocks: 1,
        actions: 5,
        values: 2,
    };
    let model = ResidualNet::new(config, &d, 99)?.with_reduction_heads();
    let agent = PolicyValue::indexed(model, 2, &d, 0.001)?;
    let exact = agent.evaluator().with_batch_size(3)?;
    let graph = agent.evaluator().prepare_cuda_graph(0, 3)?;
    drop(agent);
    assert_eq!(
        graph.clone().with_batch_size(2).err(),
        Some(Error::Dimensions)
    );
    let graph = graph.with_batch_size(3)?;
    let states: Vec<_> = (0..7)
        .map(|j| {
            (0..30)
                .map(|i| ((i + 3 * j) % 17) as f32 * 0.1 - 1.)
                .collect::<Vec<_>>()
        })
        .collect();
    let mut rows: Vec<_> = states
        .iter()
        .enumerate()
        .map(|(i, x)| Position {
            features: x,
            legal: if i % 2 == 0 { &[3, 4, 1] } else { &[0, 4] },
        })
        .collect();
    for n in [7, 1, 0, 4, 6] {
        rows.rotate_left(1);
        let expected = exact.predict_indexed(&rows[..n])?;
        let actual = graph.clone().predict_indexed(&rows[..n])?;
        assert_eq!(actual.len(), n);
        for (x, y) in actual.iter().zip(expected) {
            for (&a, b) in x
                .policy
                .iter()
                .chain(&x.value)
                .zip(y.policy.into_iter().chain(y.value))
            {
                close(a, b);
            }
        }
    }
    Ok(())
}

#[test]
fn training_after_capture_keeps_frozen_weights_and_rollout_identity() -> Result<(), Error> {
    use crate::{PpoConfig, planning::Target};
    use arbolearn::rl::{Policy, Step, Transition};
    use arbolearn::rng::Rng;
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let model = Mlp::new(2, 11, 4, &d, 18)?;
    let obs = Discrete::new([0.25, -1.], [2, 0, 1]);
    let end = || Step::terminal(Discrete::new([0.; 2], []), 3.);

    let mut learner = Dqn::new(model.clone(), &d, Default::default())?;
    let q = learner.policy(Rule::Argmax).prepare_cuda_graph(0, 2)?;
    let before = q.values(&[&obs])?;
    let row = Transition {
        observation: obs.clone(),
        action: 2,
        info: (),
        next: end(),
    };
    learner.update(&[&row])?;
    assert_eq!(q.values(&[&obs])?, before);
    assert_ne!(learner.policy(Rule::Argmax).values(&[&obs])?, before);

    let mut learner = PolicyValue::indexed(model.clone(), 1, &d, 0.01)?;
    let evaluator = learner.evaluator().prepare_cuda_graph(0, 2)?;
    let position = Position {
        features: &obs.state,
        legal: &obs.actions,
    };
    let before = evaluator.predict_indexed(&[position])?;
    learner.update_indexed(&[&Target {
        position,
        policy: &[0., 0., 1.],
        value: &[0.8],
    }])?;
    assert_eq!(evaluator.predict_indexed(&[position])?, before);
    assert_ne!(learner.evaluator().predict_indexed(&[position])?, before);

    let cfg = PpoConfig {
        epochs: 1,
        ..Default::default()
    };
    let mut learner = CategoricalPpo::new(model, &d, cfg)?;
    let mut actor = learner.policy().prepare_cuda_graph(0, 2)?;
    let before = actor.predict(&[&obs])?;
    let mut rng = Rng::new(62);
    let draw = actor.act(&obs, &mut rng)?;
    let lanes = [vec![Transition {
        observation: obs.clone(),
        action: draw.action,
        info: draw.info,
        next: end(),
    }]];
    learner.update(&lanes, &mut rng)?;
    assert_eq!(actor.predict(&[&obs])?, before);
    assert_ne!(learner.policy().predict(&[&obs])?, before);
    assert_eq!(learner.update(&lanes, &mut rng), Err(Error::StaleRollout));
    Ok(())
}
