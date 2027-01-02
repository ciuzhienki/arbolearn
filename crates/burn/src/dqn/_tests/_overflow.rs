//! The second gradient is zero on the coordinate that overflows.
use super::*;
use crate::MlpWeights;

fn config() -> DqnConfig {
    DqnConfig {
        learning_rate: 3. * 2f64.powi(126),
        sync_every: 2,
        ..Default::default()
    }
}

fn learner() -> Result<Dqn<Mlp>, Error> {
    let d = device();
    let initial = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 2,
        data: vec![0.; 6],
    };
    Dqn::new(Mlp::from_weights(&initial, &d)?, &d, config())
}

fn prepare(agent: &Dqn<Mlp>, action: usize) -> Result<PreparedBatch, Error> {
    repeated::<1>(agent, action)
}

fn repeated<const N: usize>(agent: &Dqn<Mlp>, action: usize) -> Result<PreparedBatch, Error> {
    let row = Transition {
        observation: Discrete::new([0f32], [0, 1]),
        action,
        info: (),
        next: Step::terminal(Discrete::new([0.], []), 0.),
    };
    agent.prepare_returns(&[&row; N], &[1.; N])
}

fn same(a: &Dqn<Mlp>, b: &Dqn<Mlp>) -> Result<(), Error> {
    assert_eq!(a.updates(), b.updates());
    assert_eq!(a.model().export()?, b.model().export()?);
    assert_eq!(a.target().export()?, b.target().export()?);
    Ok(())
}

#[test]
fn finite_losses_cannot_commit_an_overflowing_momentum_update() -> Result<(), Error> {
    let mut candidate = learner()?;
    let mut reference = learner()?;
    let a = prepare(&candidate, 0)?;
    let b = prepare(&candidate, 1)?;
    // Each selected action has score zero, loss 1/2 and derivative -1.
    // Retained momentum adds to bias 0 again on the second step even though replay now selects action 1.
    assert_eq!(candidate.fit_prepared([&a, &b]), Err(Error::NonFiniteLoss));
    same(&candidate, &reference)?;
    for agent in [&mut candidate, &mut reference] {
        let one = agent.update_prepared(&a)?;
        assert_eq!(one.loss, 0.5);
        assert!(!one.synced);
    }
    same(&candidate, &reference)?;
    assert_eq!(candidate.update_prepared(&b), Err(Error::NonFiniteLoss));
    same(&candidate, &reference)?;
    // Committing the rejected moments would now move the second bias by a different amount.
    for agent in [&mut candidate, &mut reference] {
        let two = agent.at_rate(0.01).prepared(&b)?;
        assert_eq!(two.loss, 0.5);
        assert!(two.synced);
    }
    same(&candidate, &reference)
}

#[test]
fn restored_moments_survive_replica_overflow() -> Result<(), Box<dyn std::error::Error>> {
    let mut reference = learner()?;
    let mut candidate = learner()?;
    // Two identical rows give each logical device half of the same gradient.
    candidate.set_replicas(&[device()]);
    let a = repeated::<2>(&candidate, 0)?;
    let b = repeated::<2>(&candidate, 1)?;
    assert_eq!(b.data.batches().len(), 2);
    assert_eq!(candidate.fit_prepared([&a, &b]), Err(Error::NonFiniteLoss));
    same(&candidate, &reference)?;

    // Resume with a different partition. Only the restored first moment can overflow bias 0 when action 1 is selected.
    let first = prepare(&reference, 0)?;
    let second = prepare(&reference, 1)?;
    assert!(!reference.update_prepared(&first)?.synced);
    candidate.restore(&reference.checkpoint()?)?;
    same(&candidate, &reference)?;
    assert_eq!(candidate.update_prepared(&b), Err(Error::NonFiniteLoss));
    same(&candidate, &reference)?;

    let expected = reference.at_rate(0.01).prepared(&second)?;
    assert_eq!(candidate.at_rate(0.01).prepared(&b)?, expected);
    assert!(expected.synced);
    same(&candidate, &reference)?;
    Ok(())
}

#[cfg(all(
    feature = "cuda-graph",
    feature = "cube-loss",
    feature = "cube-adam",
    not(feature = "cpu")
))]
#[test]
fn public_cuda_step_can_retry_after_a_failed_parameter_check() -> Result<(), Error> {
    use crate::{CudaUpdate, PrepareCudaUpdate};
    if !crate::_cube::eager_cuda(&device()) {
        return Ok(());
    }
    let mut reference = learner()?;
    let mut candidate = learner()?;
    let a = prepare(&candidate, 0)?;
    let b = prepare(&candidate, 1)?;
    let mut graph = candidate.prepare_cuda_update(&a)?;
    let rate = config().learning_rate;
    // Bias 0 overflows on the middle step, which only observes bias 1.
    // A final small step cannot detect that overflow from its own objective.
    assert_eq!(
        graph.fit(&mut candidate, &[(&a, rate), (&b, rate), (&b, 0.01)]),
        Err(Error::NonFiniteLoss)
    );
    same(&candidate, &reference)?;
    let one = reference.update_prepared(&a)?;
    assert_eq!(graph.update(&mut candidate, &a, rate)?, one);
    assert_eq!(
        graph.update(&mut candidate, &b, rate),
        Err(Error::NonFiniteLoss)
    );
    same(&candidate, &reference)?;
    let two = reference.at_rate(0.01).prepared(&b)?;
    assert!(two.synced);
    assert_eq!(graph.update(&mut candidate, &b, 0.01)?, two);
    same(&candidate, &reference)?;
    let retry = [(&b, 0.02), (&b, 0.03)];
    let reports = graph.fit(&mut candidate, &retry)?;
    for (report, (batch, rate)) in reports.iter().zip(retry) {
        assert_eq!(*report, reference.at_rate(rate).prepared(batch)?);
    }
    same(&candidate, &reference)
}

#[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#[test]
fn recorded_overflow_cannot_export_either_model() -> Result<(), Error> {
    use super::super::profile::Replay;
    if !crate::_cube::eager_cuda(&device()) {
        return Ok(());
    }
    let agent = learner()?;
    let initial = agent.model().export()?;
    let mut graph = super::super::profile::FixedReplay::record(
        &initial,
        &device(),
        config(),
        vec![prepare(&agent, 0)?, prepare(&agent, 1)?],
    )?;
    for _ in 0..2 {
        assert_eq!(graph.fit(), Err(Error::NonFiniteLoss));
        assert_eq!(graph.weights(), Err(Error::Output));
        assert_eq!(graph.target_weights(), Err(Error::Output));
    }
    Ok(())
}
