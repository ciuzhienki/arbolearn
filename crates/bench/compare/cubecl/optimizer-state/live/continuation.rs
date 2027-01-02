//! Resume a recorded group from a live learner, including its Adam history.
use super::{
    RollingReplay,
    tests::{same_update, same_weights},
};
use crate::{
    Device, Error, Mlp, MlpWeights,
    dqn::{Dqn, DqnConfig, PreparedBatch, Row, Rule},
};
use mcts::{
    rl::{Discrete, Step},
    root::Rule::Argmax,
};

const WIDTH: usize = 3;
const FIRST: [f64; WIDTH] = [0.014, 0.002, 0.009];
const NEXT: [f64; WIDTH] = [0.003, 0.018, 0.005];

fn initial() -> MlpWeights {
    MlpWeights {
        inputs: 1,
        hidden: 3,
        outputs: 2,
        data: vec![
            1., 0.5, -0.5, 0.5, 0.25, 0.5, 0.25, 0.25, 0.0625, 0.0625, 0.125, 0.125, 0.0625, 0.,
        ],
    }
}

fn config(rule: Rule, sync_every: u64) -> DqnConfig {
    DqnConfig {
        rule,
        sync_every,
        gamma: 0.75,
        learning_rate: 0.004,
    }
}

fn rows() -> [Row<[f32; 1], ()>; 2] {
    let live = Row {
        observation: Discrete::new([0.5], [0, 1]),
        action: 0,
        info: (),
        next: Step::new(Discrete::new([0.5], [1, 0]), 0.125),
    };
    let closed = Row {
        observation: Discrete::new([0.25], [1, 0]),
        action: 1,
        info: (),
        next: Step::terminal(Discrete::new([0.], []), -0.25),
    };
    [live, closed]
}

fn batches(agent: &Dqn<Mlp>) -> Result<Vec<PreparedBatch>, Error> {
    let [a, b] = rows();
    let mut c = a.clone();
    c.action = 1;
    c.next = Step::new(Discrete::new([0.25], [0]), -0.375);
    Ok(vec![
        agent.prepare_with_rule(&[&a, &b], Argmax)?,
        agent.prepare_returns(&[&b, &a], &[0.625, -0.375])?,
        agent.prepare_with_rule(&[&b, &c], Argmax)?,
        agent.prepare_with_rule(&[&a, &c], Argmax)?,
        agent.prepare_returns(&[&a, &b], &[0.25, -0.875])?,
        agent.prepare_with_rule(&[&c, &a], Argmax)?,
    ])
}

fn warm(d: &Device, cfg: DqnConfig) -> Result<Dqn<Mlp>, Error> {
    let mut agent = Dqn::new(Mlp::from_weights(&initial(), d)?, d, cfg)?;
    let [a, b] = rows();
    let prefix = agent.prepare_returns(&[&a, &b], &[-2., 2.])?;
    for rate in [0.0625, 0.03125] {
        agent
            .at_rate(rate)
            .with_target_sync(false)
            .prepared(&prefix)?;
    }
    // The online model now selects 1. At x = 0.5 the frozen scores remain [0.375, 0.3125], even on a scheduled sync boundary.
    let expected = match cfg.rule {
        Rule::Dqn => 0.40625,
        Rule::Double => 0.359375,
    };
    assert_eq!(agent.targets(&[&a])?, [expected]);
    Ok(agent)
}

fn snapshot(agent: &Dqn<Mlp>) -> Result<(u64, MlpWeights, MlpWeights), Error> {
    Ok((
        agent.updates(),
        agent.model().export()?,
        agent.target().export()?,
    ))
}

fn compare(actual: &Dqn<Mlp>, expected: &Dqn<Mlp>) -> Result<(), Error> {
    assert_eq!(actual.updates(), expected.updates());
    assert_eq!(actual.config(), expected.config());
    same_weights(actual.model().export()?, expected.model())?;
    same_weights(actual.target().export()?, expected.target())
}

fn group(
    run: &mut RollingReplay,
    actual: &mut Dqn<Mlp>,
    expected: &mut Dqn<Mlp>,
    inputs: &[PreparedBatch],
    index: usize,
    rates: [f64; WIDTH],
) -> Result<(), Error> {
    let reports = run.advance(actual, index, &rates)?;
    assert_eq!(reports.len(), WIDTH);
    let part = &inputs[index * WIDTH..(index + 1) * WIDTH];
    for ((report, batch), rate) in reports.into_iter().zip(part).zip(rates) {
        same_update(report, expected.at_rate(rate).prepared(batch)?);
    }
    compare(actual, expected)
}

fn ordinary(
    actual: &mut Dqn<Mlp>,
    expected: &mut Dqn<Mlp>,
    batch: &PreparedBatch,
) -> Result<(), Error> {
    same_update(
        actual.update_prepared(batch)?,
        expected.update_prepared(batch)?,
    );
    compare(actual, expected)
}

#[test]
fn live_groups_use_real_clocks_and_own_their_published_state()
-> Result<(), Box<dyn std::error::Error>> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    for (rule, interval) in [
        (Rule::Dqn, 1),
        (Rule::Double, 2),
        (Rule::Double, 4),
        (Rule::Dqn, 19),
    ] {
        let cfg = config(rule, interval);
        let mut actual = warm(&d, cfg)?;
        let mut expected = warm(&d, cfg)?;
        let inputs = batches(&expected)?;
        let mut run = RollingReplay::record(&initial(), &d, cfg, batches(&actual)?, WIDTH)?;
        let old = (actual.model().clone(), actual.target().clone());
        let before = snapshot(&actual)?;
        group(&mut run, &mut actual, &mut expected, &inputs, 1, FIRST)?;
        let retained = snapshot(&actual)?;
        let mut branch = actual.clone();
        let mut control = expected.clone();
        let mut original = expected.clone();
        let checkpoint = actual.checkpoint()?;

        group(&mut run, &mut actual, &mut expected, &inputs, 0, NEXT)?;
        group(&mut run, &mut actual, &mut expected, &inputs, 1, NEXT)?;
        ordinary(&mut actual, &mut expected, &inputs[2])?;
        let finished = snapshot(&actual)?;
        assert_eq!(snapshot(&branch)?, retained);
        ordinary(&mut branch, &mut control, &inputs[4])?;
        let independent = snapshot(&branch)?;

        // Restore into a model with unrelated IDs. Replay on the same recording, then hand the published moments back to ordinary Adam.
        let mut restored = Dqn::new(Mlp::new(1, 3, 2, &d, 191)?, &d, cfg)?;
        restored.restore(&checkpoint)?;
        assert_eq!(snapshot(&restored)?, retained);
        group(&mut run, &mut restored, &mut original, &inputs, 0, FIRST)?;
        ordinary(&mut restored, &mut original, &inputs[5])?;
        assert_eq!(snapshot(&actual)?, finished);
        assert_eq!(snapshot(&branch)?, independent);
        assert_eq!(old.0.export()?, before.1);
        assert_eq!(old.1.export()?, before.2);
    }
    Ok(())
}

#[test]
fn final_gradient_failure_rolls_back_the_earlier_target_copy() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let cfg = config(Rule::Double, 4);
    let mut actual = warm(&d, cfg)?;
    let mut expected = warm(&d, cfg)?;
    let good = batches(&expected)?;
    let [mut huge, _] = rows();
    huge.observation.state = [2f32.powi(80)];
    let bad = expected.prepare_returns(&[&huge, &huge], &[0., 0.])?;
    // Verify that only the last squared gradient fails, after a real target sync at global step four. Huber loss itself stays finite.
    let mut probe = expected.clone();
    assert!(!probe.at_rate(FIRST[0]).prepared(&good[0])?.synced);
    assert!(probe.at_rate(FIRST[1]).prepared(&good[1])?.synced);
    assert_eq!(
        probe.at_rate(FIRST[2]).prepared(&bad),
        Err(Error::NonFiniteLoss)
    );
    let mut inputs: Vec<_> = batches(&actual)?.into_iter().take(WIDTH).collect();
    inputs.extend(batches(&actual)?.into_iter().take(WIDTH - 1));
    inputs.push(bad);
    let mut run = RollingReplay::record(&initial(), &d, cfg, inputs, WIDTH)?;
    let before = snapshot(&actual)?;
    for _ in 0..2 {
        assert_eq!(
            run.advance(&mut actual, 1, &FIRST),
            Err(Error::NonFiniteLoss)
        );
        assert_eq!(snapshot(&actual)?, before);
    }
    group(&mut run, &mut actual, &mut expected, &good, 0, FIRST)?;
    ordinary(&mut actual, &mut expected, &good[4])
}

#[test]
fn rejected_live_inputs_do_not_change_the_learner_or_poison_the_graph() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let cfg = config(Rule::Double, 3);
    let mut actual = warm(&d, cfg)?;
    let mut expected = warm(&d, cfg)?;
    let inputs = batches(&expected)?;
    let mut run = RollingReplay::record(&initial(), &d, cfg, batches(&actual)?, WIDTH)?;
    let mut fresh = Dqn::new(Mlp::from_weights(&initial(), &d)?, &d, cfg)?;
    assert!(run.advance(&mut fresh, 0, &FIRST).is_err());
    assert_eq!(fresh.updates(), 0);
    let mut other = warm(&d, config(Rule::Dqn, 3))?;
    let mut reduced = Dqn::new(
        Mlp::from_weights(&initial(), &d)?.with_reductions(),
        &d,
        cfg,
    )?;
    reduced.update_prepared(&inputs[1])?;
    let mut wider = Dqn::new(Mlp::new(1, 7, 2, &d, 37)?, &d, cfg)?;
    wider.update_prepared(&inputs[1])?;
    for invalid in [&mut reduced, &mut other, &mut wider] {
        let before = snapshot(invalid)?;
        assert!(run.advance(invalid, 0, &FIRST).is_err());
        assert_eq!(snapshot(invalid)?, before);
    }
    let before = snapshot(&actual)?;
    assert!(run.advance(&mut actual, 2, &FIRST).is_err());
    assert!(run.advance(&mut actual, 0, &FIRST[..2]).is_err());
    for last in [f64::NAN, 2048.] {
        assert!(run.advance(&mut actual, 0, &[0.01, 0.02, last]).is_err());
    }
    assert_eq!(snapshot(&actual)?, before);
    group(&mut run, &mut actual, &mut expected, &inputs, 0, NEXT)
}

#[test]
fn target_clock_is_independent_of_the_shared_adam_clock() -> Result<(), Error> {
    use burn::{
        module::{Module, ModuleVisitor, Param},
        optim::{AdamState, AdaptiveMomentumState, ModuleOptimizer},
        tensor::Tensor,
    };
    struct Clock<'a> {
        optimizer: &'a mut ModuleOptimizer,
        time: usize,
        remaining: usize,
    }
    impl ModuleVisitor for Clock<'_> {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            if self.remaining == 0 {
                return;
            }
            let state: &AdamState<D> = self.optimizer.parameter_state(p).unwrap();
            let a = &state.momentum;
            let modified = AdamState::new(AdaptiveMomentumState::new(
                self.time,
                a.moment_1.clone(),
                a.moment_2.clone(),
            ));
            assert!(self.optimizer.replace_parameter_state(p, modified).is_ok());
            self.remaining -= 1;
        }
    }

    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let cfg = config(Rule::Double, 5);
    let mut actual = warm(&d, cfg)?;
    let mut expected = warm(&d, cfg)?;
    let inputs = batches(&expected)?;
    let mut run = RollingReplay::record(&initial(), &d, cfg, batches(&actual)?, WIDTH)?;
    // One lagging slot, then overflows on the final step of the group.
    for (time, remaining, err) in [
        (1, 1, Error::Dimensions),
        (0, 4, Error::Dimensions),
        (usize::MAX - 2, 4, Error::InvalidInterval),
        (i32::MAX as usize - 2, 4, Error::Dimensions),
    ] {
        let mut invalid = actual.clone();
        let mut clock = Clock {
            optimizer: &mut invalid.optimizer,
            time,
            remaining,
        };
        invalid.online.visit(&mut clock);
        assert_eq!(clock.remaining, 0);
        let before = snapshot(&invalid)?;
        assert_eq!(run.advance(&mut invalid, 1, &NEXT), Err(err));
        assert_eq!(snapshot(&invalid)?, before);
    }
    actual.updates = u64::MAX - 2;
    let before = snapshot(&actual)?;
    assert_eq!(
        run.advance(&mut actual, 0, &FIRST),
        Err(Error::InvalidInterval)
    );
    assert_eq!(snapshot(&actual)?, before);
    // Global step 10 syncs the target. Adam bias correction uses step 3.
    actual.updates = 9;
    expected.updates = 9;
    group(&mut run, &mut actual, &mut expected, &inputs, 0, NEXT)?;
    group(&mut run, &mut actual, &mut expected, &inputs, 1, FIRST)?;
    ordinary(&mut actual, &mut expected, &inputs[0])
}
