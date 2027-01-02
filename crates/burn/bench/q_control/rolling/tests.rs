use super::*;
use crate::dqn::{Dqn, Rule};
use arbolearn::{
    rl::{Discrete, Step, Transition},
    root::Rule::Argmax,
};
use cubecl_environment::stream::StreamId;

fn same_update(actual: Update, expected: Update) {
    assert_eq!(
        (actual.step, actual.synced),
        (expected.step, expected.synced)
    );
    assert!((actual.loss - expected.loss).abs() <= 2e-5 * (1. + expected.loss.abs()));
}

fn same_weights(actual: MlpWeights, expected: &Mlp) -> Result<(), Error> {
    let expected = expected.export()?;
    assert_eq!(actual.data.len(), expected.data.len());
    for (x, y) in actual.data.into_iter().zip(expected.data) {
        assert!((x - y).abs() <= 2e-5 * (1. + y.abs()), "{x} vs {y}");
    }
    Ok(())
}

#[test]
fn dynamic_fit_restarts_and_preserves_adam_across_groups() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let a = Transition {
        observation: Discrete::new([0.5f32], [2, 0]),
        action: 2,
        info: (),
        next: Step::new(Discrete::new([-0.75], [1, 2]), 0.5),
    };
    let mut b = a.clone();
    b.action = 0;
    b.next = Step::terminal(Discrete::new([0.], []), -0.75);
    // Step four ends a pair and starts the second triple. The
    // single-step recording also covers a fit without a target copy.
    for (rule, width, sync_every) in [
        (Rule::Double, 2, 4),
        (Rule::Double, 3, 4),
        (Rule::Dqn, 1, 7),
    ] {
        let cfg = DqnConfig {
            rule,
            sync_every,
            learning_rate: 0.01,
            ..Default::default()
        };
        let model = Mlp::new(1, 7, 3, &d, 827)?;
        let initial = model.export()?;
        let mut eager = Dqn::new(model, &d, cfg)?;
        let batches = vec![
            eager.prepare_with_rule(&[&a, &b], Argmax)?,
            eager.prepare_returns(&[&b, &a], &[1.25, 0.5])?,
            eager.prepare_with_rule(&[&b, &a], Argmax)?,
            eager.prepare_returns(&[&a, &b], &[-1., 2.])?,
            eager.prepare_with_rule(&[&a, &a], Argmax)?,
            eager.prepare_with_rule(&[&a, &b], Argmax)?,
        ];
        let expected = batches
            .iter()
            .map(|batch| eager.update_prepared(batch))
            .collect::<Result<Vec<_>, _>>()?;
        assert_ne!(eager.model().export()?, eager.target().export()?);
        let mut graph = RollingReplay::record(&initial, &d, cfg, batches, width)?;
        assert_eq!(graph.0.groups.len(), 6 / width);
        assert_eq!(graph.weights(), Err(Error::Output));
        for attempt in 0..3 {
            if attempt > 0 {
                graph.defer_losses()?;
            }
            let reports = graph.fit()?;
            assert_eq!(reports.len(), expected.len());
            for (actual, &want) in reports.into_iter().zip(&expected) {
                same_update(actual, want);
            }
            same_weights(graph.weights()?, eager.model())?;
            same_weights(graph.target_weights()?, eager.target())?;
            if attempt == 0 {
                let last = graph.0.groups.last_mut().ok_or(Error::Output)?;
                let report = last.reports.pop().ok_or(Error::Output)?;
                assert_eq!(graph.fit(), Err(Error::Output));
                graph
                    .0
                    .groups
                    .last_mut()
                    .ok_or(Error::Output)?
                    .reports
                    .push(report);
            } else if attempt == 1 {
                let other = StreamId::allocate();
                if other == StreamId::current() {
                    continue;
                }
                assert!(matches!(
                    other.executes(|| graph.fit()),
                    Err(Error::Cuda(_))
                ));
            } else {
                continue;
            }
            assert_eq!(graph.weights(), Err(Error::Output));
            assert_eq!(graph.target_weights(), Err(Error::Output));
            assert_eq!(graph.values(&[]), Err(Error::Output));
        }
    }
    Ok(())
}

#[test]
fn dynamic_fit_rejects_overflow_in_the_final_segment() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let initial = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 2,
        data: vec![0.; 6],
    };
    let cfg = DqnConfig {
        learning_rate: 3. * 2f64.powi(126),
        sync_every: 2,
        ..Default::default()
    };
    let agent = Dqn::new(Mlp::from_weights(&initial, &d)?, &d, cfg)?;
    let batch = |action| {
        let row = Transition {
            observation: Discrete::new([0f32], [0, 1]),
            action,
            info: (),
            next: Step::terminal(Discrete::new([0.], []), 0.),
        };
        agent.prepare_returns(&[&row], &[1.])
    };
    // The second update only selects slot 1. The retained first
    // moment of slot 0 overflows its parameter despite a finite loss.
    let mut graph = RollingReplay::record(&initial, &d, cfg, vec![batch(0)?, batch(1)?], 1)?;
    for attempt in 0..2 {
        if attempt == 1 {
            graph.defer_losses()?;
        }
        assert_eq!(graph.fit(), Err(Error::NonFiniteLoss));
        assert_eq!(graph.weights(), Err(Error::Output));
        assert_eq!(graph.target_weights(), Err(Error::Output));
        assert_eq!(graph.values(&[]), Err(Error::Output));
    }
    Ok(())
}

#[test]
fn capture_rejects_row_changes_between_groups_without_live_successors() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let model = Mlp::new(1, 3, 2, &d, 818)?;
    let initial = model.export()?;
    let cfg = DqnConfig::default();
    let learner = Dqn::new(model, &d, cfg)?;
    let row = Transition {
        observation: Discrete::new([1f32], [0, 1]),
        action: 0,
        info: (),
        next: Step::terminal(Discrete::new([0.], []), 0.5),
    };
    for batches in [
        vec![
            learner.prepare_returns(&[&row], &[0.])?,
            learner.prepare_returns(&[&row, &row], &[1., 0.])?,
        ],
        vec![
            learner.prepare_with_rule(&[&row, &row], Argmax)?,
            learner.prepare_with_rule(&[&row], Argmax)?,
        ],
    ] {
        assert!(matches!(
            RollingReplay::record(&initial, &d, cfg, batches, 1),
            Err(Error::Dimensions)
        ));
    }
    Ok(())
}

#[test]
fn recording_rejects_a_different_successor_selector_in_a_later_group() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let model = Mlp::new(1, 3, 2, &d, 819)?;
    let initial = model.export()?;
    let config = |rule| DqnConfig {
        rule,
        ..Default::default()
    };
    let row = Transition {
        observation: Discrete::new([1f32], [0, 1]),
        action: 0,
        info: (),
        next: Step::new(Discrete::new([-1.], [1, 0]), 0.5),
    };
    let first = Dqn::new(model.clone(), &d, config(Rule::Double))?;
    let last = Dqn::new(model, &d, config(Rule::Dqn))?;
    let batches = vec![
        first.prepare_with_rule(&[&row], Argmax)?,
        last.prepare_with_rule(&[&row], Argmax)?,
    ];
    assert!(matches!(
        RollingReplay::record(&initial, &d, config(Rule::Double), batches, 1),
        Err(Error::Dimensions)
    ));
    Ok(())
}
