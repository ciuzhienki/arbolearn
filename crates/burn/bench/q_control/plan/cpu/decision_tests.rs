use super::*;
use crate::{DqnConfig, dqn::Row};
use arbolearn::rl::{Discrete, Step};

const LOSSES: [DecisionLoss; 4] = [
    DecisionLoss::Huber,
    DecisionLoss::Centered,
    DecisionLoss::Pairwise,
    DecisionLoss::Ranking,
];

#[test]
fn gradients_match_differences_including_clipped_center_and_crossed_pairs() -> Result<(), Error> {
    let groups = Groups(vec![vec![2, 1, 4], vec![3], vec![0, 5]]);
    let q = [0.32, 0.5, -2.3, 0.4, -0.47, -0.8];
    let y = [0.52, -0.75, 1.4, -0.4, 1.4, 0.78];
    for loss in LOSSES {
        let mut slopes = [0.; 6];
        let stats = groups.differentiate(loss, &q, &y, &mut slopes)?;
        let raw = q
            .iter()
            .zip(y)
            .map(|(v, t)| unit_huber(v - t).0)
            .sum::<f32>()
            / 6.;
        assert!((stats.huber - raw).abs() < 1e-6);
        let eps = 0.002;
        for (i, d) in slopes.iter().enumerate() {
            let value = |offset| {
                let mut updated = q;
                updated[i] += offset;
                groups
                    .differentiate(loss, &updated, &y, &mut [0.; 6])
                    .unwrap()
                    .objective
            };
            let numeric = (value(eps) - value(-eps)) / (2. * eps);
            assert!(
                (numeric - d).abs() < 3e-4,
                "{loss:?} slot {i}, {numeric} vs {d}"
            );
        }
    }
    Ok(())
}

#[test]
fn centering_is_local_ranking_ignores_ties_and_satisfied_margins() -> Result<(), Error> {
    let groups = Groups(vec![vec![0, 2], vec![1, 3]]);
    let y = [2., 5., 0., 5.];
    let q = [5., 1., 3., 9.];
    let mut slopes = [0.; 4];
    let stats = groups.differentiate(DecisionLoss::Ranking, &q, &y, &mut slopes)?;
    assert_eq!(stats.huber, stats.objective);
    assert_eq!(slopes, [0.25, -0.25, 0.25, 0.25]);
    groups.differentiate(DecisionLoss::Centered, &q, &y, &mut slopes)?;
    assert_eq!(slopes, [0.0625, -0.25, 0.0625, 0.25]);
    assert!(
        groups
            .differentiate(DecisionLoss::Ranking, &[f32::INFINITY; 4], &y, &mut slopes)
            .is_err()
    );
    Ok(())
}

#[test]
fn pairwise_equals_centered_inside_quadratic_region() -> Result<(), Error> {
    let groups = Groups(vec![vec![2, 0, 1], vec![3]]);
    let q = [3.2, 3.0, 2.75, 1.];
    let y = [0.1, 0.0, 0.02, 3.];
    let mut a = [0.; 4];
    let mut b = a;
    let centered = groups.differentiate(DecisionLoss::Centered, &q, &y, &mut a)?;
    let pairs = groups.differentiate(DecisionLoss::Pairwise, &q, &y, &mut b)?;
    assert!((centered.objective - pairs.objective).abs() < 1e-6);
    assert!(a.iter().zip(b).all(|(i, j)| (i - j).abs() < 1e-6));
    Ok(())
}

fn example() -> Result<(MlpSchedule, MlpWeights), Error> {
    let cfg = DqnConfig {
        sync_every: 3,
        ..DqnConfig::default()
    };
    let mut schedule = MlpSchedule::new(1, 3, cfg)?;
    let row = |slot, value| Row {
        observation: Discrete::new(vec![0.8], [2, 0]),
        action: slot,
        info: (),
        next: Step::new(Discrete::new(vec![1.1], [0, 2]), value),
    };
    let (a, b) = (row(0, -0.3), row(2, 0.9));
    for i in 0..8 {
        if i == 3 {
            schedule.push_returns(&[&b], &[1.4])?;
        } else {
            schedule.push(&[&b, &a])?;
        }
    }
    let initial = MlpWeights {
        inputs: 1,
        hidden: 2,
        outputs: 3,
        data: vec![0.1, 0.4, 0., 1., 0.2, 0., -0.3, 0.5, 0., 0.1, 0., 77., 0.],
    };
    Ok((schedule, initial))
}

#[test]
fn every_restart_keeps_both_models_moments_clock_and_tail() -> Result<(), Error> {
    let (program, initial) = example()?;
    let reference = program.fit_cpu(&initial)?;
    let plan = program.decisions()?;
    for loss in LOSSES {
        let mut fresh = plan.start(&initial, loss)?;
        let mut restored = plan.start(&initial, loss)?;
        assert!(fresh.predict(&[1., 1., 1.]).is_err());
        assert!(fresh.predict(&[f32::NAN]).is_err());
        assert_eq!(fresh.predict(&[0.8])?[1], 77.);
        for update in &reference.updates {
            restored = restored.checkpoint().resume()?;
            let step = fresh.advance()?.unwrap();
            assert_eq!(restored.advance()?, Some(step));
            if loss == DecisionLoss::Huber {
                assert_eq!(step.huber.to_bits(), update.loss.to_bits());
                assert_eq!(step.objective, step.huber);
            }
            if update.synced {
                fresh.sync();
                restored.sync();
            }
            assert_eq!(restored.completed() as u64, update.step);
            assert_eq!(fresh.models()?, restored.models()?);
        }
        assert_eq!(fresh.advance()?, None);
        assert_eq!(restored.checkpoint().resume()?.advance()?, None);
        if loss == DecisionLoss::Huber {
            assert_eq!(
                fresh.models()?,
                (reference.online.clone(), reference.target.clone())
            );
        }
    }
    Ok(())
}

#[test]
fn failed_steps_do_not_publish_partial_state_and_duplicates_are_rejected() -> Result<(), Error> {
    let (mut program, initial) = example()?;
    let plan = program.decisions()?;
    let mut run = plan.start(&initial, DecisionLoss::Huber)?;
    run.advance()?;
    let old = run.models()?;
    let last = run.state.online.weights.len() - 1;
    run.state.online.weights[last] = f32::INFINITY;
    assert!(run.advance().is_err());
    assert_eq!(run.completed(), 1);
    run.state.online.weights[last] = old.0.data[last] as f32;
    assert_eq!(run.models()?, old);
    program.batches[0].actions.taken[1] = program.batches[0].actions.taken[0];
    assert!(matches!(program.decisions(), Err(Error::DuplicateSlot)));
    Ok(())
}

#[test]
fn overflowing_adam_step_leaves_both_moments_and_clock_restartable() -> Result<(), Error> {
    let initial = MlpWeights {
        inputs: 1,
        hidden: 1,
        outputs: 1,
        data: vec![1., 0., 0., 0.],
    };
    let mut program = MlpSchedule::new(1, 1, DqnConfig::default())?;
    for (x, y) in [(0., 1.), (1., 2.), (0.5, 0.5)] {
        let row = Row {
            observation: Discrete::new(vec![x], [0]),
            action: 0,
            next: Step::terminal(Discrete::new(vec![0.], []), y),
            info: (),
        };
        program.push_returns(&[&row], &[y])?;
    }
    let plan = program.decisions()?;
    let mut run = plan.start(&initial, DecisionLoss::Huber)?;
    run.advance()?.unwrap();
    let mut reference = run.checkpoint().resume()?;
    // The head has zero slope after a zero input. A large hidden response leaves the loss finite but makes the squared head gradient overflow.
    let saved = run.state.online.weights[0];
    run.state.online.weights[0] = 1e20;
    let before = run.checkpoint();
    assert_eq!(run.advance(), Err(Error::NonFiniteLoss));
    assert!(run.predictions[0].is_finite());
    assert!(run.grad.iter().all(|v| v.is_finite()));
    assert!(run.grad.iter().any(|&v| !(v * v).is_finite()));
    assert_eq!(run.state.online, before.online);
    assert_eq!(run.state.target, before.target);
    assert_eq!(run.completed(), 1);
    run.state.online.weights[0] = saved;
    // Retry using the same scratch after the partial write, then restart.
    for _ in 0..2 {
        assert_eq!(run.advance()?, reference.advance()?);
        assert_eq!(run.state.online, reference.state.online);
        assert_eq!(run.models()?, reference.models()?);
        run = run.checkpoint().resume()?;
    }
    assert_eq!(run.completed(), 3);
    Ok(())
}
