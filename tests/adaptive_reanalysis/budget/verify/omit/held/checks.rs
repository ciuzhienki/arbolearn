//! Synthetic cases separate evidence, model error, and the evaluation horizon.

use super::*;
use arbolearn::rl::mdp::Branch;

fn immediate(old: f64, new: f64) -> Result<Mdp> {
    Ok(Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, old)], vec![Branch::new(1., 1, new)]],
            vec![vec![], vec![]],
        ],
    )?)
}

#[test]
fn nonzero_evidence_and_skipped_pairs_never_query_another_model() -> Result<()> {
    let model = immediate(0., 1.)?;
    // Empty policies make an unintended evaluation fail.
    let empty = Vec::new();
    for (tie, raw) in [
        (Tie::None, false),
        (Tie::None, true),
        (Tie::Within, false),
        (Tie::Across, false),
        (Tie::Skipped, false),
    ] {
        let (switch, estimate) = choose(raw, tie, [&empty, &empty], &model)?;
        assert_eq!(switch, raw);
        assert!(estimate.is_none());
    }
    Ok(())
}

#[test]
fn report_a_bad_verifier_even_when_the_training_model_was_right() -> Result<()> {
    let old = vec![Some(0), None];
    let new = vec![Some(1), None];
    let policies = [&old, &new];
    let verifier = immediate(0., 0.3)?;
    let training = immediate(0.25, 0.)?;
    let truth = immediate(0.125, 0.)?;
    let seed = 17;
    assert_ne!(block_seeds(seed), block_seeds(seed ^ (1 << 62)));
    for tie in [Tie::Unreached, Tie::EqualReturns] {
        let (switch, forecast) = choose(false, tie, policies, &verifier)?;
        assert!(switch);
        let audit = diagnose(
            forecast.ok_or("missing verifier")?,
            Task::Contracts,
            seed,
            policies,
            &verifier,
            &training,
        )?;
        assert_eq!(audit.held.delta, 0.3);
        assert_eq!(audit.fitted.delta, -0.25);
        assert_eq!(audit.held.rows_cap, 4 * STEPS);
        assert_eq!(audit.held.live_cap, 2 * STEPS);
        assert_eq!(audit.held.outcomes_cap, 2 * STEPS);
        assert_eq!(audit.steps(), 4 * PAIRS as usize);
        assert_eq!(audit.draws, 0);
        // Any sample of 128 Bernoulli payments has a different mean from 0.3.
        let sampling = audit.sampled() - audit.held.delta;
        assert_ne!(sampling, 0.);
        let delta = truth.compare_policies(&old, &new, GAMMA, STEPS)?.change();
        assert_eq!(delta, -0.125);
        let bias = audit.held.delta - delta;
        assert!((sampling + bias - (audit.sampled() - delta)).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn an_improvement_after_the_horizon_cannot_break_a_tie() -> Result<()> {
    let end = STEPS + 1;
    let mut states = vec![vec![
        vec![Branch::new(1., end, 0.)],
        vec![Branch::new(1., 1, 0.)],
    ]];
    for state in 1..end {
        states.push(vec![
            vec![Branch::new(1., state + 1, f64::from(state == STEPS))],
            vec![],
        ]);
    }
    states.push(vec![vec![], vec![]]);
    let model = Mdp::new(0, states)?;
    let mut old = vec![Some(0); end];
    old.push(None);
    let mut new = old.clone();
    *new.first_mut().ok_or("missing initial action")? = Some(1);
    let (switch, estimate) = choose(false, Tie::Unreached, [&old, &new], &model)?;
    assert!(!switch);
    assert_eq!(estimate.map(|e| e.delta), Some(0.));
    let longer = model.evaluate_policy(&new, GAMMA, STEPS + 1)?;
    assert!(longer.first().is_some_and(|&v| v > 0.));
    Ok(())
}

#[test]
fn the_held_fit_uses_the_original_row_budget_and_preserves_the_search_stream() -> Result<()> {
    for (task, count) in [
        (Task::Lake, 704),
        (Task::Cliff, 2368),
        (Task::Contracts, 128),
    ] {
        let (trial, model) = task.trial_with_verifier(540_028)?;
        assert_eq!(observations(task, &model), count);
        let original = task.trial(540_028)?;
        assert_eq!(trial.root, original.root);
        assert_eq!(trial.forecast, original.forecast);
        assert_eq!(trial.verifier, original.verifier);
        assert_eq!(trial.critic, original.critic);
    }
    Ok(())
}

pub(super) fn historical(task: Task, row: &Row) {
    match (task, row.fit.seed) {
        (Task::Cliff, 8_921_074) => {
            assert_eq!(row.real_events(), [0, 1]);
            assert!(row.fit.choice.raw && !row.fit.choice.omit && row.fit.delta() > 0.);
            assert!(row.switched && row.diagnostic.is_none());
        }
        (Task::Cliff, 8_920_163) => {
            let [first, _] = row.fit.choice.blocks;
            let [_, second] = row.real_events();
            assert_eq!(first.gain, 0.);
            assert!(second >= 2);
            assert!(row.fit.choice.omit && !row.fit.choice.both && row.fit.delta() > 0.);
            assert!(row.switched && row.diagnostic.is_none());
        }
        (Task::Contracts, 8_910_180) => {
            assert!(!row.fit.choice.raw && row.fit.delta() < 0.);
            assert!(!row.switched && row.diagnostic.is_none());
        }
        _ => {}
    }
}
