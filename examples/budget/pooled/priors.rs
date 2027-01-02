//! Cross search dynamics with the source of the prior. See docs/performance/budget/prior-cross-protocol.md.

use super::{Fit, Frozen, Result, Task, calibrated_priors, freeze, panels, sample};
use std::fmt::Write;

fn differences(a: &[Vec<f64>], b: &[Vec<f64>]) -> (usize, f64) {
    assert_eq!(a.len(), b.len());
    let mut rows = 0;
    let mut distance = 0.;
    for (left, right) in a.iter().zip(b) {
        assert_eq!(left.len(), right.len());
        let mut changed = false;
        for (&x, &y) in left.iter().zip(right) {
            changed |= x.to_bits() != y.to_bits();
            distance += (x - y).abs();
        }
        rows += usize::from(changed);
    }
    (rows, distance * 0.5)
}

fn cross(fit: &Fit, refreshed: &[Vec<f64>]) -> Result<[[Frozen; 2]; 4]> {
    let [a8, a128, ab8, ab128] = fit.baselines()?;
    let prior = freeze(&fit.fitted, &fit.critic, refreshed)?;
    let both = freeze(&fit.pooled, &fit.critic, refreshed)?;
    Ok([[a8, a128], [ab8, ab128], prior, both])
}

fn record(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let refreshed = calibrated_priors(&fit.pooled, &fit.critic, trust)?;
    let (rows, tv) = differences(&fit.priors, &refreshed);
    if task == Task::Contracts {
        // Only forced actions see a different immediate payment. Opening a contract always pays zero.
        assert_eq!(rows, 0);
    }

    let cells = cross(&fit, &refreshed)?;
    let [base, model, prior, both] = &cells;
    if rows == 0 {
        assert_eq!(base, prior);
        assert_eq!(model, both);
    }
    let [short, _] = base;
    let roots = short.work.initial_rows;
    let mut line = format!(
        "prior_cross_fit,{panel},{task:?},{seed},{trust},{},{},{roots},{},{rows},{tv}",
        a.draws, b.draws, fit.added
    );
    for policy in cells.iter().flatten() {
        assert_eq!(policy.work.initial_rows, roots);
        write!(line, ",{}", policy.work.recurrent_rows)?;
    }
    let mut scores = super::PolicyScores::new(&scenario.task);
    for policy in cells.iter().flatten() {
        write!(line, ",{}", scores.get(policy)?)?;
    }
    for [short, long] in &cells {
        write!(line, ",{}", short.changes(long))?;
    }
    for (left, right) in [
        (base, model),
        (base, prior),
        (base, both),
        (model, prior),
        (model, both),
        (prior, both),
    ] {
        for (x, y) in left.iter().zip(right) {
            write!(line, ",{}", x.changes(y))?;
        }
    }
    println!("{line}");
    Ok(())
}

pub(crate) fn experiment() -> Result<()> {
    println!(concat!(
        "prior_cross_fit,panel,task,seed,trust,draws_a,draws_b,roots,added_outcomes,prior_rows,prior_tv_sum,",
        "base8_rows,base128_rows,model8_rows,model128_rows,prior8_rows,prior128_rows,both8_rows,both128_rows,",
        "base8_j,base128_j,model8_j,model128_j,prior8_j,prior128_j,both8_j,both128_j,",
        "base_changes,model_changes,prior_changes,both_changes,",
        "base_model_changed8,base_model_changed128,base_prior_changed8,base_prior_changed128,",
        "base_both_changed8,base_both_changed128,model_prior_changed8,model_prior_changed128,",
        "model_both_changed8,model_both_changed128,prior_both_changed8,prior_both_changed128"
    ));
    panels(8990, record)
}

#[cfg(test)]
mod tests {
    use super::super::{GAMMA, Mdp, STEPS};
    use super::*;

    const CLIFF_TRUST: f64 = 1.423_262_749_100_071_8;

    fn replay(task: Task, seed: u64, trust: f64) -> Result<(Mdp, Fit, [[Frozen; 2]; 4])> {
        let (scenario, a, b) = sample(task, seed)?;
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let refreshed = calibrated_priors(&fit.pooled, &fit.critic, trust)?;
        let cells = cross(&fit, &refreshed)?;
        Ok((scenario.task, fit, cells))
    }

    fn missed_fall(fit: &Fit, state: usize, action: usize) {
        let observed = |m: &Mdp| {
            m.outcomes(state, action)
                .unwrap()
                .iter()
                .any(|e| e.reward == -100.)
        };
        assert!(!observed(&fit.fitted) && observed(&fit.pooled));
    }

    #[test]
    fn either_change_can_avoid_the_long_search_loss() -> Result<()> {
        let (truth, fit, [[short, long], model, prior, both]) =
            replay(Task::Cliff, 8_990_141, CLIFF_TRUST)?;
        missed_fall(&fit, 25, 2);
        assert_eq!(long.policy[25], Some(2));
        // Replace just the downward move above the cliff with up.
        let mut repaired = long.policy.clone();
        repaired[25] = Some(0);
        let loss = truth.compare_policies(&repaired, &long.policy, GAMMA, STEPS)?;
        assert!(short.score(&truth)? - loss.candidate > 15.);
        assert!(loss.states[25].contribution < -15.);
        for [early, late] in [model, prior, both] {
            let early = early.score(&truth)?;
            assert!(early > -10. && late.score(&truth)? > early);
        }
        Ok(())
    }

    #[test]
    fn a_large_budget_gain_can_leave_both_policies_repeating_the_same_risk() -> Result<()> {
        let (truth, fit, [base, model, prior, both]) = replay(Task::Cliff, 8_991_065, CLIFF_TRUST)?;
        let start = truth.start();
        missed_fall(&fit, start, 1);
        let exposure = |policy: &Frozen| -> Result<_> {
            assert_eq!(policy.policy[start], Some(1));
            // Switching right to left preserves the successor law and removes the fall.
            let mut left = policy.policy.clone();
            left[start] = Some(3);
            let loss = truth.compare_policies(&left, &policy.policy, GAMMA, STEPS)?;
            assert!(loss.change() < -75.);
            Ok((loss.candidate, loss.states[start].discounted_visits))
        };
        let (short, before) = exposure(&base[0])?;
        let (long, after) = exposure(&base[1])?;
        assert!(long - short > 30. && long < -80.);
        assert!(before > after && after > 2.);
        for ([short, long], improves) in [(model, true), (prior, false), (both, false)] {
            assert_eq!(
                (short.policy[start], long.policy[start]),
                (Some(3), Some(3))
            );
            let (early, late) = (short.score(&truth)?, long.score(&truth)?);
            assert!(early > -10. && late > -10.);
            if improves {
                assert!(late > early);
            } else {
                assert!(late < early);
            }
        }
        Ok(())
    }

    #[test]
    fn refreshing_only_changes_the_short_lake_policies_in_opposite_directions() -> Result<()> {
        let (truth, fit, [base, model, prior, both]) =
            replay(Task::Lake, 8_990_160, 1.184_797_606_342_615)?;
        assert_eq!(fit.added, 0);
        assert_eq!(base[0].policy, base[1].policy);
        assert_eq!(base[1].policy, prior[1].policy);
        assert_eq!(model[1].policy, both[1].policy);
        assert!(prior[0].score(&truth)? > prior[1].score(&truth)?);
        assert!(model[0].score(&truth)? > model[1].score(&truth)?);
        assert!(both[0].score(&truth)? < both[1].score(&truth)?);
        Ok(())
    }

    #[test]
    fn refreshing_the_prior_can_reverse_a_pair_on_each_grid() -> Result<()> {
        for (task, seed, state, other) in [
            (Task::Lake, 8_970_002, 6, 2),
            (Task::Cliff, 8_971_182, 36, 1),
        ] {
            let (scenario, a, b) = sample(task, seed)?;
            let fit = Fit::new(&scenario, &a, &b, 1.)?;
            let refreshed = calibrated_priors(&fit.pooled, &fit.critic, 1.)?;
            assert!(fit.priors[state][0] > fit.priors[state][other]);
            assert!(refreshed[state][0] < refreshed[state][other]);
            let (rows, tv) = differences(&fit.priors, &refreshed);
            assert!(rows > 0 && tv > 0.);
        }
        Ok(())
    }

    #[test]
    fn both_columns_reproduce_the_original_search_on_contracts() -> Result<()> {
        let (scenario, a, b) = sample(Task::Contracts, 8_981_112)?;
        let trust = 2.487_458_910_958_645_6;
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let refreshed = calibrated_priors(&fit.pooled, &fit.critic, trust)?;
        assert_eq!(differences(&fit.priors, &refreshed), (0, 0.));
        let [base, model, prior, both] = cross(&fit, &refreshed)?;
        let [a8, a128, ab8, ab128] = fit.baselines()?;
        assert_eq!(base, [a8, a128]);
        assert_eq!(model, [ab8, ab128]);
        assert_eq!(prior, base);
        assert_eq!(both, model);
        assert_ne!(base[1].policy, model[1].policy);
        Ok(())
    }
}
