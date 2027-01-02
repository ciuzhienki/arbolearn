//! Score the same two proposed actions under three continuations.
//! See docs/performance/budget/action-cross-protocol.md.

use super::{
    CAP, FiniteModel, Fit, Frozen, GAMMA, Mdp, Measured, Result, SMALL, STEPS, Task, panels,
    sample, search,
};
use arbolearn::{model::ActionBreakdown, rl::mdp::PolicyComparison};

const TOLERANCE: f64 = 1e-9;
const REWARD_BOUND: f64 = 100.;

// Replacing the remaining short continuation with a fixed STEPS - 1 continuation
// costs at most this much in total discounted advantage, even with repeated visits.
fn tail_bound() -> f64 {
    2. * STEPS as f64 * GAMMA.powi(STEPS as i32) * REWARD_BOUND / (1. - GAMMA)
}

type Policy = Vec<Option<usize>>;

// Both rows come from the same long search. The original short search only provides
// the proposal and the policy used to construct the two reference continuations.
struct Change {
    state: usize,
    short: usize,
    old: Option<ActionBreakdown<usize>>,
    new: ActionBreakdown<usize>,
}

impl Change {
    fn gap(&self, model: &Mdp, continuation: &[f64]) -> Result<f64> {
        Ok(
            model.action_value(self.state, self.new.action, GAMMA, continuation)?
                - model.action_value(self.state, self.short, GAMMA, continuation)?,
        )
    }

    fn select(&self, policy: &mut [Option<usize>], gap: Option<f64>) -> Result<()> {
        if gap.is_some_and(|g| !g.is_finite()) {
            return Err("invalid action contrast".into());
        }
        // Missing the old action leaves the original long recommendation in place.
        if gap.is_none_or(|g| g > 0.) {
            *policy.get_mut(self.state).ok_or("missing decision")? = Some(self.new.action);
        }
        Ok(())
    }
}

fn start(model: &Mdp, values: &[f64]) -> Result<f64> {
    Ok(*values.get(model.start()).ok_or("missing start")?)
}

struct Guard {
    policy: Policy,
    gaps: Vec<f64>,
    before: f64,
    after: f64,
    minimum: f64,
}

// Hold the short continuation fixed for every change, then evaluate the complete
// stationary policy. Each model supplies both the one-step law and the continuation.
fn guard(model: &Mdp, short: &Frozen, changes: &[Change], values: &[f64]) -> Result<Guard> {
    for state in 0..model.states() {
        for &action in model.legal(state).ok_or("missing state")? {
            let outcomes = model.outcomes(state, action).ok_or("missing action")?;
            if outcomes.iter().any(|e| e.reward.abs() > REWARD_BOUND) {
                return Err("reward outside the tail bound".into());
            }
        }
    }
    let mut policy = short.policy.clone();
    let mut gaps = Vec::with_capacity(changes.len());
    for row in changes {
        let gap = row.gap(model, values)?;
        row.select(&mut policy, Some(gap))?;
        gaps.push(gap);
    }
    let before = model.evaluate_policy(&short.policy, GAMMA, STEPS)?;
    let after = model.evaluate_policy(&policy, GAMMA, STEPS)?;
    let minimum = before
        .iter()
        .zip(&after)
        .map(|(a, b)| b - a)
        .fold(f64::INFINITY, f64::min);
    if minimum < -tail_bound() - TOLERANCE {
        return Err("same-model improvement bound failed".into());
    }
    Ok(Guard {
        policy,
        gaps,
        before: start(model, &before)?,
        after: start(model, &after)?,
        minimum,
    })
}

struct Comparison {
    short: Frozen,
    long: Frozen,
    changes: Vec<Change>,
    fitted: Guard,
    oracle: Guard,
    original: PolicyComparison,
    q_j: f64,
    f_j: f64,
    credit_error: f64,
    tree_error: f64,
}

fn compare(fit: &Fit, truth: &Mdp) -> Result<Comparison> {
    let dynamics = &fit.fitted;
    let mut model = Measured::new(FiniteModel::with_policy(
        dynamics,
        GAMMA,
        &fit.critic,
        &fit.priors,
    )?);
    let short = search(dynamics, &mut model, SMALL, |_, _, _| Ok(()))?;
    let values = dynamics.evaluate_policy(&short.policy, GAMMA, STEPS - 1)?;
    let reference = FiniteModel::new(dynamics, GAMMA, Some(&values))?;
    let mut changes = Vec::new();
    let mut tree_error = 0_f64;
    let long = search(dynamics, &mut model, CAP, |state, played, tree| {
        let action = short
            .policy
            .get(state)
            .copied()
            .flatten()
            .ok_or("missing short move")?;
        if action != played {
            let rows = reference.explain(state, &tree.outcome())?;
            for row in &rows {
                tree_error = tree_error.max(row.max_residual);
            }
            let find = |a| rows.iter().find(|r| r.action == a).copied();
            changes.push(Change {
                state,
                short: action,
                old: find(action),
                new: find(played).ok_or("unvisited recommendation")?,
            });
        }
        Ok(())
    })?;
    assert_eq!(short.work.initial_rows, long.work.initial_rows);
    assert_eq!(changes.len(), short.changes(&long));

    let mut q = short.policy.clone();
    let fitted = guard(dynamics, &short, &changes, &values)?;
    for (row, &gap) in changes.iter().zip(&fitted.gaps) {
        let a = row.new;
        row.select(&mut q, row.old.map(|b| a.q - b.q))?;
        if let Some(b) = row.old {
            let residual = (a.q - b.q)
                - gap
                - (a.predictions - b.predictions)
                - (a.choices - b.choices)
                - (a.chance - b.chance);
            tree_error = tree_error
                .max(residual.abs())
                .max(((a.reference - b.reference) - gap).abs());
        }
    }
    if tree_error > TOLERANCE {
        return Err("inconsistent tree reconstruction".into());
    }

    // Only the oracle and offline checks below use the true law.
    let values = truth.evaluate_policy(&short.policy, GAMMA, STEPS - 1)?;
    let oracle = guard(truth, &short, &changes, &values)?;
    let q_j = start(truth, &truth.evaluate_policy(&q, GAMMA, STEPS)?)?;
    let f_j = start(truth, &truth.evaluate_policy(&fitted.policy, GAMMA, STEPS)?)?;
    let original = truth.compare_policies(&short.policy, &long.policy, GAMMA, STEPS)?;
    let mut credit_error = 0.;
    for (row, &gap) in changes.iter().zip(&oracle.gaps) {
        let credit = original
            .states
            .get(row.state)
            .ok_or("missing contribution")?;
        credit_error += (credit.contribution - credit.discounted_visits * gap).abs();
    }
    if (original.baseline - oracle.before).abs() > TOLERANCE
        || original.residual().abs() > TOLERANCE
        || credit_error > tail_bound() + TOLERANCE
    {
        return Err("inconsistent budget attribution".into());
    }
    Ok(Comparison {
        short,
        long,
        changes,
        fitted,
        oracle,
        original,
        q_j,
        f_j,
        credit_error,
        tree_error,
    })
}

fn record(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let run = compare(&fit, &scenario.task)?;
    let original = &run.original;
    let fitted = &run.fitted;
    let oracle = &run.oracle;
    if task == Task::Contracts {
        let best = fitted.before.max(run.long.score(&fit.fitted)?);
        assert!((fitted.after - best).abs() <= TOLERANCE);
        assert!((oracle.after - original.baseline.max(original.candidate)).abs() <= TOLERANCE);
    }
    let missing = run.changes.iter().filter(|x| x.old.is_none()).count();
    println!(
        "action_fit,{panel},{task:?},{seed},{trust},{},{},{},{},{},{},{missing},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        a.draws,
        b.draws,
        run.short.work.initial_rows,
        run.short.work.recurrent_rows,
        run.long.work.recurrent_rows,
        run.changes.len(),
        original.baseline,
        original.candidate,
        run.q_j,
        run.f_j,
        oracle.after,
        fitted.before,
        fitted.after,
        fitted.minimum,
        oracle.minimum,
        tail_bound(),
        original.residual().abs(),
        run.credit_error,
        run.tree_error,
    );
    for ((row, f), t) in run.changes.iter().zip(&fitted.gaps).zip(&oracle.gaps) {
        let credit = original
            .states
            .get(row.state)
            .ok_or("missing contribution")?;
        let new = row.new;
        let contrast = match row.old {
            Some(old) => format!(
                "{},{},{},{},{},{}",
                old.visits,
                new.visits,
                new.q - old.q,
                new.predictions - old.predictions,
                new.choices - old.choices,
                new.chance - old.chance,
            ),
            None => format!("0,{},,,,", new.visits),
        };
        println!(
            "action_state,{panel},{task:?},{seed},{},{},{},{contrast},{f},{t},{},{}",
            row.state, row.short, new.action, credit.discounted_visits, credit.contribution,
        );
    }
    Ok(())
}

pub(crate) fn experiment() -> Result<()> {
    println!(concat!(
        "action_fit,panel,task,seed,trust,draws_a,draws_b,roots,rows8,rows128,changed,missing,",
        "j8,j128,q_j,f_j,t_j,model_j8,model_f_j,min_f,min_t,tail_bound,policy_residual,credit_error,tree_error"
    ));
    println!(concat!(
        "action_state,panel,task,seed,state,short,long,n_short,n_long,q_gap,predictions,choices,",
        "chance,fit_gap,true_gap,visits,contribution"
    ));
    panels(9000, record)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_can_agree_with_the_long_tree_despite_a_costly_fall() -> Result<()> {
        // Previously selected extreme fit. No state from the two new panels enters this test.
        let (scenario, a, b) = sample(Task::Cliff, 8_951_177)?;
        let fit = Fit::new(&scenario, &a, &b, 1.423_262_749_100_071_8)?;
        let run = compare(&fit, &scenario.task)?;
        let [short, long] = fit.freeze(&fit.fitted)?;
        assert_eq!(run.short, short);
        assert_eq!(run.long, long);
        let (i, row) = run
            .changes
            .iter()
            .enumerate()
            .find(|(_, x)| x.state == 25)
            .unwrap();
        assert_eq!((row.short, row.new.action), (0, 1));
        let old = row.old.unwrap();
        assert_eq!((old.visits, row.new.visits), (48, 48));
        assert!(row.new.q - old.q > 0.82);
        assert!(run.oracle.gaps[i] < -32.);
        assert!(run.original.states[25].contribution < -17.54);
        assert!(run.original.change() < -17.54);
        assert_eq!(run.oracle.policy[25], Some(row.short));

        // A missing alternative must not be read as a numerical tie.
        for (gap, choice) in [(None, 1), (Some(0.), 0), (Some(-0.), 0), (Some(1e-12), 1)] {
            let mut policy = short.policy.clone();
            row.select(&mut policy, gap)?;
            assert_eq!(policy[25], Some(choice));
        }
        Ok(())
    }

    #[test]
    fn an_unchanged_fit_still_records_both_search_costs() -> Result<()> {
        let (scenario, a, b) = sample(Task::Lake, 8_990_160)?;
        let fit = Fit::new(&scenario, &a, &b, 1.184_797_606_342_615)?;
        let run = compare(&fit, &scenario.task)?;
        assert!(run.changes.is_empty());
        assert!(run.long.work.recurrent_rows > run.short.work.recurrent_rows);
        assert_eq!(run.original.change(), 0.);
        assert_eq!(run.credit_error, 0.);
        assert_eq!(run.f_j, run.q_j);
        assert_eq!(run.f_j, run.oracle.after);
        Ok(())
    }

    #[test]
    fn an_irreversible_choice_has_no_later_decision_or_chance_term() -> Result<()> {
        let (scenario, a, b) = sample(Task::Contracts, 8_990_049)?;
        let fit = Fit::new(&scenario, &a, &b, 2.487_458_910_958_645_6)?;
        let run = compare(&fit, &scenario.task)?;
        assert_eq!(run.changes.len(), 1);
        let change = &run.changes[0];
        assert_eq!(change.state, scenario.task.start());
        let old = change.old.unwrap();
        assert_eq!(change.new.chance - old.chance, 0.);
        // Each forced branch has a negligible truncation residual against its own continuation.
        assert!((change.new.choices - old.choices).abs() < TOLERANCE);
        assert!(run.original.change() < -1.6);
        assert!((run.original.change() - run.oracle.gaps[0]).abs() < TOLERANCE);
        assert_eq!(run.oracle.policy, run.short.policy);
        assert!(tail_bound() < 4e-18);
        Ok(())
    }

    // Selected after the study. Preserve the failures without feeding these
    // seeds back into calibration or the decision rules above.
    fn replay(task: Task, seed: u64, trust: f64) -> Result<(Fit, Comparison)> {
        let (scenario, a, b) = sample(task, seed)?;
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let result = compare(&fit, &scenario.task)?;
        Ok((fit, result))
    }

    #[test]
    fn tree_and_model_comparisons_can_each_preserve_a_dangerous_cliff_move() -> Result<()> {
        let trust = 1.423_262_749_100_071_8;
        for (seed, state, expected, visits, tree_correct) in
            [(9_000_123, 25, 3, 48, false), (9_001_031, 14, 2, 16, true)]
        {
            let (_, run) = replay(Task::Cliff, seed, trust)?;
            let row = run.changes.iter().find(|r| r.state == state).unwrap();
            let old = row.old.unwrap();
            assert_eq!((row.short, row.new.action), (0, expected));
            assert_eq!((old.visits, row.new.visits), (visits, 48));
            assert_eq!(row.new.q < old.q, tree_correct);
            assert_eq!(run.fitted.policy[state] == Some(expected), tree_correct);
            assert_eq!(run.oracle.policy[state], Some(0));
            assert!(run.original.states[state].contribution < -5.5);
            assert_eq!(run.q_j > run.f_j, tree_correct);
        }
        Ok(())
    }

    #[test]
    fn correcting_the_model_can_save_a_lake_loss_or_forfeit_a_joint_gain() -> Result<()> {
        let trust = 1.184_797_606_342_615;
        let (_, loss) = replay(Task::Lake, 9_000_197, trust)?;
        assert_eq!(loss.changes.len(), 1);
        assert_eq!(loss.changes[0].state, 4);
        assert_eq!(loss.oracle.policy, loss.short.policy);
        assert_eq!(loss.fitted.policy, loss.long.policy);
        assert_eq!(loss.q_j, loss.f_j);
        assert!(loss.oracle.after - loss.f_j > 0.03);
        let (_, gain) = replay(Task::Lake, 9_000_122, trust)?;
        assert_eq!(gain.changes.len(), 3);
        assert!(gain.oracle.after > gain.original.baseline);
        assert!(gain.original.candidate - gain.oracle.after > 0.007);
        Ok(())
    }

    #[test]
    fn deeper_search_overturns_a_correct_contract_forecast() -> Result<()> {
        let (fit, run) = replay(Task::Contracts, 9_000_171, 2.487_458_910_958_645_6)?;
        let row = &run.changes[0];
        let old = row.old.unwrap();
        assert_eq!((row.short, row.new.action), (0, 4));
        assert_eq!((old.visits, row.new.visits), (39, 39));
        let critic = row.gap(&fit.fitted, &fit.critic)?;
        let fitted = run.fitted.gaps[0];
        assert!((critic + 1.125).abs() < TOLERANCE);
        assert!((fitted - 1.6875).abs() < TOLERANCE);
        let gap = |n| {
            let weight = (1. - GAMMA.powi(n)) / ((1. - GAMMA) * f64::from(n));
            fitted + weight * (critic - fitted)
        };
        assert!(gap(11) < 0. && gap(12) > 0.);
        assert!((row.new.q - old.q - gap(39)).abs() < TOLERANCE);
        assert!(run.oracle.after - run.q_j > 2.86);
        assert_eq!(run.q_j, run.f_j);
        Ok(())
    }
}
