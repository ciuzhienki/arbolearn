//! Change only the dynamics and payments used inside search. See docs/performance/budget/pooled.md.

use super::{
    CAP, Result, SMALL, TASKS, Task, audit,
    tasks::{self, Counts, GAMMA},
};
use arbolearn::rl::{
    mdp::Mdp,
    planning::{FiniteModel, Measured},
};
use audit::{Frozen, search};

#[cfg(test)]
#[path = "../../crates/bench/compare/budget/acquisition/mod.rs"]
mod acquisition;
#[path = "pooled/actions.rs"]
pub(super) mod actions;
#[path = "../../crates/bench/compare/budget/chance_cross.rs"]
pub(super) mod chance_cross;
#[path = "../../crates/bench/compare/budget/exit.rs"]
pub(super) mod exit;
#[path = "../../crates/bench/compare/budget/leaf_cross.rs"]
pub(super) mod leaf_cross;
#[cfg(test)]
#[path = "../../crates/bench/compare/budget/paired_tail/mod.rs"]
mod paired_tail;
#[path = "pooled/priors.rs"]
pub(super) mod priors;
#[cfg(test)]
#[path = "../../crates/bench/compare/budget/return_plan/mod.rs"]
mod return_plan;
#[path = "../../crates/bench/compare/budget/slots.rs"]
pub(super) mod slots;
#[path = "pooled/support.rs"]
pub(super) mod support;

const STEPS: usize = 512;

impl Counts {
    // Add counts before removing zero mass. Slots that share a successor can have different rewards.
    fn pooled(&self, other: &Self) -> Self {
        assert_eq!(self.slots.len(), other.slots.len());
        Self {
            slots: self
                .slots
                .iter()
                .zip(&other.slots)
                .map(|(a, b)| a + b)
                .collect(),
            per_row: self.per_row + other.per_row,
            draws: self.draws + other.draws,
        }
    }
}

// A+A is a construction check on every fit. No search is needed for the copy.
fn check_copy(a: &Mdp, copy: &Mdp, ab: &Mdp) -> Result<usize> {
    let mut added = 0;
    for s in 0..a.states() {
        assert_eq!(a.legal(s), copy.legal(s));
        assert_eq!(a.legal(s), ab.legal(s));
        for &action in a.legal(s).ok_or("missing state")? {
            let row = a.outcomes(s, action).ok_or("missing action")?;
            let twice = copy.outcomes(s, action).ok_or("missing copy")?;
            assert_eq!(row.len(), twice.len());
            for (x, y) in row.iter().zip(twice) {
                assert_eq!(x.next, y.next);
                assert_eq!(x.probability.to_bits(), y.probability.to_bits());
                assert_eq!(x.reward.to_bits(), y.reward.to_bits());
                assert_eq!(x.discount.to_bits(), y.discount.to_bits());
            }
            let pooled = ab.outcomes(s, action).ok_or("missing pooled action")?;
            added += pooled.len().checked_sub(row.len()).ok_or("lost outcome")?;
        }
    }
    Ok(added)
}

fn score(task: &Mdp, policy: &[Option<usize>]) -> Result<f64> {
    let values = task.evaluate_policy(policy, GAMMA, STEPS)?;
    Ok(*values.get(task.start()).ok_or("missing start")?)
}

// Cache returns for one fit under its true model. Match actions even in unreachable states and charge each search separately.
struct PolicyScores<'a> {
    task: &'a Mdp,
    known: Vec<(&'a [Option<usize>], f64)>,
}

impl<'a> PolicyScores<'a> {
    fn new(task: &'a Mdp) -> Self {
        Self {
            task,
            known: Vec::new(),
        }
    }

    fn get(&mut self, frozen: &'a Frozen) -> Result<f64> {
        let moves = frozen.policy.as_slice();
        if let Some((_, value)) = self.known.iter().find(|(p, _)| *p == moves) {
            return Ok(*value);
        }
        let value = frozen.score(self.task)?;
        self.known.push((moves, value));
        Ok(value)
    }
}

fn moves(policy: &[Option<usize>]) -> Result<String> {
    policy
        .iter()
        .map(|action| {
            Ok(match action {
                None => 'x',
                Some(a) => char::from_digit(u32::try_from(*a)?, 10).ok_or("action outside 0-9")?,
            })
        })
        .collect()
}

impl Frozen {
    fn score(&self, task: &Mdp) -> Result<f64> {
        score(task, &self.policy)
    }
}

fn freeze(dynamics: &Mdp, critic: &[f64], priors: &[Vec<f64>]) -> Result<[Frozen; 2]> {
    audit::freeze(dynamics, critic, priors, [SMALL, CAP])
}

fn sample(task: Task, seed: u64) -> Result<(tasks::Scenario, Counts, Counts)> {
    let mut scenario = task.scenario(seed)?;
    let a = scenario.observe()?;
    let b = scenario.observe()?;
    Ok((scenario, a, b))
}

fn calibrated_priors(model: &Mdp, critic: &[f64], trust: f64) -> Result<Vec<Vec<f64>>> {
    let mut logits = tasks::forecasts(model, critic)?;
    tasks::standardize(&mut logits);
    Ok(tasks::priors(&logits, model.actions(), trust))
}

struct Fit {
    fitted: Mdp,
    pooled: Mdp,
    critic: Vec<f64>,
    priors: Vec<Vec<f64>>,
    added: usize,
}

impl Fit {
    fn new(scenario: &tasks::Scenario, a: &Counts, b: &Counts, trust: f64) -> Result<Self> {
        let fitted = scenario.model(a)?;
        let pooled = scenario.model(&a.pooled(b))?;
        let added = check_copy(&fitted, &scenario.model(&a.pooled(a))?, &pooled)?;
        let critic = tasks::solve(&scenario.model(b)?)?;
        let priors = calibrated_priors(&fitted, &critic, trust)?;
        Ok(Self {
            fitted,
            pooled,
            critic,
            priors,
            added,
        })
    }

    fn freeze(&self, dynamics: &Mdp) -> Result<[Frozen; 2]> {
        freeze(dynamics, &self.critic, &self.priors)
    }

    fn baselines(&self) -> Result<[Frozen; 4]> {
        let [a8, a128] = self.freeze(&self.fitted)?;
        let [ab8, ab128] = self.freeze(&self.pooled)?;
        Ok([a8, a128, ab8, ab128])
    }
}

fn record(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let [a8, a128, ab8, ab128] = fit.baselines()?;
    let added = fit.added;
    // All four policies are frozen before scoring. The panel never draws a verifier stream.
    let roots = a8.work.initial_rows;
    for policy in [&a128, &ab8, &ab128] {
        assert_eq!(policy.work.initial_rows, roots);
    }
    let mut scores = PolicyScores::new(&scenario.task);
    println!(
        "pooled_fit,{panel},{task:?},{seed},{trust},{},{},{roots},{added},{},{},{},{},{},{},{},{},{},{},{},{}",
        a.draws,
        b.draws,
        a8.work.recurrent_rows,
        a128.work.recurrent_rows,
        ab8.work.recurrent_rows,
        ab128.work.recurrent_rows,
        scores.get(&a8)?,
        scores.get(&a128)?,
        scores.get(&ab8)?,
        scores.get(&ab128)?,
        a8.changes(&a128),
        ab8.changes(&ab128),
        a8.changes(&ab8),
        a128.changes(&ab128)
    );
    Ok(())
}

pub(super) fn experiment() -> Result<()> {
    println!(concat!(
        "pooled_fit,panel,task,seed,trust,draws_a,draws_b,roots,added_outcomes,",
        "a8_rows,a128_rows,ab8_rows,ab128_rows,a8_j,a128_j,ab8_j,ab128_j,",
        "a_changes,ab_changes,changed8,changed128"
    ));
    panels(8970, record)
}

fn panels(first: u64, run: impl Fn(u64, Task, u64, f64) -> Result<()>) -> Result<()> {
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for panel in [first, first + 1] {
            let start = panel * 1000;
            for seed in start..start + 256 {
                run(panel, task, seed, trust)
                    .map_err(|e| format!("panel {panel}, task {task:?}, seed {seed}: {e}"))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::rl::mdp::Branch;

    #[test]
    fn offline_scores_share_only_complete_policies_within_one_fit() -> Result<()> {
        let terminal = vec![vec![], vec![]];
        let actions = [1., 2.].map(|r| vec![Branch::new(1., 1, r)]).to_vec();
        let task = Mdp::new(0, vec![actions.clone(), terminal, actions])?;
        let policy = |(first, last, rows)| Frozen {
            policy: vec![Some(first), None, Some(last)],
            work: arbolearn::rl::planning::InferenceCounts {
                recurrent_rows: rows,
                ..Default::default()
            },
        };
        let policies = [(0, 0, 8), (1, 0, 8), (0, 0, 128), (0, 1, 128), (0, 2, 128)].map(policy);
        let mut scores = PolicyScores::new(&task);
        for (p, count) in policies.iter().zip([1, 2, 2, 3, 3]) {
            let joined = scores.get(p);
            match p.score(&task) {
                Ok(v) => assert_eq!(joined?.to_bits(), v.to_bits()),
                Err(_) => assert!(joined.is_err()),
            }
            assert_eq!(scores.known.len(), count);
        }
        Ok(())
    }

    // Replay the pilot scales recorded in the panel. These cases never enter calibration.
    const CLIFF_TRUST: f64 = 1.423_262_749_100_071_8;
    const LAKE_TRUST: f64 = 1.184_797_606_342_615;

    #[test]
    fn missing_a_fall_can_trap_long_search_at_the_start() -> Result<()> {
        for (seed, trapped) in [(8_971_182, true), (8_971_181, false)] {
            let (scenario, a, b) = sample(Task::Cliff, seed)?;
            let fit = Fit::new(&scenario, &a, &b, CLIFF_TRUST)?;
            let [a8, a128, ab8, ab128] = fit.baselines()?;
            let task = &scenario.task;
            let start = task.start();
            let down = 2;
            let left = 3;

            // All three outcomes return to the start. Only the right slip incurs a fall.
            let fall = |model: &Mdp| -> Result<f64> {
                let row = model.outcomes(start, down).ok_or("missing down action")?;
                assert!(row.iter().all(|x| x.next == start));
                Ok(row
                    .iter()
                    .filter(|x| x.reward == -100.)
                    .map(|x| x.probability)
                    .sum())
            };
            assert_eq!(fit.added, 1);
            assert_eq!(fall(&fit.fitted)?, 0.);
            assert!(fall(&fit.pooled)? > 0.);
            assert!(fall(task)? > 0.3);
            for safe in [&a8, &ab8, &ab128] {
                assert_eq!(safe.policy[start], Some(left));
                assert!(safe.score(task)? > -11.);
            }
            if trapped {
                assert_eq!(a128.policy[start], Some(down));
                let loss = task.compare_policies(&a8.policy, &a128.policy, GAMMA, STEPS)?;
                assert!(loss.states[start].contribution < -300.);
                assert!(loss.states[start].discounted_visits > 9.9);
            } else {
                assert_eq!(a128.policy[start], Some(left));
                assert!(a128.score(task)? > -11.);
            }
        }
        Ok(())
    }

    fn replay(task: Task, seed: u64, trust: f64) -> Result<([f64; 4], usize)> {
        let (scenario, a, b) = sample(task, seed)?;
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let [a8, a128, ab8, ab128] = fit.baselines()?;
        let truth = &scenario.task;
        Ok((
            [
                a8.score(truth)?,
                a128.score(truth)?,
                ab8.score(truth)?,
                ab128.score(truth)?,
            ],
            fit.added,
        ))
    }

    #[test]
    fn pooling_can_create_or_deepen_a_budget_loss() -> Result<()> {
        // Largest new and largest increased shortfalls across the two panels.
        let (lake @ [short, long, _, _], added) = replay(Task::Lake, 8_971_232, LAKE_TRUST)?;
        assert_eq!(added, 1);
        assert!(long > short);
        let (cliff @ [short, long, _, _], added) = replay(Task::Cliff, 8_970_208, CLIFF_TRUST)?;
        assert_eq!(added, 0);
        assert!(long < short);
        for [short, long, pooled_short, pooled_long] in [lake, cliff] {
            assert!(pooled_short > short && pooled_long < long);
            assert!(pooled_short - pooled_long > (short - long).max(0.) + 0.02);
        }
        Ok(())
    }

    #[test]
    fn a_smaller_shortfall_can_hide_losses_at_both_budgets() -> Result<()> {
        let ([short, long, pooled_short, pooled_long], _) =
            replay(Task::Cliff, 8_971_076, CLIFF_TRUST)?;
        assert!(pooled_short < short && pooled_long < long);
        assert!(pooled_short > pooled_long);
        assert!(pooled_short - pooled_long < short - long);
        Ok(())
    }

    #[test]
    fn a_copy_preserves_forecasts_actions_and_actual_work() -> Result<()> {
        for task in TASKS {
            let (scenario, a, b) = sample(task, 6072)?;
            let original = scenario.model(&a)?;
            let copy = scenario.model(&a.pooled(&a))?;
            assert_eq!(check_copy(&original, &copy, &copy)?, 0);
            let critic = tasks::solve(&scenario.model(&b)?)?;
            let mut logits = tasks::forecasts(&copy, &critic)?;
            let t = task.trial(6072)?;
            assert_eq!(t.root, scenario.root);
            assert_eq!(t.critic, critic);
            assert_eq!(t.forecast, logits[t.root]);
            tasks::standardize(&mut logits);
            let priors = tasks::priors(&logits, original.actions(), 1.);
            assert_eq!(t.priors(1.), priors);
            let frozen = freeze(&original, &critic, &priors)?;
            assert_eq!(frozen, freeze(&copy, &critic, &priors)?);
            for (budget, row) in [SMALL, CAP].into_iter().zip(frozen) {
                let mut expected = t.start(1., budget, audit::Intervention::default())?;
                expected.advance(budget)?;
                assert_eq!(row.policy[t.root], Some(expected.action()?));
                let mut model =
                    Measured::new(FiniteModel::with_policy(&copy, GAMMA, &critic, &priors)?);
                let mut tree = audit::begin(
                    &mut model,
                    t.root,
                    copy.actions(),
                    audit::schedule(budget),
                    None,
                )?;
                audit::advance(&mut tree, &mut model, budget)?;
                assert_eq!(model.counts().recurrent_rows, expected.evaluations());
                for branch in expected.rows()? {
                    let edge = tree.outcome().root_node().edge(branch.action).unwrap();
                    assert_eq!(edge.visits, branch.visits);
                    assert_eq!(edge.value(), Some(branch.q));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn recover_an_observed_fall_and_omit_slots_missing_from_both_streams() -> Result<()> {
        let mut scenario = Task::Cliff.scenario(1)?;
        let mut fall = Branch::new(0.25, 0, -100.);
        fall.discount = 0.75;
        let same_state = Branch::new(0.5, 0, -1.);
        scenario.task = Mdp::new(
            0,
            vec![vec![vec![fall, Branch::new(0.25, 0, 9.), same_state]]],
        )?;
        let a = Counts {
            slots: vec![0, 0, 16],
            per_row: 16,
            draws: 16,
        };
        let b = Counts {
            slots: vec![8, 0, 8],
            per_row: 16,
            draws: 16,
        };
        let pooled = scenario.model(&a.pooled(&b))?;
        assert_eq!(
            check_copy(
                &scenario.model(&a)?,
                &scenario.model(&a.pooled(&a))?,
                &pooled
            )?,
            1
        );
        assert_eq!(
            pooled.outcomes(0, 0).unwrap(),
            [
                fall,
                Branch {
                    probability: 0.75,
                    ..same_state
                }
            ]
        );
        assert_eq!(pooled.action_value(0, 0, 1., &[4.])?, -22.);
        Ok(())
    }

    #[test]
    fn pooling_contracts_changes_the_payment_without_adding_a_chance_node() -> Result<()> {
        let scenario = Task::Contracts.scenario(2)?;
        let counts = |hits| Counts {
            slots: vec![hits; 8],
            per_row: 16,
            draws: 128,
        };
        let a = counts(1);
        let pooled = scenario.model(&a.pooled(&counts(7)))?;
        assert_eq!(
            check_copy(
                &scenario.model(&a)?,
                &scenario.model(&a.pooled(&a))?,
                &pooled
            )?,
            0
        );
        assert_eq!(pooled.outcomes(1, 0).unwrap(), [Branch::new(1., 1, 0.25)]);
        Ok(())
    }
}
