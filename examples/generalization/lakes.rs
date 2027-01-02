//! Evaluate decisions against exact finite-horizon values only after each root has committed an action. Both policies see the same model.

use super::{Audit, DEPTH, LIMIT, Measurement, Panel, Result, SEEDS, Trial, control, transfer};
use arbolearn::rl::{
    Discrete, Env,
    control::{EpsilonGreedy, QTable, ValuePolicy},
    mdp::{Empirical, Lookahead, Mdp},
};
use arbolearn::root::Rule;
use arbolearn_envs::{FrozenLake, Space, Task};
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
};

// Training uses only the task's declared spaces and interaction. Each seed supplies one independent snapshot shared by both budgets.
fn learn(task: &FrozenLake, seed: u64) -> Result<(Mdp, usize)> {
    let spec = task.spec();
    let (Space::Discrete(states), Space::Discrete(actions)) = (spec.observation, spec.action)
    else {
        return Err("expected finite task".into());
    };
    let mut model = Empirical::new(states, actions)?;
    let mut runner = task.clone().runner(seed);
    let uniform = QTable::<usize, usize>::default();
    let mut policy = uniform.policy(EpsilonGreedy::UNIFORM);
    let mut start = None;
    let mut seen = BTreeSet::new();
    // These maps have reachable IDs for all declared cells. Fail closed if uniform exploration cannot fill a legal row within the data cap.
    for samples in 1..=65_536 {
        let row = runner.step(&mut policy)?;
        start.get_or_insert(row.observation.state);
        seen.insert(row.observation.state);
        seen.insert(row.next.observation.state);
        model.observe(&row)?;
        if samples >= 4096 && seen.len() == states && model.missing().next().is_none() {
            return Ok((
                model.snapshot(start.ok_or("missing training data")?)?,
                samples,
            ));
        }
    }
    Err(format!(
        "seed {seed} coverage incomplete, {} states observed, first missing pair {:?}",
        seen.len(),
        model.missing().next()
    )
    .into())
}

enum Strategy<'a> {
    Rollout,
    Leaf(&'a [ValuePolicy<Lookahead>]),
    Centered(&'a [ValuePolicy<Lookahead>]),
    Full(&'a [ValuePolicy<Lookahead>]),
}

// One search seed is consumed at each primitive time index. Freeze those seeds, plan from every counterfactual state with the same simulator, then integrate transitions under the true environment. The resulting finite-horizon expectation removes environment draws.
fn expected(trial: Trial, model: &Mdp, truth: &Mdp, strategy: Strategy<'_>) -> Result<f64> {
    let [_, _, mut search] = trial.streams();
    let schedule = (0..LIMIT).map(|_| search.next_u64()).collect::<Vec<_>>();
    let mut values = vec![0.; truth.states()];
    let mut next = values.clone();
    for (t, seed) in schedule.into_iter().rev().enumerate() {
        for (state, entry) in next.iter_mut().enumerate() {
            let actions = truth.legal(state).ok_or("undefined state")?;
            if actions.is_empty() {
                continue;
            }
            let view = Discrete::new(state, actions);
            let select = |leaf: Option<&control::Leaf<'_, transfer::View>>| {
                control::choose(
                    trial,
                    &view,
                    seed,
                    t + 1,
                    &|s, a, rng, remaining| {
                        let step = if let Strategy::Centered(layers) = strategy {
                            layers
                                .get(remaining - 1)
                                .ok_or("short forecast")?
                                .source
                                .sample_centered(s.state, *a, rng)?
                        } else {
                            model.sample(s.state, *a, rng)?
                        };
                        Ok((step, 1))
                    },
                    &Cell::new(0),
                    leaf,
                )
            };
            let a = match strategy {
                Strategy::Rollout => select(None)?,
                Strategy::Leaf(layers) | Strategy::Centered(layers) => select(Some(&|s, left| {
                    // Layer zero has one action remaining, hence its continuation table represents zero remaining steps.
                    layers
                        .get(left)
                        .and_then(|l| l.source.continuation().get(s.state))
                        .copied()
                        .unwrap_or(f64::NAN)
                }))?,
                Strategy::Full(layers) => layers
                    .get(t.min(DEPTH - 1))
                    .ok_or("short model horizon")?
                    .source
                    .at(state)?
                    .greedy()
                    .ok_or("missing model action")?,
            };
            *entry = truth.action_value(state, a, 1., &values)?;
        }
        std::mem::swap(&mut next, &mut values);
    }
    Ok(*values.get(truth.start()).ok_or("initial state")?)
}

fn evaluate(
    task: &FrozenLake,
    model: &Mdp,
    oracle: &[ValuePolicy<Lookahead>],
    trial: Trial,
    truth: Option<&Mdp>,
) -> Result<Measurement> {
    let mut real = task.clone();
    let [mut reset, _, _] = trial.streams();
    let start = real.reset(&mut reset)?;
    let mut audit = Audit::default();
    let goals = Cell::new(0usize);
    let mut row = control::episode(
        trial,
        start,
        |s, a, rng, remaining| {
            let achieved = goals.take();
            audit.empty_roots += usize::from(achieved == 0);
            audit.goals += achieved;
            let scores = oracle
                .get(remaining - 1)
                .ok_or("oracle horizon")?
                .source
                .at(s.state)?;
            let best = scores
                .values
                .iter()
                .map(|(_, q)| *q)
                .reduce(f64::max)
                .ok_or("missing optimum")?;
            let chosen = scores
                .values
                .iter()
                .find(|(id, _)| id == a)
                .ok_or("unknown decision")?
                .1;
            if remaining == LIMIT {
                audit.optimum = best;
            }
            audit.regret += best - chosen;
            Ok((real.step(a, rng)?, 1))
        },
        &|s, a, rng, _| {
            let step = model.sample(s.state, *a, rng)?;
            if step.reward > 0. {
                goals.set(goals.get() + 1);
            }
            Ok((step, 1))
        },
    )?;
    if let Some(truth) = truth {
        let uniform = model.countdown(1., DEPTH, Rule::EpsilonGreedy(1.), None)?;
        let greedy = model.countdown(1., DEPTH, Rule::GREEDY, None)?;
        let values = [
            expected(trial, model, truth, Strategy::Rollout)?,
            expected(trial, model, truth, Strategy::Leaf(&uniform))?,
            expected(trial, model, truth, Strategy::Leaf(&greedy))?,
            expected(trial, model, truth, Strategy::Centered(&greedy))?,
            expected(trial, model, truth, Strategy::Full(&greedy))?,
        ];
        if values
            .iter()
            .any(|v| !(0.0..=audit.optimum + 1e-12).contains(v))
        {
            return Err("policy value outside the finite-horizon bound".into());
        }
        audit.expected = Some(values);
    }
    row.audit = Some(audit);
    Ok(row)
}

fn pair(panel: &Panel, name: &str, task: FrozenLake) -> Result<()> {
    let mdp = task.model()?;
    let oracle = mdp.countdown(1., LIMIT, Rule::GREEDY, None)?;
    let known = panel.compare(name, |trial| {
        evaluate(&task, &mdp, &oracle, trial, panel.exact.then_some(&mdp))
    })?;
    let models = (0..SEEDS)
        .map(|offset| {
            Ok((
                panel.first + offset,
                learn(&task, panel.first - SEEDS + offset)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let learned = panel.compare(&format!("learned-{name}"), |trial| {
        let (model, _) = models.get(&trial.seed).ok_or("snapshot")?;
        evaluate(&task, model, &oracle, trial, panel.exact.then_some(&mdp))
    })?;
    if !panel.csv {
        let samples = models.values().map(|(_, n)| *n);
        println!(
            "  training rows per model {} to {}",
            samples.clone().min().unwrap_or_default(),
            samples.max().unwrap_or_default()
        );
    }
    panel.matched(&format!("{name} model fitting"), &known, &learned)
}

pub(super) fn run(panel: &Panel) -> Result<()> {
    let task = FrozenLake::new(&[transfer::CORRIDOR], 1., LIMIT)?;
    let model = task.model()?;
    let oracle = model.countdown(1., LIMIT, Rule::GREEDY, None)?;
    panel.compare("sparse-corridor", |trial| {
        evaluate(&task, &model, &oracle, trial, panel.exact.then_some(&model))
    })?;
    pair(panel, "dry-lake", FrozenLake::dry())?;
    pair(panel, "slippery", FrozenLake::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BUDGET;
    use arbolearn::rl::mdp::Branch;

    #[test]
    #[ignore = "Integrate the four new slippery lake losses hidden by tied live scores"]
    fn tied_live_outcomes_can_mask_lower_expected_success() -> Result<()> {
        let task = FrozenLake::default();
        let truth = task.model()?;
        let oracle = truth.countdown(1., LIMIT, Rule::GREEDY, None)?;
        for (seed, fitted, low, high) in [
            (1_873_004, true, 0.012582246541689896, 0.011514285902459198),
            (1_873_019, true, 0.02277387495101639, 0.02131476852990747),
            (1_875_003, true, 0.020606285415786754, 0.020341897302675667),
            (1_875_005, false, 0.024286164244558456, 0.021166589690524117),
        ] {
            let model = if fitted {
                learn(&task, seed - SEEDS)?.0
            } else {
                truth.clone()
            };
            for (budget, value) in [(1, low), (BUDGET, high)] {
                let trial = Trial { seed, budget };
                assert_eq!(evaluate(&task, &model, &oracle, trial, None)?.score, 0.);
                let score = expected(trial, &model, &truth, Strategy::Rollout)?;
                assert!(
                    (score - value).abs() < 1e-12,
                    "seed {seed}, budget {budget}"
                );
            }
        }
        Ok(())
    }

    // Reproduce the one diagnostic cell that changed between the original development archive and the alpha run. The episode score is unchanged.
    #[test]
    #[ignore = "Exact policy integration on a frozen development model"]
    fn normalizing_fitted_counts_again_changes_a_centered_decision() -> Result<()> {
        let task = FrozenLake::default();
        let truth = task.model()?;
        let (model, _) = learn(&task, crate::DEVELOPMENT - SEEDS)?;
        let trial = Trial {
            seed: crate::DEVELOPMENT,
            budget: BUDGET,
        };
        let score = |m: &Mdp| -> Result<f64> {
            let greedy = m.countdown(1., DEPTH, Rule::GREEDY, None)?;
            expected(trial, m, &truth, Strategy::Centered(&greedy))
        };
        let probabilities = model.outcomes(13, 2).ok_or("missing transition")?;
        let weights = probabilities
            .iter()
            .map(|b| b.probability)
            .collect::<Vec<_>>();
        assert_eq!(weights, [1. / 7., 4. / 7., 2. / 7.]);

        // Mdp::new accepts externally supplied tables and rescales a row whose mass is slightly off one. The snapshot already used counts.
        let rows = (0..model.states())
            .map(|s| {
                (0..model.actions())
                    .map(|a| model.outcomes(s, a).unwrap_or_default().to_vec())
                    .collect()
            })
            .collect();
        let historical = Mdp::new(model.start(), rows)?;
        assert!((score(&model)? - 0.19166030184599525).abs() < 1e-12);
        assert!((score(&historical)? - 0.19157611162726307).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn frozen_policy_expectation_integrates_each_stochastic_step() -> Result<()> {
        let model = Mdp::new(
            0,
            vec![
                vec![vec![Branch::new(0.99, 0, 0.), Branch::new(0.01, 1, 1.)]],
                vec![vec![]],
            ],
        )?;
        let trial = Trial { seed: 7, budget: 1 };
        let goal = 1. - 0.99f64.powi(LIMIT as i32);
        assert!((expected(trial, &model, &model, Strategy::Rollout)? - goal).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn deterministic_models_recover_the_live_path_and_its_exact_regret() -> Result<()> {
        let task = FrozenLake::dry();
        let truth = task.model()?;
        let oracle = truth.countdown(1., LIMIT, Rule::GREEDY, None)?;
        let (snapshot, _) = learn(&task, 103)?;
        for budget in [1, BUDGET] {
            let trial = Trial { seed: 97, budget };
            let row = evaluate(&task, &snapshot, &oracle, trial, Some(&truth))?;
            let audit = row.audit.ok_or("missing audit")?;
            let [realized, _, greedy, centered, full] =
                audit.expected.ok_or("missing counterfactuals")?;
            assert_eq!(realized, row.score);
            assert_eq!(greedy, centered);
            assert_eq!(full, audit.optimum);
            assert_eq!(audit.optimum - audit.regret, row.score);
            let direct = evaluate(&task, &truth, &oracle, trial, None)?;
            assert_eq!(row.score, direct.score);
            assert_eq!(row.simulated, direct.simulated);
        }
        Ok(())
    }
}
