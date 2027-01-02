//! Compare chance backups while holding the actual search tree fixed.

use super::{
    BUDGETS, Discrete, FiniteModel, GAMMA, Mdp, Noise, Planner, Result, Rule, STATES, predictions,
    random_model, roots,
};
use arbolearn::root::{ChanceBackup, TreeRule};

const STEPS: usize = 256;
const TRIALS: u64 = 64;
const TOLERANCE: f64 = 1e-10;

fn rules() -> [TreeRule; 4] {
    [
        (ChanceBackup::Observed, false),
        (ChanceBackup::Predicted, false),
        (ChanceBackup::Observed, true),
        (ChanceBackup::Predicted, true),
    ]
    .map(|(chance, keep_prediction)| TreeRule {
        decision: Rule::GREEDY.into(),
        chance,
        keep_prediction,
        prior_coverage: false,
        trace_decay: 1.,
        horizon: None,
        empirical_backup: false,
    })
}

type Policy = Vec<Vec<f64>>;

// Evaluate the same visits four ways. Keep the original recommendation as a separate baseline.
fn proposals(
    task: &Mdp,
    model: &FiniteModel,
    states: &[Discrete<usize, usize>],
    visits: u32,
) -> Result<[Policy; 5]> {
    let mut planner = Planner::new(model, visits);
    planner.spec.noise = Noise::Zero;
    let rules = rules();
    let mut played = Vec::with_capacity(task.states());
    let mut policies = rules.map(|_| Vec::with_capacity(task.states()));
    let rows =
        planner
            .recurrent()
            .inspect(states.iter().map(|s| (123, s)), |s, tree| -> Result<()> {
                played.push((
                    s.state,
                    tree.recommended_targets().ok_or("missing recommendation")?,
                ));
                for (rule, labels) in rules.iter().zip(&mut policies) {
                    let scores = tree.revalue(*rule)?;
                    if scores.len() != s.actions.len() {
                        return Err("missing action".into());
                    }
                    labels.push((s.state, Rule::GREEDY.targets(0, scores)?));
                }
                Ok(())
            })?;
    for row in rows {
        row?;
    }
    let mut result = std::array::from_fn(|_| Vec::new());
    for (policy, labels) in result
        .iter_mut()
        .zip(std::iter::once(&played).chain(&policies))
    {
        *policy = task.mixture_from_targets(labels.iter().map(|(s, label)| (*s, label)))?;
    }
    Ok(result)
}

fn returns(
    task: &Mdp,
    model: &FiniteModel,
    states: &[Discrete<usize, usize>],
    visits: u32,
) -> Result<[f64; 5]> {
    let mut values = [0.; 5];
    for (x, policy) in values
        .iter_mut()
        .zip(proposals(task, model, states, visits)?)
    {
        *x = task
            .evaluate_mixture(&policy, GAMMA, STEPS)?
            .iter()
            .sum::<f64>()
            / STATES as f64;
    }
    Ok(values)
}

// Compare both actions on exactly the same support, including the partial backups that leave the recommendation unchanged.
fn margins(model: &FiniteModel, state: usize, old: usize, new: usize) -> Result<[f64; 4]> {
    let mut planner = Planner::new(model, 48);
    planner.spec.noise = Noise::Zero;
    let roots = roots();
    let observation = roots.get(state).ok_or("missing observation")?;
    let mut result = [0.; 4];
    let rows = planner
        .recurrent()
        .inspect([(123, observation)], |_, tree| -> Result<()> {
            for (rule, margin) in rules().into_iter().zip(&mut result) {
                let scores = tree.revalue(rule)?;
                let value = |a| {
                    scores
                        .iter()
                        .find(|b| b.action == a)
                        .map(|b| b.value)
                        .ok_or("missing q")
                };
                *margin = value(new)? - value(old)?;
            }
            Ok(())
        })?;
    for row in rows {
        row?;
    }
    Ok(result)
}

// Keep the evaluation distribution fixed. A different start state can reverse the ordering.
fn explain(seed: u64, expected: f64) -> Result<()> {
    let task = random_model(seed, 4)?;
    let best = task.value_iteration(GAMMA, 0., STEPS)?;
    let model = predictions(&task, "noisy", seed, &best.values)?;
    let [played, observed, predicted, keep, both] = proposals(&task, &model, &roots(), 48)?;
    let starts = [1. / STATES as f64; STATES];
    let report = task.compare_mixtures_from(&starts, &played, &both, GAMMA, STEPS)?;
    if (report.change() - expected).abs() > TOLERANCE || report.residual().abs() > TOLERANCE {
        return Err("state contributions disagree with the loss".into());
    }
    println!(
        "noisy width=4 visits=48 seed={seed} all_starts={:+.8} residual={:.2e}",
        report.change(),
        report.residual()
    );
    let noisy: Vec<_> = model.nodes().iter().take(STATES).map(|n| n.value).collect();
    for (s, row) in report.states.iter().enumerate() {
        if row.contribution.abs() < TOLERANCE {
            continue;
        }
        let index = |p: &Policy| {
            p.get(s)
                .and_then(|x| x.iter().position(|&w| w == 1.))
                .ok_or("expected a point policy for the diagnostic")
        };
        let before = index(&played)?;
        let after = index(&both)?;
        let gap = |v: &[f64]| -> Result<f64> {
            Ok(task.action_value(s, after, GAMMA, v)? - task.action_value(s, before, GAMMA, v)?)
        };
        let [base, chance, decision, joint] = margins(&model, s, before, after)?;
        println!(
            "state={s} actions={before},{},{},{},{after} visits={:.6} effect={:+.8} noisy_gap={:+.8} exact_gap={:+.8}",
            index(&observed)?,
            index(&predicted)?,
            index(&keep)?,
            row.discounted_visits,
            row.contribution,
            gap(&noisy)?,
            gap(&best.values)?
        );
        println!(
            "margins={base:+.8},{chance:+.8},{decision:+.8},{joint:+.8} interaction={:+.8}",
            joint - decision - chance + base
        );
    }
    Ok(())
}

#[derive(Default)]
struct Comparison {
    regret: [f64; 5],
    regressions: [u32; 5],
    gain: f64,
    wins: u32,
    losses: u32,
    worst: f64,
    worst_seed: u64,
}

impl Comparison {
    fn add(&mut self, seed: u64, optimal: f64, values: [f64; 5], previous: Option<[f64; 5]>) {
        for (loss, x) in self.regret.iter_mut().zip(values) {
            *loss += optimal - x;
        }
        if let Some(old) = previous {
            for (count, (before, after)) in
                self.regressions.iter_mut().zip(old.into_iter().zip(values))
            {
                *count += u32::from(before - after > TOLERANCE);
            }
        }
        let [played, _, _, _, both] = values;
        let delta = both - played;
        self.gain += delta;
        self.wins += u32::from(delta > TOLERANCE);
        self.losses += u32::from(delta < -TOLERANCE);
        if delta < self.worst {
            self.worst = delta;
            self.worst_seed = seed;
        }
    }
}

pub(super) fn study(first: u64) -> Result<()> {
    println!(
        "first_seed={first} trials={TRIALS} steps={STEPS} order=played,observed,predicted,keep,both comparison=both-played"
    );
    let states = roots();
    for width in [4, 16] {
        for source in ["zero", "noisy", "exact"] {
            let mut totals = BUDGETS.map(|_| Comparison::default());
            for seed in first..first + TRIALS {
                let task = random_model(seed, width)?;
                let best = task.value_iteration(GAMMA, 0., STEPS)?;
                let optimal = best.values.iter().sum::<f64>() / STATES as f64;
                let model = predictions(&task, source, seed, &best.values)?;
                let mut previous = None;
                for (visits, total) in BUDGETS.into_iter().zip(&mut totals) {
                    let values = returns(&task, &model, &states, visits)?;
                    total.add(seed, optimal, values, previous);
                    previous = Some(values);
                }
            }
            for (visits, t) in BUDGETS.into_iter().zip(totals) {
                let [a, b, c, d, e] = t.regret.map(|x| x / TRIALS as f64);
                println!(
                    "width={width} source={source} visits={visits} regret={a:.8},{b:.8},{c:.8},{d:.8},{e:.8} drops={:?} diff={:+.8} wins={} losses={} worst={:.8} seed={}",
                    t.regressions,
                    t.gain / TRIALS as f64,
                    t.wins,
                    t.losses,
                    t.worst,
                    t.worst_seed
                );
                if width == 4 && source == "noisy" && visits == 48 && t.losses > 0 {
                    explain(t.worst_seed, t.worst)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn unexpanded_chance_children_keep_the_frozen_expectation() {
    let task = random_model(7332, 4).unwrap();
    let best = task.value_iteration(GAMMA, 0., STEPS).unwrap();
    let model = predictions(&task, "exact", 7332, &best.values).unwrap();
    let optimal = best.values.iter().sum::<f64>() / STATES as f64;
    let states = roots();
    let values = returns(&task, &model, &states, 3).unwrap();
    assert!(values.iter().all(|&x| (x - optimal).abs() < TOLERANCE));
    let [_, observed, _, _, predicted] = returns(&task, &model, &states, 6).unwrap();
    assert!((predicted - optimal).abs() < TOLERANCE);
    assert!(observed < predicted);
}

#[test]
fn exact_greedy_predictions_are_invariant_at_every_partial_depth() {
    for seed in [5201, 7332, 7333] {
        let task = random_model(seed, 4).unwrap();
        let best = task.value_iteration(GAMMA, 0., STEPS).unwrap();
        let model = predictions(&task, "exact", seed, &best.values).unwrap();
        let optimal = best.values.iter().sum::<f64>() / STATES as f64;
        let states = roots();
        for visits in BUDGETS {
            let [_, _, _, _, both] = returns(&task, &model, &states, visits).unwrap();
            assert!(
                (both - optimal).abs() < TOLERANCE,
                "seed {seed} visits {visits}"
            );
        }
    }
}

#[test]
fn incomplete_nodes_can_reinforce_a_wrong_prediction() {
    let seed = 7359;
    let task = random_model(seed, 4).unwrap();
    let best = task.value_iteration(GAMMA, 0., STEPS).unwrap();
    let model = predictions(&task, "noisy", seed, &best.values).unwrap();
    let [played, observed, predicted, keep, both] = proposals(&task, &model, &roots(), 48).unwrap();
    for policy in [&played, &observed, &predicted, &keep] {
        assert_eq!(policy[10][2], 1.);
    }
    assert_eq!(both[10][0], 1.);
    let [base, chance, decision, joint] = margins(&model, 10, 2, 0).unwrap();
    assert!(base < 0. && chance < 0. && decision < 0. && joint > 0.);
    let starts = [1. / STATES as f64; STATES];
    let report = task
        .compare_mixtures_from(&starts, &played, &both, GAMMA, STEPS)
        .unwrap();
    assert!(report.change() < -0.74);
    assert!((report.change() - report.states[10].contribution).abs() < TOLERANCE);
}

#[test]
fn consistent_predictions_bound_the_error_of_every_visited_root_action() {
    let states = roots();
    let rule = TreeRule {
        decision: Rule::GREEDY.into(),
        chance: ChanceBackup::Predicted,
        keep_prediction: true,
        prior_coverage: false,
        trace_decay: 1.,
        horizon: None,
        empirical_backup: false,
    };
    for seed in [5201, 7332, 7359] {
        let task = random_model(seed, 4).unwrap();
        let best = task.value_iteration(GAMMA, 0., STEPS).unwrap();
        for source in ["noisy", "exact"] {
            let model = predictions(&task, source, seed, &best.values).unwrap();
            let epsilon = model
                .nodes()
                .iter()
                .zip(&best.values)
                .map(|(n, v)| (n.value - v).abs())
                .fold(0., f64::max);
            for visits in [3, 6, 12, 48, 96] {
                let mut planner = Planner::new(&model, visits);
                planner.spec.noise = Noise::Zero;
                planner
                    .recurrent()
                    .inspect(states.iter().map(|s| (123, s)), |s, tree| {
                        let qs = tree.revalue(rule).unwrap();
                        assert_eq!(qs.len(), s.actions.len());
                        for b in qs {
                            let q = task
                                .action_value(s.state, b.action, GAMMA, &best.values)
                                .unwrap();
                            assert!(
                                (q - b.value).abs() <= GAMMA * epsilon + TOLERANCE,
                                "{seed} {source} {visits} state {} action {}: {q} {}",
                                s.state,
                                b.action,
                                b.value
                            );
                        }
                    })
                    .unwrap();
            }
        }
    }
}
