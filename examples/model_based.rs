//! Learn the dynamics from random experience, then improve a partial value function with search.
//! No game implementation or access to the simulator's transition table is needed.

use arbolearn::rl::{
    Discrete,
    control::{EpsilonGreedy, QTable},
    evaluate,
    mdp::{Empirical, Mdp},
    planning::{FiniteModel, Planner},
    reanalyze, select_by_return,
};
use arbolearn::search::{Noise, RootPolicy};
use arbolearn_envs::{FrozenLake, Task};
use std::collections::BTreeMap;

const GAMMA: f64 = 0.97;
const STARTS: u64 = 8042;
const SEEDS: [u64; 10] = [251, 271, 293, 313, 347, 373, 397, 421, 457, 479];
type Policy = QTable<usize, usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug)]
struct Scores {
    states: usize,
    pairs: usize,
    short: f64,
    once: f64,
    narrow: f64,
    last: f64,
    search: f64,
    selected: usize,
    converged: f64,
    delta: f64,
    error: f64,
}

fn improve(
    model: &Mdp,
    initial: &[f64],
    replay: &BTreeMap<usize, Discrete<usize, usize>>,
    rounds: usize,
    visits: u32,
) -> Result<Vec<Policy>> {
    let mut values = initial.to_vec();
    let mut policies = Vec::with_capacity(rounds);
    let forecast = FiniteModel::new(model, GAMMA, Some(initial))?;
    let mut planner = Planner::new(forecast, visits);
    planner.spec.noise = Noise::Zero;
    planner.spec.root = RootPolicy::Interior;
    for round in 0..rounds {
        // Refresh the critic between rounds. All roots in a round see the same graph and values.
        if round > 0 {
            planner.evaluator.update_values(&values)?;
        }
        let labels = reanalyze(
            &mut planner.recurrent(),
            replay.values().map(|obs| (obs.state as u64, obs)),
        )?;
        let mut policy = QTable::default();
        for (obs, label) in replay.values().zip(labels) {
            *values.get_mut(obs.state).ok_or("missing state")? =
                label.info.value.ok_or("no target value")?;
            policy.set(obs.state, label.action, 1.0)?;
        }
        policies.push(policy);
    }
    Ok(policies)
}

// Only the fitted model is available during selection. Account for these extra rollouts separately.
fn select<'a>(model: &Mdp, policies: &'a [Policy]) -> Result<(usize, &'a Policy)> {
    let best = select_by_return(policies, |policy| {
        evaluate(
            model.clone(),
            &mut policy.policy(EpsilonGreedy::GREEDY),
            119,
            128,
            100,
        )
    })?;
    Ok((best.index + 1, best.choice))
}

fn run(task: FrozenLake, seed: u64, samples: usize, sweeps: usize) -> Result<Scores> {
    let mut runner = task.clone().runner(seed);
    let behavior = QTable::default();
    let mut explore = behavior.policy(EpsilonGreedy::UNIFORM);
    let mut model = Empirical::new(16, 4)?;
    let mut replay = BTreeMap::new();
    for _ in 0..samples {
        let row = runner.step(&mut explore)?;
        model.observe(&row)?;
        // The model and the action mask depend only on the tile. Keep one real observation per tile.
        replay
            .entry(row.observation.state)
            .or_insert(row.observation);
    }
    let snapshot = model.snapshot(0)?;
    let mut short = snapshot.value_iteration(GAMMA, 0.0, sweeps)?;
    let once = improve(&snapshot, &short.values, &replay, 1, 256)?;
    let narrow = improve(&snapshot, &short.values, &replay, 16, 16)?;
    let balanced = improve(&snapshot, &short.values, &replay, 4, 64)?;
    let (selected, policy) = select(&snapshot, &balanced)?;

    // Evaluate every committed policy from exactly the same starts in the real task.
    let score = |policy: &Policy| {
        evaluate(
            task.clone(),
            &mut policy.policy(EpsilonGreedy::GREEDY),
            STARTS,
            512,
            100,
        )
    };
    let single = score(once.last().ok_or("missing one-pass policy")?)?;
    let many = score(narrow.last().ok_or("missing narrow policy")?)?;
    let last = score(balanced.last().ok_or("missing final policy")?)?;
    let before = evaluate(task.clone(), &mut short, STARTS, 512, 100)?;
    let after = score(policy)?;
    let diff = after.paired_rewards(&single)?;
    // This reference solves the same learned model after the planner has committed its targets.
    let mut solved = snapshot.value_iteration(GAMMA, 1e-10, 2000)?;
    let reference = evaluate(task, &mut solved, STARTS, 512, 100)?;
    Ok(Scores {
        states: replay.len(),
        pairs: replay.values().map(|obs| obs.actions.len()).sum(),
        short: before.mean_reward(),
        once: single.mean_reward(),
        narrow: many.mean_reward(),
        selected,
        last: last.mean_reward(),
        search: after.mean_reward(),
        converged: reference.mean_reward(),
        delta: diff.mean_delta,
        error: diff.standard_error.ok_or("missing paired error")?,
    })
}

fn main() -> Result<()> {
    for (name, task) in [
        ("dry", FrozenLake::dry()),
        ("slippery", FrozenLake::default()),
    ] {
        let mut totals = [0.0; 6];
        let mut wins = 0;
        for seed in SEEDS {
            let scores = run(task.clone(), seed, 32_000, 3)?;
            let rewards = [
                scores.short,
                scores.once,
                scores.narrow,
                scores.last,
                scores.search,
                scores.converged,
            ];
            for (sum, reward) in totals.iter_mut().zip(rewards) {
                *sum += reward;
            }
            wins += usize::from(scores.delta > 0.0);
            println!(
                "{name}, seed {seed}, {} states, {} pairs, 3 sweeps {:.4}, 1x256 {:.4}, 16x16 {:.4}, 4x64 last {:.4}, selected {:.4} (round {}), converged {:.4}, paired difference {:+.4} (SE {:.4})",
                scores.states,
                scores.pairs,
                scores.short,
                scores.once,
                scores.narrow,
                scores.last,
                scores.search,
                scores.selected,
                scores.converged,
                scores.delta,
                scores.error
            );
        }
        let [short, once, narrow, last, selected, converged] =
            totals.map(|x| x / SEEDS.len() as f64);
        println!(
            "{name} means, 3 sweeps {short:.6}, 1x256 {once:.6}, 16x16 {narrow:.6}, 4x64 last {last:.6}, selected {selected:.6}, converged {converged:.6}, selected beat 1x256 on {wins}/{} seeds",
            SEEDS.len()
        );
    }
    Ok(())
}

#[test]
fn reanalysis_backs_up_distant_rewards_without_reading_the_map() {
    let scores = run(FrozenLake::dry(), 37, 32_000, 3).unwrap();
    assert_eq!((scores.states, scores.pairs), (11, 44));
    assert_eq!(scores.short, 0.0);
    assert_eq!(scores.search, 1.0);
    assert_eq!(scores.search, scores.converged);
}

#[test]
fn a_stochastic_model_selects_on_simulated_starts_before_evaluation() {
    let scores = run(FrozenLake::default(), 251, 32_000, 3).unwrap();
    assert_eq!((scores.states, scores.pairs), (11, 44));
    assert!((1..=4).contains(&scores.selected));
    assert!(scores.delta > 0.0);
    assert!((scores.search - scores.once - scores.delta).abs() < 1e-10);
    assert!(scores.error > 0.0);
}
