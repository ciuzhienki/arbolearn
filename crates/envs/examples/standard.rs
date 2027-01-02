//! A small seeded suite. Compare untrained and trained policies on the same 100 fresh starts.

use arbolearn::rl::control::{EpsilonGreedy, QTable};
use arbolearn::rl::evolution::{CemConfig, CrossEntropy};
use arbolearn::rl::{Decision, Discrete, Report, evaluate};
use arbolearn::rng::Rng;
use arbolearn_envs::{
    Acrobot, CartPole, CliffWalking, FrozenLake, MountainCar, MountainCarContinuous, Pendulum, Task,
};
use std::convert::Infallible;
use std::num::NonZeroUsize;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const VALIDATION: u64 = 27182;
const TRIALS: usize = 100;

fn display(name: &str, seed: u64, budget: usize, before: &Report, after: &Report) -> Result<f64> {
    let delta = after.paired_rewards(before)?;
    println!(
        "{name:<26} seed={seed:3} steps={budget:7} return={:8.2} to {:8.2} se={:.3} timeouts={}",
        before.mean_reward(),
        after.mean_reward(),
        delta.standard_error.ok_or("too few trials")?,
        after.truncated()
    );
    Ok(after.mean_reward())
}

fn table<T>(task: T, seed: u64, steps: usize) -> Result<f64>
where
    T: Task<Observation = Discrete<usize, usize>, Action = usize> + Clone,
    T::Error: std::fmt::Debug + 'static,
{
    let spec = task.spec();
    let limit = spec.max_steps.map_or(200, NonZeroUsize::get);
    let score = |table: &QTable<usize, usize>| {
        evaluate(
            task.clone(),
            &mut table.policy(EpsilonGreedy::GREEDY),
            VALIDATION,
            TRIALS,
            limit,
        )
    };
    let mut runner = task
        .clone()
        .runner(seed)
        .with_time_limit(NonZeroUsize::new(limit).ok_or("no steps")?);
    let mut table = QTable::default();
    let before = score(&table)?;
    let explore = EpsilonGreedy::new(0.15)?;
    for i in 0..steps {
        let row = runner.step(&mut table.policy(explore))?;
        let rate = 0.35 / (1.0 + 20.0 * i as f64 / steps as f64);
        table.q_learning(&row, rate, 0.98)?;
    }
    display(&spec.id, seed, steps, &before, &score(&table)?)
}

fn optimize<T: Task + Default>(
    seed: u64,
    width: usize,
    act: impl Fn(&[f64], &T::Observation) -> T::Action,
) -> Result<f64>
where
    T::Observation: Clone,
    T::Error: std::fmt::Debug + 'static,
{
    let spec = T::default().spec();
    let limit = spec.max_steps.ok_or("no time limit")?.get();
    let score = |p: &[f64], starts, trials| {
        let mut actor =
            |obs: &T::Observation, _: &mut Rng| Ok::<_, Infallible>(Decision::new(act(p, obs)));
        evaluate(T::default(), &mut actor, starts, trials, limit)
    };
    let mut optimizer = CrossEntropy::new(
        vec![0.0; width],
        1.0,
        CemConfig {
            population: 48,
            elite: 6,
            floor: 0.04,
        },
        seed,
    )?;
    let before = score(optimizer.center(), VALIDATION, TRIALS)?;
    let mut steps: usize = 0;
    for _ in 0..12 {
        optimizer.step(|p, starts| {
            score(p, starts, 4).map(|report| {
                steps += report.episodes().iter().map(|e| e.steps).sum::<usize>();
                report.mean_reward()
            })
        })?;
    }
    let after = score(optimizer.center(), VALIDATION, TRIALS)?;
    display(&spec.id, seed, steps, &before, &after)
}

fn signal(weights: &[f64], features: &[f32]) -> f64 {
    weights
        .iter()
        .zip(features)
        .map(|(w, &x)| w * f64::from(x))
        .sum()
}

fn suite(seed: u64) -> Result<[f64; 8]> {
    Ok([
        table(FrozenLake::default(), seed, 120_000)?,
        table(FrozenLake::large(), seed, 1_000_000)?,
        table(CliffWalking::default(), seed, 60_000)?,
        optimize::<CartPole>(seed, 4, |w, obs| usize::from(signal(w, &obs.state) > 0.0))?,
        optimize::<MountainCar>(seed, 2, |w, obs| {
            let [x, v] = obs.state;
            usize::from(signal(w, &[x, 30.0 * v]) > 0.0) * 2
        })?,
        optimize::<MountainCarContinuous>(seed, 2, |w, &[x, v]| {
            [(signal(w, &[x, 30.0 * v]) * 2.0).tanh() as f32]
        })?,
        optimize::<Acrobot>(seed, 6, |w, obs| {
            usize::from(signal(w, &obs.state) > 0.0) * 2
        })?,
        optimize::<Pendulum>(seed, 5, |w, &[c, s, v]| {
            let features = [s, v, s * c, v * c, v * c * c];
            [2.0 * (signal(w, &features) * 4.0).tanh() as f32]
        })?,
    ])
}

fn main() -> Result<()> {
    for seed in [37, 83, 191] {
        suite(seed)?;
    }
    Ok(())
}

#[test]
fn learn_grid_control_and_continuous_tasks() -> Result<()> {
    let [
        lake,
        large,
        cliff,
        balance,
        mountain,
        throttle,
        swing,
        pendulum,
    ] = suite(37)?;
    assert!(lake > 0.45);
    assert!(large > 0.35);
    assert!(cliff >= -15.0);
    assert!(balance > 420.0);
    assert!(mountain > -170.0 && throttle > 60.0);
    assert!(swing > -300.0 && pendulum > -850.0);
    Ok(())
}
