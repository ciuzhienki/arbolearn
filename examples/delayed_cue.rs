//! Partial observation. A light flashes once. Two steps later, choose its side from memory.
//!
//! Compare the same learner with one, two, and three frames. The policy can see only the frame history.

use arbolearn::rl::control::{EpsilonGreedy, QTable};
use arbolearn::rl::{Discrete, Env, EnvExt, Runner, evaluate_batch};
use std::num::NonZeroUsize;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[path = "common/cue.rs"]
mod cue;
use cue::{Action, Light, Screen};

type View = Discrete<Vec<Screen>, Action>;
type Table = QTable<Vec<Screen>, Action>;

fn task(
    depth: NonZeroUsize,
) -> impl Env<Observation = View, Action = Action, Reward = f64, Error = &'static str> {
    Light::new(1).stack(depth).map_observation(|frames| {
        let legal = match frames.last() {
            Some(Screen::Choose) => vec![Action::Choose(false), Action::Choose(true)],
            Some(Screen::Flash(_) | Screen::Blank) => vec![Action::Wait],
            Some(Screen::Finished) | None => Vec::new(),
        };
        Discrete::new(frames, legal)
    })
}

fn experiment(depth: usize, seed: u64) -> Result<f64> {
    let depth = NonZeroUsize::new(depth).ok_or("expected a positive history length")?;
    let mut runner = Runner::new(task(depth), seed);
    let mut table = Table::default();
    let explore = EpsilonGreedy::new(0.2)?;
    for _ in 0..1500 {
        let row = runner.step(&mut table.policy(explore))?;
        table.q_learning(&row, 0.15, 1.0)?;
    }
    let mut greedy = table.policy(EpsilonGreedy::GREEDY);
    let report = evaluate_batch(|| task(depth), &mut greedy, 394, 4096, 3, 16)?;
    Ok(report.mean_reward())
}

fn main() -> Result<()> {
    for depth in 1..=3 {
        println!(
            "History length {depth}, {:.2}% correct on 4096 new trials.",
            100.0 * experiment(depth, 17)?
        );
    }
    Ok(())
}

#[test]
fn only_the_longest_history_keeps_the_flash_until_the_choice() -> Result<()> {
    for seed in [17, 61, 103] {
        for depth in [1, 2] {
            assert!((0.47..0.53).contains(&experiment(depth, seed)?));
        }
        assert_eq!(experiment(3, seed)?, 1.0);
    }
    Ok(())
}
