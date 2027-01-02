//! Learn to fetch a key before going through a locked door. Only the environment knows the map.
//! Each step costs one. The exit pays an additional ten. A time limit keeps early trials short.
//!
//!     S . # . G
//!     . . # . .
//!     . . D . .
//!     K . # . .

#[path = "common/key_grid.rs"]
mod grid;
#[path = "key_grid/priority.rs"]
mod priority;
use arbolearn::rl::control::EpsilonGreedy;
use arbolearn::rl::returns::NStep;
use arbolearn::rl::training::{ReplayConfig, ReplayTrainer};
use arbolearn::rl::{Runner, step_batch};
use arbolearn::rng::Rng;
use grid::{LIMIT, Position, Table, score};
use std::num::NonZeroUsize;

fn train(seed: u64, on_policy: bool) -> Result<Table, Box<dyn std::error::Error>> {
    grid::train(seed, on_policy, 10_000, 0.15)
}

// Eight streams, each with its own three-step queue. Replay can sample across all of them.
fn train_replay(seed: u64) -> Result<Table, Box<dyn std::error::Error>> {
    let mut streams = Rng::new(seed);
    let limit = NonZeroUsize::new(LIMIT).ok_or("zero limit")?;
    let mut runners = (0..8)
        .map(|_| Runner::new(Position::default(), streams.next_u64()).with_time_limit(limit))
        .collect::<Vec<_>>();
    let horizon = NonZeroUsize::new(3).ok_or("zero horizon")?;
    let mut queues = vec![NStep::new(horizon, grid::GAMMA)?; runners.len()];
    let mut replay = ReplayTrainer::new(
        ReplayConfig {
            capacity: 2048,
            warmup: 128,
            every: 8,
            updates: 1,
            batch_size: 16,
        },
        streams.next_u64(),
    )?;
    let mut rows = Vec::new();
    let mut table = Table::default();
    let behavior = EpsilonGreedy::new(0.15)?;
    for round in 1..=1250 {
        step_batch(&mut runners, &mut table.policy(behavior), &mut rows)?;
        for (queue, row) in queues.iter_mut().zip(rows.drain(..)) {
            queue.push_into(row, &mut replay)?;
            if round == 1250 {
                queue.finish_into(&mut replay)?;
            }
        }
        let mut learner = table.learner(0.2, grid::GAMMA, EpsilonGreedy::GREEDY)?;
        while replay.update(&mut learner)?.is_some() {}
    }
    debug_assert_eq!(replay.seen(), 10_000);
    Ok(table)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match std::env::args().nth(1).as_deref() {
        Some("--priority-curve") => return priority::study(false),
        Some("--priority-confirm") => return priority::study(true),
        _ => {}
    }
    for (label, model) in [
        ("Untrained", Table::default()),
        ("Q-learning", train(31, false)?),
        ("Expected SARSA", train(31, true)?),
        ("3-step replay", train_replay(31)?),
    ] {
        let r = score(&model)?;
        println!(
            "{label:16}  mean reward {:6.2}  steps {:5.2}  timeouts {}/100",
            r.mean_reward(),
            r.mean_length(),
            r.truncated()
        );
    }
    Ok(())
}

#[test]
fn all_updates_find_a_shortest_path_for_every_seed() -> Result<(), Box<dyn std::error::Error>> {
    assert!(score(&Table::default())?.truncated() > 50);
    // Three steps to the key, then four horizontal and three vertical steps to the exit.
    for seed in [31, 44, 150] {
        for table in [train(seed, false)?, train(seed, true)?, train_replay(seed)?] {
            let report = score(&table)?;
            assert_eq!(report.truncated(), 0);
            assert!(
                report
                    .episodes()
                    .iter()
                    .all(|e| e.steps == 10 && e.reward == 0.0)
            );
            assert_eq!(
                table
                    .entries()
                    .filter(|(s, _, _)| s.x == 2 && !s.key)
                    .count(),
                0
            );
        }
    }
    Ok(())
}
