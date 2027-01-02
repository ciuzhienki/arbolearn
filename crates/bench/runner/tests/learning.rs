//! Measure complete table updates through public APIs. The timer excludes evaluation and output.

#[path = "../../../../examples/common/key_grid.rs"]
mod grid;

use arbolearn::rl::control::{EpsilonGreedy, QTable};
use arbolearn::rl::{Discrete, Policy, Step, Transition};
use arbolearn::rng::Rng;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn grid_run(expected: bool, steps: usize) -> Result<(Duration, u64)> {
    let start = Instant::now();
    let table = grid::train(31, expected, steps, 0.15)?;
    let time = start.elapsed();
    let report = grid::score(&table)?;
    assert_eq!(report.mean_length(), 10.0);
    assert_eq!(report.truncated(), 0);
    // Table iteration order varies. Add the weighted contributions in any order.
    let mut check = report.mean_length().to_bits() ^ report.mean_reward().to_bits();
    for (state, action, value) in table.entries() {
        let square = state.x + 5 * state.y + 20 * i8::from(state.key);
        let offset = square + action.0 + 2 * action.1;
        check = check.wrapping_add(value.to_bits().rotate_left(offset as u32));
    }
    Ok((time, check))
}

fn mask_run(actions: usize, steps: usize) -> Result<(Duration, u64)> {
    let mut q = QTable::default();
    let behavior = EpsilonGreedy::new(0.1)?;
    let mut rng = Rng::new(188);
    let mut row = Transition {
        observation: Discrete::new(0, (0..actions).collect::<Vec<_>>()),
        action: 1,
        next: Step::new(
            Discrete::new(1, (0..actions).rev().collect::<Vec<_>>()),
            0.0,
        ),
        info: (),
    };
    let mut check = 0u64;
    let start = Instant::now();
    for i in 0..steps {
        row.observation.state = i % 17;
        row.next.observation.state = (i + 1) % 17;
        row.action = q.policy(behavior).act(&row.observation, &mut rng)?.action;
        row.next.reward = f64::from(row.action == row.observation.state % actions);
        let result = q.expected_sarsa(&row, 0.1, 0.95, behavior)?;
        check = check.rotate_left(1) ^ result.after.to_bits() ^ row.action as u64;
    }
    Ok((start.elapsed(), check))
}

fn measure(name: &str, steps: usize, run: impl Fn(usize) -> Result<(Duration, u64)>) -> Result<()> {
    let (_, expected) = run(steps)?;
    let mut samples = [Duration::ZERO; 11];
    for sample in &mut samples {
        let (time, check) = run(steps)?;
        assert_eq!(check, expected);
        *sample = time;
    }
    samples.sort_unstable();
    let median = samples.get(samples.len() / 2).ok_or("empty timings")?;
    let ns = median.as_nanos() as f64 / steps as f64;
    println!("{name} steps={steps} median_ns_per_step={ns:.2} check={expected}");
    Ok(())
}

#[test]
#[ignore = "timing, run in release mode"]
fn cost_of_learning() -> Result<()> {
    measure("grid-q", 140_000, |n| grid_run(false, n))?;
    measure("grid-expected", 140_000, |n| grid_run(true, n))?;
    for actions in [4, 16, 17, 96] {
        measure(&format!("mask-{actions}"), 600_000 / actions, |n| {
            mask_run(actions, n)
        })?;
    }
    Ok(())
}
