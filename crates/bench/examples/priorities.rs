//! Compare three schedules for the same fully expanded greedy backup.
//!
//!     cargo run --release -p arbolearn-bench --example priorities
//!
//! Time model planning and residual checks. Construct transitions outside
//! the clock. All solvers start from zero and return a policy with the same
//! one-step readout. Reject a run if its residual or agreement check fails.

use arbolearn::rl::mdp::{Branch, Error, Mdp};
use arbolearn::root::Rule;
use std::hint::black_box;
use std::time::Instant;

const TOLERANCE: f64 = 1e-10;
const REPEATS: usize = 15;

fn chain(n: usize, stay: f64) -> Result<Mdp, Error> {
    let mut rows = Vec::with_capacity(n + 1);
    for i in 0..n {
        let goal = f64::from(i + 1 == n);
        rows.push(vec![vec![
            Branch::new(stay, i, 0.),
            Branch::new(1. - stay, i + 1, goal),
        ]]);
    }
    rows.push(vec![vec![]]);
    Mdp::new(0, rows)
}

fn mixing(n: usize, fanout: usize) -> Result<Mdp, Error> {
    let mut rows = Vec::with_capacity(n);
    for state in 0..n {
        let mut actions = Vec::with_capacity(2);
        for action in 0..2 {
            let reward = ((state * 13 + action * 7) % n) as f64 / n as f64;
            let chances = (0..fanout)
                .map(|j| Branch::new(1. / fanout as f64, (state + 1 + j + action) % n, reward))
                .collect();
            actions.push(chances);
        }
        rows.push(actions);
    }
    Mdp::new(0, rows)
}

struct Run {
    micros: f64,
    updates: usize,
    backups: usize,
    residual: f64,
    values: Vec<f64>,
}

#[derive(Clone, Copy)]
enum Schedule {
    Full,
    Priority,
    Components,
}

fn solve(model: &Mdp, live: usize, gamma: f64, schedule: Schedule) -> Result<Run, Error> {
    let start = Instant::now();
    let (policy, updates, backups, residual) = match schedule {
        Schedule::Components => {
            let run = model.topological_iteration(gamma, TOLERANCE, 10_000, Rule::GREEDY, None)?;
            (run.policy, run.updates, run.backups, run.residual)
        }
        Schedule::Priority => {
            let run =
                model.prioritized_sweeping(gamma, TOLERANCE, live * 10_000, Rule::GREEDY, None)?;
            (run.policy, run.updates, run.backups, run.residual)
        }
        Schedule::Full => {
            let run = model.iterate(gamma, TOLERANCE, 10_000, Rule::GREEDY)?;
            (
                run.policy,
                live * run.sweeps,
                live * (run.sweeps + 1),
                run.residual,
            )
        }
    };
    let micros = start.elapsed().as_secs_f64() * 1e6;
    Ok(Run {
        micros,
        updates,
        backups,
        residual,
        values: black_box(policy.source.continuation()).to_vec(),
    })
}

fn compare(name: &str, model: Mdp, live: usize, gamma: f64) -> Result<(), Error> {
    let a = solve(&model, live, gamma, Schedule::Full)?;
    let b = solve(&model, live, gamma, Schedule::Priority)?;
    let c = solve(&model, live, gamma, Schedule::Components)?;
    let gap = [&b, &c]
        .iter()
        .flat_map(|r| a.values.iter().zip(&r.values))
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    let bound = if gamma == 1. {
        0.
    } else {
        2. * TOLERANCE / (1. - gamma)
    };
    assert!(gap <= bound && [&a, &b, &c].iter().all(|r| r.residual <= TOLERANCE));
    let mut dense = [0.; REPEATS];
    let mut priority = [0.; REPEATS];
    let mut components = [0.; REPEATS];
    let mut order = [Schedule::Full, Schedule::Priority, Schedule::Components];
    for ((u, v), w) in dense.iter_mut().zip(&mut priority).zip(&mut components) {
        for schedule in order {
            let time = solve(&model, live, gamma, schedule)?.micros;
            match schedule {
                Schedule::Full => *u = time,
                Schedule::Priority => *v = time,
                Schedule::Components => *w = time,
            }
        }
        order.rotate_left(1);
    }
    let median = |mut samples: [f64; REPEATS]| {
        samples.sort_by(f64::total_cmp);
        samples.get(REPEATS / 2).copied().unwrap_or_default()
    };
    println!(
        "{name} live={live} gamma={gamma} gap={gap:e} full_updates={} full_backups={} full_us={:.3} priority_updates={} priority_backups={} priority_us={:.3} component_updates={} component_backups={} component_us={:.3}",
        a.updates,
        a.backups,
        median(dense),
        b.updates,
        b.backups,
        median(priority),
        c.updates,
        c.backups,
        median(components),
    );
    Ok(())
}

fn main() -> Result<(), Error> {
    for n in [32, 512, 2048] {
        compare("chain", chain(n, 0.)?, n, 1.)?;
    }
    compare("retry", chain(128, 0.15)?, 128, 0.98)?;
    for fanout in [2, 8, 32] {
        compare(&format!("mix-{fanout}"), mixing(32, fanout)?, 32, 0.65)?;
    }
    Ok(())
}
