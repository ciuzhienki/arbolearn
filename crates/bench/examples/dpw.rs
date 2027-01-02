//! Paired control problem for MCTS.jl. Compare every sampled root action, score, visit count, and call count before timing.

use arbolearn::rng::Rng;
use arbolearn::sampled::{Tree, TreeConfig, Widening};
use arbolearn::utility::Backup;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const DEPTH: u32 = 6;
const GAMMA: f64 = 0.95;
const COST: f64 = 0.125;

fn start(index: usize, cases: usize) -> f64 {
    2. * ((index as f64 + 0.5) / cases as f64) - 1.
}

fn search(id: usize, cases: usize, visits: u32, random: bool) -> Result<(Tree<f64, f64>, f64)> {
    let config = TreeConfig {
        simulations: visits,
        max_depth: DEPTH,
        exploration: 0.5,
        outcomes: if random {
            Widening::Sqrt
        } else {
            Widening::ONE
        },
        ..Default::default()
    };
    let mut tree = Tree::new(start(id, cases), config, 20261221 + id as u64)?;
    while let Some(query) = tree.request(|_, rng| 2. * rng.open01() - 1.)? {
        let x = *query.state;
        let a = query.action;
        let noise = if random {
            (2. * Rng::new(query.seed).open01() - 1.) * 0.125
        } else {
            0.
        };
        let next = 0.5 * x + a + noise;
        let edge = Backup {
            reward: -(x * x + COST * (a * a)),
            discount: GAMMA,
        };
        tree.resolve(edge, 0., Some(next))?;
    }
    // MCTS.jl recommends the first highest mean.
    let best = tree
        .policy()
        .reduce(|b, m| if m.mean > b.mean { m } else { b })
        .ok_or("empty root")?
        .action;
    Ok((tree, best))
}

// Finite scalar linear quadratic control. With |x| <= 1 initially, any first action gives |x'| <= 1.625. All optimal future controls fit in the interval. Additive zero-mean noise adds an action-independent cost.
fn regret(x: f64, a: f64) -> f64 {
    let mut p = 0.;
    for _ in 1..DEPTH {
        let z = GAMMA * p;
        p = 1. + 0.25 * z * COST / (COST + z);
    }
    let w = COST + GAMMA * p;
    let optimal = -0.5 * GAMMA * p * x / w;
    w * (a - optimal).powi(2)
}

fn report(cases: usize, visits: u32, random: bool, details: bool) -> Result<()> {
    let mut scores = [0.; 3];
    let mut calls = 0u64;
    let mut changed = 0;
    for i in 0..cases {
        let (tree, best) = search(i, cases, visits, random)?;
        let most = tree
            .policy()
            .max_by_key(|m| m.visits)
            .ok_or("no visits")?
            .action;
        changed += usize::from(best != most);
        let x = start(i, cases);
        let oracle = tree
            .policy()
            .map(|m| regret(x, m.action))
            .fold(f64::INFINITY, f64::min);
        scores[0] += regret(x, best);
        scores[1] += regret(x, most);
        scores[2] += oracle;
        calls += u64::from(tree.samples());
        if details {
            let mut row = format!("root {i} {} {best}", tree.samples());
            use std::fmt::Write;
            for m in tree.policy() {
                write!(row, " {} {} {}", m.action, m.visits, m.mean)?;
            }
            println!("{row}");
        }
    }
    let [mean, visits_loss, oracle] = scores.map(|v| v / cases as f64);
    println!(
        "cases={cases} visits={visits} noise={random} calls={calls} changed={changed} regret_mean={mean:.9} regret_visits={visits_loss:.9} regret_oracle={oracle:.9}"
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "dpw [study | rows CASES VISITS BOOL | time CASES VISITS BOOL]";
    let mode = args.next().unwrap_or_else(|| "study".to_owned());
    if mode == "study" && args.len() == 0 {
        for random in [false, true] {
            for visits in [16, 64, 256, 1024] {
                report(256, visits, random, false)?;
            }
        }
        return Ok(());
    }
    let cases = args.next().ok_or(usage)?.parse::<usize>()?;
    let visits = args.next().ok_or(usage)?.parse::<u32>()?;
    let random = args.next().ok_or(usage)?.parse::<bool>()?;
    if cases == 0 || visits == 0 || args.next().is_some() {
        return Err(usage.into());
    }
    match mode.as_str() {
        "rows" => report(cases, visits, random, true),
        "time" => {
            for i in 0..4 {
                std::hint::black_box(search(i % cases, cases, visits, random)?);
            }
            let start = Instant::now();
            let mut sum = 0.;
            for i in 0..cases {
                sum += search(i, cases, visits, random)?.1;
            }
            println!("{} {sum}", start.elapsed().as_nanos());
            Ok(())
        }
        _ => Err(usage.into()),
    }
}

#[test]
fn control_problem_has_bounded_optimal_actions_and_matching_widths() {
    for random in [false, true] {
        for i in 0..32 {
            let (tree, a) = search(i, 32, 64, random).unwrap();
            assert_eq!(tree.policy().count(), 8);
            assert_eq!(tree.policy().map(|m| m.visits).sum::<u32>(), 64);
            assert!(tree.samples() <= 64);
            let x = start(i, 32);
            let loss = regret(x, a);
            assert!(loss.is_finite() && loss >= 0.);
            assert!(regret(x, -0.45 * x) <= regret(x, 0.));
        }
    }
}
