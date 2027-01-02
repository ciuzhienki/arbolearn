//! Time the proposed production solver and full scans in balanced orders.

use base::{
    rl::mdp::{Mdp, Solution},
    rng::Rng,
};
use std::{hint::black_box, io::BufRead, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CASES: [&str; 9] = [
    "lake", "stock", "dispatch", "loose", "cycle", "early", "ties", "outlier", "two",
];
const ORDER: [&str; 4] = ["abdc", "bcad", "cdba", "dacb"];

#[derive(Clone, Copy)]
struct Plan {
    gamma: f64,
    tolerance: f64,
    limit: usize,
}

include!(env!("SUPPORT"));

macro_rules! generator {
    ($module:ident,$lib:ident,$env:ident) => {
        mod $module {
            use super::Result;
            use $env::{CliffWalking, FrozenLake};
            use $lib::{
                rl::mdp::{Branch, Mdp},
                rng::Rng,
            };
            const POOL: usize = 8;
            include!(env!("TASKS"));

            pub(super) fn draw(case: &str, seed: u64) -> Result<(Mdp, usize)> {
                let mut rng = Rng::new(seed);
                if case == "ties" {
                    return Ok((
                        Mdp::new(
                            0,
                            (0..32)
                                .map(|s| vec![vec![Branch::new(1., (s + 1) % 32, 1.)]; 32])
                                .collect(),
                        )?,
                        0,
                    ));
                }
                if matches!(case, "cycle" | "early" | "outlier" | "regular") {
                    let periods = if matches!(case, "cycle" | "early") {
                        96
                    } else {
                        1
                    };
                    let mut rows = Vec::with_capacity(periods * STOCK);
                    for period in 0..periods {
                        let model = inventory(&mut rng)?;
                        for s in 0..STOCK {
                            let mut actions = Vec::with_capacity(STOCK);
                            for a in 0..STOCK {
                                let mut law = model.outcomes(s, a).unwrap().to_vec();
                                for edge in &mut law {
                                    edge.next += ((period + 1) % periods) * STOCK;
                                    if case == "outlier" && s == STOCK - 1 && a == STOCK - 1 {
                                        edge.reward = -((1_u64 << 48) as f64);
                                    }
                                }
                                actions.push(law);
                            }
                            rows.push(actions);
                        }
                    }
                    return Ok((Mdp::new(0, rows)?, 0));
                }
                let world = match case {
                    "dispatch" => World {
                        mdp: dispatch(&mut rng)?,
                        rates: vec![],
                    },
                    "lake" => World::new("lake8", &mut rng)?,
                    _ => World::new("stock", &mut rng)?,
                };
                let mut observations = 0;
                let result = world.sample(&mut rng, &mut observations)?;
                Ok((result, observations))
            }
        }
    };
}

generator!(original, base, base_envs);
generator!(candidate, trial, trial_envs);
generator!(no_skip, forced, forced_envs);
generator!(meter, counted, counted_envs);

fn tolerance(model: &Mdp) -> Result<f64> {
    let v = vec![0.; model.states()];
    let mut high = 0_f64;
    for s in 0..model.states() {
        let mut best = f64::NEG_INFINITY;
        for &a in model.legal(s).unwrap() {
            best = best.max(model.action_value(s, a, 0.9, &v)?);
        }
        high = high.max(best.abs());
    }
    Ok(0.95 * high)
}

fn record(panel: &str, index: usize, seed: u64, order: usize, case: &str) -> Result<()> {
    let (a, observations) = original::draw(case, seed)?;
    let (b, n) = candidate::draw(case, seed)?;
    let (c, m) = no_skip::draw(case, seed)?;
    assert_eq!(observations, n);
    assert_eq!(observations, m);
    check_inputs!(a, b);
    check_inputs!(a, c);
    let loose = matches!(case, "loose" | "early");
    let plan = Plan {
        gamma: 0.9,
        tolerance: if loose { tolerance(&a)? } else { 1e-12 },
        limit: match case {
            "cycle" => 32,
            "two" => 2,
            _ => 1024,
        },
    };
    let baseline = || a.value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let test = || b.value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let full = || c.value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let reference = baseline()?;
    check_outputs!(reference, test()?);
    check_outputs!(reference, full()?);
    if loose {
        assert_eq!(reference.sweeps, 1);
    }
    if case == "outlier" {
        let (normal, _) = original::draw("regular", seed)?;
        check_outputs!(
            reference,
            normal.value_iteration(plan.gamma, plan.tolerance, plan.limit)?
        );
    }
    let repeats = match case {
        "dispatch" => 8,
        "loose" | "two" => 16,
        _ => 1,
    };
    let layout = ORDER[(index + usize::from(panel == "b")) % ORDER.len()];
    let mut times = Vec::with_capacity(8);
    for mark in layout.bytes().chain(layout.bytes().rev()) {
        let ns = match mark {
            b'a' | b'd' => elapsed(repeats, baseline)?,
            b'b' => elapsed(repeats, test)?,
            b'c' => elapsed(repeats, full)?,
            _ => unreachable!(),
        };
        times.push(ns);
    }
    let (c, fit) = meter::draw(case, seed)?;
    assert_eq!(fit, observations);
    check_inputs!(a, c);
    counted::rl::mdp::take_counts();
    check_outputs!(
        reference,
        c.value_iteration(plan.gamma, plan.tolerance, plan.limit)?
    );
    let [q, edges, inspect, reads] = counted::rl::mdp::take_counts();
    check_outputs!(reference, replay(&a, plan)?);
    let mut legal = 0;
    let mut terms = 0;
    for s in 0..a.states() {
        let row = a.legal(s).unwrap();
        legal += row.len();
        for &action in row {
            terms += a.outcomes(s, action).unwrap().len();
        }
    }
    let times = times
        .into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let values = reference
        .values
        .iter()
        .map(|x| format!("{:016x}", x.to_bits()))
        .collect::<Vec<_>>()
        .join(",");
    let actions = reference
        .actions
        .iter()
        .map(|x| x.map_or_else(|| "-".to_string(), |a| a.to_string()))
        .collect::<Vec<_>>()
        .join(",");
    let states = a.states();
    let sweeps = reference.sweeps;
    let tolerance = plan.tolerance.to_bits();
    let residual = reference.residual.to_bits();
    println!(
        "{panel}\t{index}\t{seed}\t{order}\t{case}\t{repeats}\t{layout}\t{observations}\t{states}\t{legal}\t{terms}\t{sweeps}\t{tolerance:016x}\t{residual:016x}\t{q}\t{edges}\t{inspect}\t{reads}\t{values}\t{actions}\t{times}"
    );
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "panel\tindex\tseed\torder\tcase\trepeats\tlayout\tobservations\tstates\tlegal\tterms\tsweeps\ttolerance\tresidual\tq\tedges\tinspect\treads\tvalues\tactions\ttimes"
    );
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let panel = fields.next().ok_or("missing panel")?;
        let index = fields.next().ok_or("missing index")?.parse()?;
        let seed = fields.next().ok_or("missing seed")?.parse()?;
        if !matches!(panel, "a" | "b") || fields.next().is_some() {
            return Err("unknown input".into());
        }
        let mut order = CASES;
        Rng::new(seed).shuffle(&mut order);
        for (i, case) in order.into_iter().enumerate() {
            record(panel, index, seed, i, case)?;
        }
    }
    Ok(())
}
