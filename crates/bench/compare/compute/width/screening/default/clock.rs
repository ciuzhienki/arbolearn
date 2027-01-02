//! Whole solves on repeated and new MDP families. Check every bit before reporting time.

use base::{
    rl::mdp::{Mdp, Solution},
    rng::Rng,
};
use std::{hint::black_box, io::BufRead, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CASES: [&str; 24] = [
    "lake",
    "stock",
    "dispatch",
    "loose",
    "cycle",
    "early",
    "ties",
    "outlier",
    "two",
    "storage",
    "shuffled",
    "thin",
    "cutoff",
    "late",
    "offset",
    "variable",
    "queue",
    "overhaul",
    "fresh",
    "even",
    "alternating",
    "descending",
    "narrow",
    "sparse",
];
const ORDERS: [&str; 5] = ["abecd", "bcade", "cdbea", "decab", "eadbc"];

#[derive(Clone, Copy)]
struct Plan {
    gamma: f64,
    tolerance: f64,
    limit: usize,
}

include!(env!("SUPPORT"));

macro_rules! models {
    ($name:ident, $old:ident, $common:ident, $lib:ident, $envs:ident) => {
        generator!($old, $lib, $envs);
        extend!($common, $lib, $old);
        mod $name {
            use super::{Result, $common};
            use $lib::{
                rl::mdp::{Branch, Mdp},
                rng::Rng,
            };

            pub(super) fn draw(case: &str, seed: u64) -> Result<(Mdp, usize)> {
                let mut rng = Rng::new(seed);
                let mut world = Vec::new();
                match case {
                    "queue" | "narrow" => {
                        // Serve up to a jobs. Charge for staff, delayed jobs and rejected arrivals.
                        let width = if case == "queue" { 16 } else { 7 };
                        let wage = 0.6 + rng.open01();
                        let backlog = 0.3 + rng.open01();
                        let busy = 0.1 + 0.7 * rng.open01();
                        for s in 0_usize..64 {
                            let mut row = vec![];
                            for a in 0..width {
                                let rest = s.saturating_sub(a);
                                let cost = wage * a as f64 + backlog * rest as f64;
                                let law = [
                                    (1, (1. - busy) * 0.25),
                                    (3, (1. - busy) * 0.75),
                                    (9, busy * 0.5),
                                    (16, busy * 0.5),
                                ]
                                .map(|(n, p)| {
                                    let lost = (rest + n).saturating_sub(63);
                                    Branch::new(p, (rest + n).min(63), -cost - 4. * lost as f64)
                                });
                                row.push(law.to_vec());
                            }
                            world.push(row);
                        }
                    }
                    "overhaul" | "sparse" => {
                        // Reduce accumulated wear before a stochastic duty cycle.
                        let fee = 0.3 + rng.open01();
                        let breakdown = 10. + 50. * rng.open01();
                        for s in 0_usize..128 {
                            let mut row = vec![];
                            for a in 0..16 {
                                if case == "sparse" && s < 80 && a > 0 {
                                    row.push(vec![]);
                                    continue;
                                }
                                let rest = s.saturating_sub(8 * a);
                                let risk = (rest as f64 / 128.).powi(2);
                                let cost = a as f64 * fee + if a > 0 { 2. } else { 0. };
                                row.push(vec![
                                    Branch::new(risk, 0, -cost - breakdown),
                                    Branch::new((1. - risk) * 0.5, (rest + 3).min(127), -cost),
                                    Branch::new((1. - risk) * 0.5, (rest + 7).min(127), -cost),
                                ]);
                            }
                            world.push(row);
                        }
                    }
                    "fresh" | "even" | "alternating" | "descending" => {
                        for s in 0..128 {
                            let mut row = vec![];
                            for a in 0..8 {
                                let mut edge = match case {
                                    "alternating" if s < 2 => {
                                        Branch::new(1., 1 - s, if s == 0 { 1. } else { -1. })
                                    }
                                    "alternating" => {
                                        Branch::new(1., a % 2, if a == 0 { -0.25 } else { 0. })
                                    }
                                    "descending" => {
                                        Branch::new(1., s % 2 + a, -1. - a as f64 * 0.5)
                                    }
                                    _ => Branch::new(1., s, if a == 0 { 1. } else { 0. }),
                                };
                                if case == "descending" && a == 7 {
                                    edge.discount = 0.;
                                    edge.reward = -1000.;
                                }
                                row.push(vec![edge]);
                            }
                            world.push(row);
                        }
                    }
                    _ => return $common::draw(case, seed),
                }
                Ok((Mdp::new(0, world)?, 0))
            }
        }
    };
}

models!(current, old, common, base, base_envs);
models!(meter, old_count, common_count, counted, counted_envs);
models!(baseline, old_base, common_base, prior, prior_envs);

fn record(panel: &str, index: usize, seed: u64, order: usize, case: &str) -> Result<()> {
    let (a, observations) = current::draw(case, seed)?;
    let (d, previous) = baseline::draw(case, seed)?;
    assert_eq!(observations, previous);
    check_inputs!(a, d);

    let plan = Plan {
        gamma: if matches!(case, "alternating" | "descending") {
            1.
        } else {
            0.9
        },
        tolerance: match case {
            "loose" | "early" => tolerance(&a)?,
            "late" => 0.4,
            "even" => 0.19,
            _ => 1e-12,
        },
        limit: match case {
            "cycle" => 32,
            "two" => 2,
            "cutoff" => 10,
            "fresh" => 18,
            "storage" | "shuffled" | "variable" => 96,
            "alternating" | "descending" | "queue" | "overhaul" | "narrow" | "sparse" => 128,
            _ => 1024,
        },
    };
    let repeats = match case {
        "dispatch" | "thin" | "fresh" | "even" => 8,
        "loose" | "two" | "late" | "cutoff" => 16,
        _ => 1,
    };
    let Plan {
        gamma,
        tolerance,
        limit,
    } = plan;
    let dense = || a.dense_value_iteration(gamma, tolerance, limit);
    let default = || a.value_iteration(gamma, tolerance, limit);
    let screened = || a.screened_value_iteration(gamma, tolerance, limit);
    let old = || d.value_iteration(gamma, tolerance, limit);
    let reference = dense()?;
    check_outputs!(reference, default()?);
    check_outputs!(reference, screened()?);
    check_outputs!(reference, old()?);
    let layout = ORDERS[(index + usize::from(panel == "b")) % ORDERS.len()];
    let mut times = Vec::with_capacity(10);
    for arm in layout.bytes().chain(layout.bytes().rev()) {
        times.push(match arm {
            b'a' | b'e' => elapsed(repeats, dense)?,
            b'b' => elapsed(repeats, default)?,
            b'c' => elapsed(repeats, screened)?,
            b'd' => elapsed(repeats, old)?,
            _ => unreachable!(),
        });
    }
    let (m, n) = meter::draw(case, seed)?;
    assert_eq!(n, observations);
    check_inputs!(a, m);
    counted::rl::mdp::take_counts();
    check_outputs!(reference, m.value_iteration(gamma, tolerance, limit)?);
    let [scores, edges, inspect, reads] = counted::rl::mdp::take_counts();
    check_outputs!(reference, replay(&a, plan)?);
    let states = a.states();
    let mut legal = 0;
    let mut terms = 0;
    for s in 0..states {
        for &action in a.legal(s).unwrap() {
            legal += 1;
            terms += a.outcomes(s, action).unwrap().len();
        }
    }
    let values = reference
        .values
        .iter()
        .map(|x| format!("{:016x}", x.to_bits()))
        .collect::<Vec<_>>()
        .join(",");
    let actions = reference
        .actions
        .iter()
        .map(|a| a.map_or_else(|| "-".to_owned(), |x| x.to_string()))
        .collect::<Vec<_>>()
        .join(",");
    let times = times
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let sweeps = reference.sweeps;
    let residual = reference.residual.to_bits();
    println!(
        "{panel}\t{index}\t{seed}\t{order}\t{case}\t{repeats}\t{layout}\t{observations}\t{states}\t{legal}\t{terms}\t{sweeps}\t{residual:016x}\t{scores}\t{edges}\t{inspect}\t{reads}\t{values}\t{actions}\t{times}"
    );
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "panel\tindex\tseed\torder\tcase\trepeats\tlayout\tobservations\tstates\tlegal\tterms\tsweeps\tresidual\tscores\tedges\tinspect\treads\tvalues\tactions\ttimes"
    );
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let panel = fields.next().ok_or("panel")?;
        let index = fields.next().ok_or("index")?.parse()?;
        let seed = fields.next().ok_or("seed")?.parse()?;
        if !matches!(panel, "a" | "b") || fields.next().is_some() {
            return Err("bad schedule".into());
        }
        let mut cases = CASES;
        Rng::new(seed).shuffle(&mut cases);
        for (order, case) in cases.into_iter().enumerate() {
            record(panel, index, seed, order, case)?;
        }
    }
    Ok(())
}
