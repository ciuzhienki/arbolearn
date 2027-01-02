//! Paired synchronous solves including the delayed inspection, allocation and drop.

use base::{
    rl::mdp::{Mdp, Solution},
    rng::Rng,
};
use std::{hint::black_box, io::BufRead, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CASES: [&str; 16] = [
    "lake", "stock", "dispatch", "loose", "cycle", "early", "ties", "outlier", "two", "storage",
    "shuffled", "thin", "cutoff", "late", "offset", "variable",
];
const ORDERS: [&str; 5] = ["abecd", "bcade", "cdbea", "decab", "eadbc"];

#[derive(Clone, Copy)]
struct Plan {
    gamma: f64,
    tolerance: f64,
    limit: usize,
}

include!(env!("SUPPORT"));

generator!(old, base, base_envs);
generator!(old_forced, forced, forced_envs);
generator!(old_global, global, global_envs);
generator!(old_meter, counted, counted_envs);

macro_rules! extend {
    ($name:ident, $lib:ident, $previous:ident) => {
        mod $name {
            use super::{Result, $previous};
            use $lib::{
                rl::mdp::{Branch, Mdp},
                rng::Rng,
            };

            pub(super) fn draw(case: &str, seed: u64) -> Result<(Mdp, usize)> {
                let mut rng = Rng::new(seed);
                let table = match case {
                    "storage" | "shuffled" | "variable" => {
                        // Choose a target state of charge subject to a ramp limit.
                        // A random drain follows the trade. A permutation keeps the same physical problem.
                        let periods = 24;
                        let levels = 17;
                        let mut index: Vec<usize> = (0..periods * levels).collect();
                        if case == "shuffled" {
                            Rng::new(seed ^ 0x9da2).shuffle(&mut index);
                        }
                        let mut rows = vec![vec![]; index.len()];
                        for t in 0..periods {
                            let price = if (16..21).contains(&t) { 2. } else { 0.5 } + rng.open01();
                            let leak = 0.04 + 0.08 * rng.open01();
                            for charge in 0..levels {
                                let mut row = vec![vec![]; levels];
                                for (target, law) in row.iter_mut().enumerate() {
                                    if charge.abs_diff(target) > 4 {
                                        continue;
                                    }
                                    let units = charge as f64 - target as f64;
                                    let revenue =
                                        price * if units > 0. { 0.9 * units } else { units / 0.9 };
                                    let reserve = if target == 0 { 0.125 } else { 0. };
                                    for (p, level) in
                                        [(1. - leak, target), (leak, target.saturating_sub(1))]
                                    {
                                        let next = index[((t + 1) % periods) * levels + level];
                                        let mut edge = Branch::new(p, next, revenue - reserve);
                                        if case == "variable" && level == 0 {
                                            edge.discount = 0.5;
                                        }
                                        law.push(edge);
                                    }
                                }
                                rows[index[t * levels + charge]] = row;
                            }
                        }
                        return Ok((Mdp::new(index[0], rows)?, 0));
                    }
                    "thin" | "cutoff" | "late" | "offset" => (0..32)
                        .map(|s| {
                            (0..16)
                                .map(|a| {
                                    if case == "thin" && s != 0 && a > 0 {
                                        return vec![];
                                    }
                                    let mut reward = if a == 0 || case == "late" { 1. } else { 0. };
                                    if case == "offset" && s == 31 {
                                        reward += (1_u64 << 48) as f64;
                                    }
                                    vec![Branch::new(1., s, reward)]
                                })
                                .collect()
                        })
                        .collect(),
                    _ => return $previous::draw(case, seed),
                };
                Ok((Mdp::new(0, table)?, 0))
            }
        }
    };
}

extend!(common, base, old);
extend!(full, forced, old_forced);
extend!(broad, global, old_global);
extend!(meter, counted, old_meter);

fn record(panel: &str, index: usize, seed: u64, order: usize, case: &str) -> Result<()> {
    let (a, observations) = common::draw(case, seed)?;
    let (c, count) = full::draw(case, seed)?;
    let (d, generated) = broad::draw(case, seed)?;
    assert_eq!(observations, count);
    assert_eq!(observations, generated);
    check_inputs!(a, c);
    check_inputs!(a, d);

    let plan = Plan {
        gamma: 0.9,
        tolerance: match case {
            "loose" | "early" => tolerance(&a)?,
            // The first check after inspection. In exact arithmetic the residual is 0.9^9.
            "late" => 0.4,
            _ => 1e-12,
        },
        limit: match case {
            "cycle" => 32,
            "two" => 2,
            "cutoff" => 10,
            "storage" | "shuffled" | "variable" => 96,
            _ => 1024,
        },
    };
    let repeats = match case {
        "dispatch" | "thin" => 8,
        "loose" | "two" | "late" | "cutoff" => 16,
        _ => 1,
    };
    let original = || a.value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let screened = || a.screened_value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let forced = || c.screened_value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let global = || d.screened_value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let reference = original()?;
    check_outputs!(reference, screened()?);
    check_outputs!(reference, forced()?);
    check_outputs!(reference, global()?);
    match case {
        "loose" | "early" => assert_eq!(reference.sweeps, 1),
        "late" => assert_eq!(reference.sweeps, 9),
        "outlier" => {
            let (normal, _) = old::draw("regular", seed)?;
            check_outputs!(
                reference,
                normal.value_iteration(plan.gamma, plan.tolerance, plan.limit)?
            );
        }
        _ => (),
    }
    let layout = ORDERS[(index + usize::from(panel == "b")) % ORDERS.len()];
    let mut times = Vec::with_capacity(10);
    for arm in layout.bytes().chain(layout.bytes().rev()) {
        times.push(match arm {
            b'a' | b'e' => elapsed(repeats, original)?,
            b'b' => elapsed(repeats, screened)?,
            b'c' => elapsed(repeats, forced)?,
            b'd' => elapsed(repeats, global)?,
            _ => unreachable!(),
        });
    }
    let (m, n) = meter::draw(case, seed)?;
    assert_eq!(n, observations);
    check_inputs!(a, m);
    counted::rl::mdp::take_counts();
    check_outputs!(
        reference,
        m.screened_value_iteration(plan.gamma, plan.tolerance, plan.limit)?
    );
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
        .map(|a| a.map_or_else(|| "-".to_string(), |x| x.to_string()))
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
        let panel = fields.next().ok_or("missing panel")?;
        let index = fields.next().ok_or("missing index")?.parse()?;
        let seed = fields.next().ok_or("missing seed")?.parse()?;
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
