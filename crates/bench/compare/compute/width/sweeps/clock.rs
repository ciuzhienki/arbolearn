//! Paired complete synchronous solves and a separate comparison on acyclic dispatch.

use base::{
    rl::mdp::{Mdp, Solution},
    rng::Rng,
    root::Rule,
};
use std::{hint::black_box, io::BufRead, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const CASES: [&str; 18] = [
    "lake",
    "lake16",
    "stock",
    "stock16",
    "dispatch",
    "dispatch16",
    "one",
    "two",
    "three",
    "zero",
    "unit",
    "variable",
    "all2",
    "all32",
    "pair",
    "split",
    "offset",
    "aa",
];

#[derive(Clone, Copy)]
struct Plan {
    case: &'static str,
    gamma: f64,
    tolerance: f64,
    limit: usize,
    repeats: usize,
}

impl Plan {
    fn new(case: &'static str) -> Self {
        Self {
            case,
            gamma: match case {
                "unit" => 1.,
                "zero" => 0.,
                _ => 0.9,
            },
            tolerance: if case == "unit" { 0. } else { 1e-12 },
            limit: match case {
                "one" => 1,
                "two" => 2,
                "three" => 3,
                "unit" => 32,
                _ => 1024,
            },
            repeats: match case {
                "lake" | "lake16" | "variable" => 2,
                "unit" | "all2" => 4,
                "one" | "two" | "three" | "zero" => 16,
                "dispatch" | "dispatch16" => 8,
                _ => 1,
            },
        }
    }
}

macro_rules! generator {
    ($module:ident, $lib:ident, $env:ident) => {
        mod $module {
            use super::{Plan, Result};
            use $env::{CliffWalking, FrozenLake};
            use $lib::{
                rl::mdp::{Branch, Mdp},
                rng::Rng,
            };
            const POOL: usize = 8;
            include!(env!("TASKS"));

            fn ring(case: &str) -> Result<Mdp> {
                let width = if case == "all2" { 2 } else { 32 };
                let rows = (0..32)
                    .map(|s| {
                        (0..width)
                            .map(|a| {
                                let bonus = match case {
                                    "all2" | "all32" => true,
                                    "pair" => a < 2,
                                    "split" => a == 0 || a == width - 1,
                                    "offset" => a == 0,
                                    _ => unreachable!(),
                                };
                                let offset = if case == "offset" {
                                    (1_u64 << 48) as f64
                                } else {
                                    0.
                                };
                                vec![Branch::new(
                                    1.,
                                    (s + 1) % 32,
                                    offset + u8::from(bonus) as f64,
                                )]
                            })
                            .collect()
                    })
                    .collect();
                Ok(Mdp::new(0, rows)?)
            }

            pub(super) fn draw(plan: Plan, seed: u64) -> Result<(Mdp, usize)> {
                let case = plan.case;
                let (family, salt) = match case {
                    "lake" | "lake16" => ("lake8", 0x18ac),
                    "dispatch" | "dispatch16" => ("dispatch", 0x4d8a),
                    "all2" | "all32" | "pair" | "split" | "offset" => return Ok((ring(case)?, 0)),
                    _ => ("stock", 0x70c5),
                };
                let mut rng = Rng::new(seed ^ salt);
                let world = if family == "dispatch" {
                    World {
                        mdp: dispatch(&mut rng)?,
                        rates: Vec::new(),
                    }
                } else {
                    World::new(family, &mut rng)?
                };
                if case == "variable" {
                    let model = &world.mdp;
                    let rows = (0..model.states())
                        .map(|s| {
                            (0..model.actions())
                                .map(|a| {
                                    model
                                        .outcomes(s, a)
                                        .unwrap()
                                        .iter()
                                        .map(|&edge| Branch {
                                            discount: [0., 0.5, 1.][(s + a) % 3],
                                            ..edge
                                        })
                                        .collect()
                                })
                                .collect()
                        })
                        .collect();
                    return Ok((Mdp::new(0, rows)?, 0));
                }
                if matches!(case, "lake" | "stock" | "dispatch") {
                    return Ok((world.mdp, 0));
                }
                let mut observations = 0;
                let fitted = world.sample(&mut rng, &mut observations)?;
                Ok((fitted, observations))
            }
        }
    };
}

generator!(original, base, base_envs);
generator!(candidate, trial, trial_envs);
generator!(meter, counted, counted_envs);

macro_rules! check_inputs {
    ($a:expr,$b:expr) => {{
        assert_eq!($a.start(), $b.start());
        assert_eq!($a.states(), $b.states());
        assert_eq!($a.actions(), $b.actions());
        for s in 0..$a.states() {
            assert_eq!($a.legal(s), $b.legal(s));
            for &a in $a.legal(s).unwrap() {
                let x = $a.outcomes(s, a).unwrap();
                let y = $b.outcomes(s, a).unwrap();
                assert_eq!(x.len(), y.len());
                for (x, y) in x.iter().zip(y) {
                    assert_eq!(x.next, y.next);
                    assert_eq!(x.reward.to_bits(), y.reward.to_bits());
                    assert_eq!(x.discount.to_bits(), y.discount.to_bits());
                    assert_eq!(x.probability.to_bits(), y.probability.to_bits());
                }
            }
        }
    }};
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

macro_rules! check_outputs {
    ($reference:expr,$candidate:expr) => {{
        let observed = $candidate;
        assert_eq!(bits(&$reference.values), bits(&observed.values));
        assert_eq!($reference.actions, observed.actions);
        assert_eq!($reference.sweeps, observed.sweeps);
        assert_eq!($reference.residual.to_bits(), observed.residual.to_bits());
    }};
}

fn replay(model: &Mdp, plan: Plan) -> Result<Solution> {
    let mut v = vec![0.; model.states()];
    let mut w = v.clone();
    let mut actions = vec![None; model.states()];
    for sweeps in 0..=plan.limit {
        for (s, dest) in w.iter_mut().enumerate() {
            let mut best = f64::NEG_INFINITY;
            for &a in model.legal(s).unwrap() {
                let q = model.action_value(s, a, plan.gamma, &v)?;
                if q > best {
                    actions[s] = Some(a);
                    best = q;
                }
            }
            *dest = if actions[s].is_none() { 0. } else { best };
        }
        let residual = v
            .iter()
            .zip(&w)
            .map(|(x, y)| (y - x).abs())
            .fold(0_f64, f64::max);
        if residual <= plan.tolerance || sweeps == plan.limit {
            return Ok(Solution {
                values: v,
                actions,
                sweeps,
                residual,
            });
        }
        std::mem::swap(&mut v, &mut w);
    }
    unreachable!()
}

fn topological(model: &Mdp, plan: Plan) -> Result<(Vec<f64>, Vec<Option<usize>>)> {
    let result =
        model.topological_iteration(plan.gamma, plan.tolerance, plan.limit, Rule::Argmax, None)?;
    let source = &result.policy.source;
    let mut actions = vec![None; model.states()];
    for (s, choice) in actions.iter_mut().enumerate() {
        if model.legal(s).unwrap().is_empty() {
            continue;
        }
        let mut best = f64::NEG_INFINITY;
        for (a, q) in source.at(s)?.values {
            if q > best {
                *choice = Some(a);
                best = q;
            }
        }
    }
    Ok((source.continuation().to_vec(), actions))
}

fn elapsed<T, E>(
    n: usize,
    mut solve: impl FnMut() -> std::result::Result<T, E>,
) -> std::result::Result<u128, E> {
    let start = Instant::now();
    for _ in 0..n {
        drop(black_box(solve()?));
    }
    Ok(start.elapsed().as_nanos())
}

fn record(panel: &str, index: usize, seed: u64, order: usize, plan: Plan) -> Result<()> {
    let (a, observations) = original::draw(plan, seed)?;
    let (b, fit) = candidate::draw(plan, seed)?;
    assert_eq!(fit, observations);
    check_inputs!(a, b);
    let baseline = || a.value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let test = || b.value_iteration(plan.gamma, plan.tolerance, plan.limit);
    let reverse = (index % 2 == 1) ^ (panel == "b");
    let reference = baseline()?;
    check_outputs!(reference, test()?);
    let mut times = [0_u128; 4];
    for (i, t) in times.iter_mut().enumerate() {
        let run_trial = matches!(i, 1 | 2) ^ reverse;
        *t = if run_trial && plan.case != "aa" {
            elapsed(plan.repeats, test)?
        } else {
            elapsed(plan.repeats, baseline)?
        };
    }
    let dag = if plan.case.starts_with("dispatch") {
        let run = || topological(&a, plan);
        let (values, actions) = run()?;
        assert_eq!(bits(&reference.values), bits(&values));
        assert_eq!(reference.actions, actions);
        elapsed(2 * plan.repeats, run)?
    } else {
        0
    };

    let (c, fit) = meter::draw(plan, seed)?;
    assert_eq!(fit, observations);
    check_inputs!(a, c);
    counted::rl::mdp::take_counts();
    check_outputs!(
        reference,
        c.value_iteration(plan.gamma, plan.tolerance, plan.limit)?
    );
    let [q, edges, inspect, reads] = counted::rl::mdp::take_counts();
    check_outputs!(reference, replay(&a, plan)?);
    let mut live = 0;
    let mut legal = 0;
    let mut terms = 0;
    for s in 0..a.states() {
        let row = a.legal(s).unwrap();
        live += usize::from(!row.is_empty());
        legal += row.len();
        for &action in row {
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
        .map(|x| x.map_or_else(|| "-".to_string(), |a| a.to_string()))
        .collect::<Vec<_>>()
        .join(",");
    let case = plan.case;
    let repeats = plan.repeats;
    let layout = if reverse { "baab" } else { "abba" };
    let sweeps = reference.sweeps;
    let residual = reference.residual.to_bits();
    let states = a.states();
    let [n0, n1, n2, n3] = times;
    println!(
        "{panel}\t{index}\t{seed}\t{order}\t{case}\t{repeats}\t{layout}\t{observations}\t{states}\t{live}\t{legal}\t{terms}\t{sweeps}\t{residual:016x}\t{q}\t{edges}\t{inspect}\t{reads}\t{values}\t{actions}\t{n0}\t{n1}\t{n2}\t{n3}\t{dag}"
    );
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "panel\tindex\tseed\torder\tcase\trepeats\tlayout\tobservations\tstates\tlive\tlegal\tterms\tsweeps\tresidual\tq\tedges\tinspect\treads\tvalues\tactions\tt0_ns\tt1_ns\tt2_ns\tt3_ns\tdag_ns"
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
            record(panel, index, seed, i, Plan::new(case))?;
        }
    }
    Ok(())
}
