//! One timed batch per policy on the same eight independent contract menus.

#[path = "../src/tasks.rs"]
mod tasks;

use arbolearn::{
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        planning::{Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Spec},
};
use std::{
    cmp::Reverse,
    io::{self, BufRead, BufWriter, Write},
    rc::Rc,
    time::Instant,
};
use tasks::{Input, Pool};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const POOL: usize = 8;
const ORDER: [&str; 8] = [
    "floor",
    "original",
    "shift-floor",
    "shift-original",
    "anchor",
    "tuned",
    "half",
    "zero",
];
type Plan = [u8; POOL];

fn gains(input: &Input, weights: &[f64]) -> Result<[i64; 4]> {
    let mut mean = input
        .q
        .iter()
        .zip(&input.r)
        .map(|(a, b)| (a + b) / 2.)
        .collect::<Vec<_>>();
    let z = tasks::standardize(&mean);
    let mass = z.iter().map(|x| x.exp()).sum::<f64>();
    let entropy = z
        .iter()
        .map(|x| {
            let p = x.exp() / mass;
            -p * p.ln()
        })
        .sum();
    mean.sort_by(|a, b| b.total_cmp(a));
    let [best, next, ..] = mean.as_slice() else {
        return Err("no candidate".into());
    };
    let peak = |row: &[f64]| row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let x = [
        1.,
        *best,
        best - next,
        best - mean.last().ok_or("empty")?,
        entropy,
        input
            .q
            .iter()
            .zip(&input.r)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max),
        (peak(&input.q) + peak(&input.r)) / 2. - best,
    ];
    let mut result = [0; 4];
    for (score, row) in result.iter_mut().skip(1).zip(weights.as_chunks::<7>().0) {
        *score = (1e9 * row.iter().zip(x).map(|(w, v)| w * v).sum::<f64>()).round() as i64;
    }
    Ok(result)
}

// The second key prefers fewer transfers only under the floor. A tied transfer could otherwise change a decision for zero predicted gain.
fn schedule(scores: impl Iterator<Item = Result<[i64; 4]>>, floor: bool) -> Result<Plan> {
    let mut entries = [None; 17];
    entries[0] = Some((0i64, Reverse(0u8), Reverse([0; POOL])));
    for (i, row) in scores.enumerate() {
        let row = row?;
        let mut update = [None; 17];
        for (cost, cell) in entries.into_iter().enumerate() {
            let Some((base, Reverse(changes), Reverse(plan))) = cell else {
                continue;
            };
            for (level, delta) in [0u8, 1, 2, 4].into_iter().zip(row) {
                if floor && level == 0 {
                    continue;
                }
                let Some(target) = update.get_mut(cost + usize::from(level)) else {
                    continue;
                };
                let mut new = plan;
                *new.get_mut(i).ok_or("illegal root")? = level;
                let proposal = (
                    base + delta,
                    Reverse(changes + u8::from(floor && level == 4)),
                    Reverse(new),
                );
                *target = (*target).max(Some(proposal));
            }
        }
        entries = update;
    }
    let (_, _, Reverse(plan)) = entries.last().copied().flatten().ok_or("unfilled pool")?;
    Ok(plan)
}

fn assign(name: &str, inputs: &[Input], weights: &[f64]) -> Result<Plan> {
    match name {
        "zero" => Ok([0; POOL]),
        "half" => Ok([1; POOL]),
        "anchor" | "tuned" => Ok([2; POOL]),
        _ => {
            let mut plan = schedule(
                inputs.iter().map(|x| gains(x, weights)),
                name.ends_with("floor"),
            )?;
            if name.starts_with("shift-") {
                plan.rotate_left(1);
            }
            Ok(plan)
        }
    }
}

fn play(input: &Input, level: u8, width: u32) -> Result<(usize, u64, usize, usize)> {
    let mut model = Measured::new(input.blended.as_ref());
    let obs = Discrete::new(input.state, (0..input.q.len()).collect::<Vec<_>>());
    let mut roots = Vec::new();
    model.initial(&[&obs], &mut roots);
    let root = roots.pop().ok_or("missing initial prediction")?;
    let (action, visits) = if level == 0 {
        let Prediction::Decision {
            actions, priors, ..
        } = root
        else {
            return Err("invalid decision".into());
        };
        let peak = priors.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let top = actions
            .into_iter()
            .zip(priors)
            .filter_map(|(a, p)| (p == peak).then_some(a))
            .collect::<Vec<_>>();
        let i = Rng::new(input.seed).index(top.len()).ok_or("empty tie")?;
        (*top.get(i).ok_or("invalid draw")?, 0)
    } else {
        let config = Config {
            seed: input.seed,
            interior: Interior::Puct {
                c: 0.4,
                fpu: 0.2,
                loss: None,
            },
            ..Config::default()
        };
        let mut tree = ModelSearch::new(&root, config)?;
        tree.begin(Spec {
            noise: Noise::Zero,
            root: RootPolicy::Halving { candidates: width },
            ..Spec::halving(u32::from(level) * 16)
        })?;
        model::single(&mut tree, &mut model, 1, || false)?;
        let result = tree.outcome();
        (
            result.played_action().ok_or("no action")?,
            result.visits().1,
        )
    };
    let counts = model.counts();
    Ok((action, visits, counts.initial_rows, counts.recurrent_rows))
}

fn collect(
    out: &mut impl Write,
    panel: &str,
    index: usize,
    seed: u64,
    weights: &[f64],
) -> Result<()> {
    let pool = Pool::draw("contracts", seed)?;
    let mut names = ORDER;
    names.rotate_left(index % POOL);
    if (index / POOL) % 2 != 0 {
        names.get_mut(1..).ok_or("empty order")?.reverse();
    }
    let mut batches = Vec::with_capacity(POOL);
    for name in names {
        let start = Instant::now();
        let plan = assign(name, &pool.inputs, weights)?;
        let width = if name == "tuned" { 8 } else { 2 };
        let rows = pool
            .inputs
            .iter()
            .zip(plan)
            .map(|(input, level)| play(input, level, width))
            .collect::<Result<Vec<_>>>()?;
        let ns = start.elapsed().as_nanos();
        batches.push((name, ns, rows));
    }
    writeln!(
        out,
        "P\t{panel}\t{index}\t{seed}\t{}\t{}",
        pool.fit_ns, pool.observations
    )?;
    for input in &pool.inputs {
        if Rc::ptr_eq(&input.model, &input.blended) {
            return Err("missing mean prior".into());
        }
        write!(out, "R\t{}", input.seed)?;
        for row in [&input.q, &input.r] {
            for (i, score) in row.iter().enumerate() {
                write!(out, "{}{score}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        let [_, half, full, double] = gains(input, weights)?;
        writeln!(out, "\t{half},{full},{double}")?;
    }
    for (name, ns, rows) in batches {
        write!(out, "D\t{name}\t{ns}")?;
        for (action, n, initial, recurrent) in rows {
            write!(out, "\t{action},{n},{initial},{recurrent}")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let coefficients = include_str!("../benefit/coefficients.tsv")
        .lines()
        .find_map(|line| line.strip_prefix("contracts\t32\t"))
        .ok_or("missing weights")?;
    let weights = coefficients
        .split('\t')
        .map(str::parse)
        .collect::<std::result::Result<Vec<f64>, _>>()?;
    if weights.len() != 21 {
        return Err("invalid weights".into());
    }
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields = line.split('\t').collect::<Vec<_>>();
        let &[panel, i, seed] = fields.as_slice() else {
            return Err("invalid job".into());
        };
        collect(&mut out, panel, i.parse()?, seed.parse()?, &weights)?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn equal_gain_keeps_the_anchor_and_strict_gain_can_move_two_donations() -> Result<()> {
    let tied = [[0; 4]; POOL];
    assert_eq!(schedule(tied.into_iter().map(Ok), true)?, [2; POOL]);
    assert_eq!(
        schedule(tied.into_iter().map(Ok), false)?,
        [0, 0, 0, 0, 4, 4, 4, 4]
    );
    let mut helpful = tied;
    helpful[0] = [0, 0, 0, 1];
    assert_eq!(
        schedule(helpful.into_iter().map(Ok), true)?,
        [4, 1, 1, 2, 2, 2, 2, 2]
    );
    Ok(())
}
