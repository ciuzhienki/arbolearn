//! Measure four complete policies in balanced order, without online timing feedback.

#[path = "../src/tasks.rs"]
mod tasks;

use arbolearn::{
    model::{self, ModelSearch},
    rl::{
        Discrete,
        planning::{Measured, Model},
    },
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
type Plan = [u8; POOL];

// Reuse the registered regressions and exact scheduler without altering the original source.
include!(env!("CLOCK_SCHEDULER"));

fn order(index: usize) -> [u8; 4] {
    [0, 1, 3, 2].map(|slot| match (slot + index % 4) % 4 {
        0 => 0,
        1 => 32,
        2 => 36,
        _ => 38,
    })
}

fn play(input: &Input, budget: u8) -> Result<(usize, u64, usize, usize)> {
    let mut model = Measured::new(input.blended.as_ref());
    let obs = Discrete::new(input.state, (0..input.q.len()).collect::<Vec<_>>());
    let mut roots = Vec::new();
    model.initial(&[&obs], &mut roots);
    let root = roots.pop().ok_or("missing initial prediction")?;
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
        root: RootPolicy::Halving { candidates: 2 },
        ..Spec::halving(u32::from(budget))
    })?;
    model::single(&mut tree, &mut model, 1, || false)?;
    let result = tree.outcome();
    let counts = model.counts();
    Ok((
        result.played_action().ok_or("no action")?,
        result.visits().1,
        counts.initial_rows,
        counts.recurrent_rows,
    ))
}

fn collect(
    out: &mut impl Write,
    panel: &str,
    index: usize,
    seed: u64,
    weights: &[f64],
) -> Result<()> {
    let pool = Pool::draw("contracts", seed)?;
    let mut batches = Vec::with_capacity(4);
    for fixed in order(index) {
        let start = Instant::now();
        let visits = if fixed == 0 {
            schedule(pool.inputs.iter().map(|input| gains(input, weights)), true)?
                .map(|level| level * 16)
        } else {
            [fixed; POOL]
        };
        let choices = pool
            .inputs
            .iter()
            .zip(visits)
            .map(|(x, n)| play(x, n))
            .collect::<Result<Vec<_>>>()?;
        let ns = start.elapsed().as_nanos();
        batches.push((fixed, ns, choices));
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
            for (i, x) in row.iter().enumerate() {
                write!(out, "{}{x}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        let [_, a, b, c] = gains(input, weights)?;
        let (root, offers) = input.blended.nodes().split_first().ok_or("missing root")?;
        write!(out, "\t{a},{b},{c}\t{}\t", root.value)?;
        for (i, offer) in offers.iter().enumerate() {
            let hits = offer.edges.first().ok_or("missing payment")?.reward * 16.;
            write!(out, "{}{hits}", if i == 0 { "" } else { "," })?;
        }
        writeln!(out)?;
    }
    for (fixed, ns, choices) in batches {
        write!(out, "D\t{fixed}\t{ns}")?;
        for (action, n, initial, recurrent) in choices {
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
        return Err("invalid feature count".into());
    }
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields = line.split('\t').collect::<Vec<_>>();
        let &[panel, index, seed] = fields.as_slice() else {
            return Err("invalid job".into());
        };
        collect(&mut out, panel, index.parse()?, seed.parse()?, &weights)?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn positions_and_predecessors_balance() {
    use std::collections::BTreeSet;
    let rows = (0..4).map(order).collect::<Vec<_>>();
    let pairs = rows
        .iter()
        .flat_map(|row| row.windows(2))
        .collect::<BTreeSet<_>>();
    assert_eq!(pairs.len(), 12);
    for i in 0..4 {
        assert_eq!(
            rows.iter()
                .filter_map(|row| row.get(i))
                .collect::<BTreeSet<_>>()
                .len(),
            4
        );
    }
    assert_eq!(
        schedule([[0; 4]; POOL].into_iter().map(Ok), true).unwrap(),
        [2; POOL]
    );
}
