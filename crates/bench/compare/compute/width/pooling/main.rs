//! Use exactly the same observations for every model split and search budget.
#[path = "../defaults/method.rs"]
mod method;
#[allow(dead_code)]
mod tasks {
    include!(env!("TASKS"));
    include!("../controls/dispatch.rs");
    include!("tables.rs");
}
mod linear;

use arbolearn::{
    model::{self, Evaluator, ModelSearch, Prediction},
    rl::planning::Measured,
    rng::Rng,
};
use std::{
    fmt::Write as _,
    hint::black_box,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};
const POOL: usize = 8;
const GAMMA: f64 = 0.9;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const BLOCKS: [(usize, usize); 6] = [(0, 16), (16, 32), (32, 48), (0, 24), (24, 48), (0, 48)];
const METHODS: [&str; 8] = [
    "Pool", "Short", "Mean", "q", "r", "Pair", "Triple", "Repeat",
];
const P: usize = 5;
const SHORT: usize = 6;

fn parts(name: &str) -> &'static [(usize, usize)] {
    match name {
        "Pool" => &[(P, P)],
        "Short" => &[(P, SHORT)],
        "Mean" => &[(0, 1), (2, 2)],
        "q" => &[(0, 1)],
        "r" => &[(2, 2)],
        "Pair" => &[(3, 3), (4, 4)],
        "Triple" => &[(0, 0), (1, 1), (2, 2)],
        "Repeat" => &[(3, 3)],
        _ => panic!("unknown forecast"),
    }
}

fn top(row: &[f64]) -> usize {
    (1..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

fn average(
    name: &str,
    mut score: impl FnMut(usize, usize) -> Result<Vec<f64>>,
) -> Result<Vec<f64>> {
    let links = parts(name);
    let mut row = score(links[0].0, links[0].1)?;
    if links.len() > 1 {
        for &(i, j) in &links[1..] {
            for (a, b) in row.iter_mut().zip(score(i, j)?) {
                *a += b;
            }
        }
        for a in &mut row {
            *a /= links.len() as f64;
        }
    }
    Ok(row)
}

fn values(out: &mut impl Write, row: &[f64]) -> Result<()> {
    for (i, q) in row.iter().enumerate() {
        write!(out, "{}{q}", if i == 0 { '\t' } else { ',' })?;
    }
    Ok(())
}

fn direct(
    out: &mut impl Write,
    name: &str,
    cache_ns: u128,
    cache: Option<&[Option<usize>]>,
    states: &[usize],
    mut forecast: impl FnMut(usize) -> Result<Vec<f64>>,
) -> Result<()> {
    let mut read_ns = 0;
    let mut scan_ns = 0;
    let mut rows = Vec::new();
    for &s in states {
        let start = Instant::now();
        let row = forecast(s)?;
        let action = black_box(top(&row));
        scan_ns += start.elapsed().as_nanos();
        if let Some(a) = cache {
            let start = Instant::now();
            let cached = black_box(a[black_box(s)]).ok_or("missing cached action")?;
            read_ns += start.elapsed().as_nanos();
            if cached != action {
                return Err("cached action disagrees".into());
            }
        }
        rows.push(row);
    }
    write!(out, "D\t{name}\t{cache_ns}\t{read_ns}\t{scan_ns}")?;
    for row in rows {
        values(out, &row)?;
    }
    writeln!(out)?;
    Ok(())
}

fn depth(node: arbolearn::search::NodeView<'_, usize, f64>) -> usize {
    node.touched_edges()
        .filter_map(|e| e.child)
        .map(|c| 1 + depth(c))
        .max()
        .unwrap_or(0)
}

fn search<H: Clone, M: Evaluator<H, usize, f64>>(
    evaluator: M,
    mut root: Prediction<H, usize, f64>,
    b: u32,
    seed: u64,
    start: Instant,
) -> Result<(u128, String)> {
    let (config, spec) = method::plan("Q32", b, seed);
    let Prediction::Decision {
        actions, priors, ..
    } = &mut root
    else {
        return Err("missing decision".into());
    };
    let mut pairs: Vec<_> = actions
        .iter()
        .copied()
        .zip(priors.iter().copied())
        .collect();
    Rng::new(!seed).shuffle(&mut pairs);
    for (k, (a, p)) in pairs.into_iter().enumerate() {
        actions[k] = a;
        priors[k] = p;
    }
    let n = actions.len();
    let mut tree = ModelSearch::new(&root, config)?;
    let mut m = Measured::new(evaluator);
    tree.begin(spec)?;
    model::single_until(&mut tree, &mut m, 1, |s| s.visits().1 >= u64::from(b))?;
    let out = tree.outcome();
    let action = out.played_action().ok_or("missing recommendation")?;
    let ns = start.elapsed().as_nanos();
    let c = m.counts();
    if c.recurrent_batches != c.recurrent_rows
        || out.visits().1 != u64::from(b)
        || tree.in_flight() != 0
    {
        return Err("work mismatch".into());
    }
    let mask = out
        .halving()
        .ok_or("missing shortlist")?
        .candidates()
        .fold(0u64, |v, i| v | (1 << i));
    let mut visits = vec![0; n];
    for (a, n, _) in out.visit_counts() {
        visits[a] = n;
    }
    let Prediction::Decision {
        actions, priors, ..
    } = root
    else {
        unreachable!()
    };
    let first = actions[top(&priors.into_iter().map(f64::from).collect::<Vec<_>>())];
    let mut result = format!(
        "{action},1,{},{mask},{first},{}",
        c.recurrent_rows,
        depth(out.root_node())
    );
    for k in visits {
        write!(result, ",{k}")?;
    }
    Ok((ns, result))
}

fn searches(
    out: &mut impl Write,
    seed: u64,
    name: &str,
    mut run: impl FnMut(usize, u32) -> Result<(u128, String)>,
) -> Result<()> {
    let mut budgets = [32, 128];
    Rng::new(seed).shuffle(&mut budgets);
    for b in budgets {
        let mut ns = 0;
        let mut decisions = vec![];
        for root in 0..POOL {
            let (time, d) = run(root, b)?;
            ns += time;
            decisions.push(d);
        }
        writeln!(out, "S\t{name}{b}\t{ns}\t{}", decisions.join("\t"))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let values: Vec<_> = line.split_whitespace().collect();
        let [task, i, key] = values.as_slice() else {
            return Err("need a task, index, and seed".into());
        };
        let seed = key.parse()?;
        write!(out, "P\t{task}\t{i}\t{seed}")?;
        if *task == "linear" {
            linear::run(&mut out, seed)?;
        } else {
            tasks::run(&mut out, task, seed)?;
        }
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blocks() {
        for group in [&BLOCKS[..3], &BLOCKS[3..5], &BLOCKS[5..]] {
            assert_eq!(
                group.iter().flat_map(|&(i, j)| i..j).collect::<Vec<_>>(),
                (0..48).collect::<Vec<_>>()
            );
        }
        let xs = [0.3, 0., 0.1, 0.7];
        for x in xs {
            assert_eq!(x, (x + x) * 0.5);
        }
    }
    #[test]
    fn paths() -> Result<()> {
        let mut out = vec![];
        for t in ["lake8", "stock", "dispatch"] {
            tasks::run(&mut out, t, 23)?;
        }
        linear::run(&mut out, 31)?;
        assert_eq!(
            String::from_utf8(out)?
                .lines()
                .filter(|s| s.starts_with("S\t"))
                .count(),
            24
        );
        Ok(())
    }
}
