//! Measure paired decisions using the native planning and model search interfaces.
#[path = "../defaults/method.rs"]
mod method;
mod tasks {
    include!(env!("TASKS"));
    include!("dispatch.rs");
}

use arbolearn::{
    model::{self, Evaluator, ModelSearch, Prediction},
    rl::{
        Discrete,
        planning::{FiniteModel, Measured, Model},
    },
    rng::Rng,
    search::NodeView,
};
use std::{
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};
use tasks::Input;

const POOL: usize = 8;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn top(row: &[f64]) -> usize {
    (1..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

fn initial(x: &Input, model: &mut Measured<&FiniteModel>) -> Result<Prediction<usize, usize, f64>> {
    let obs = Discrete::new(x.state, (0..x.q.len()).collect::<Vec<_>>());
    let mut out = vec![];
    model.initial(&[&obs], &mut out);
    out.pop().ok_or_else(|| "missing root".into())
}

fn sweep(x: &Input) -> Result<(usize, usize, usize)> {
    let mut m = Measured::new(x.model.as_ref());
    let root = initial(x, &mut m)?;
    let parent = *root.handle().ok_or("no root handle")?;
    let batch: Vec<_> = (0..x.q.len())
        .map(|action| model::Input {
            parent: &parent,
            action,
        })
        .collect();
    let mut outputs = vec![];
    m.evaluate_borrowed(&batch, &mut outputs);
    if outputs.len() != batch.len() {
        return Err("short sweep".into());
    }
    let values: Vec<_> = outputs.iter().map(|t| t.action_value()).collect();
    let c = m.counts();
    Ok((top(&values), c.initial_rows, c.recurrent_rows))
}

fn depth(node: NodeView<'_, usize, f64>) -> usize {
    node.touched_edges()
        .filter_map(|e| e.child)
        .map(|c| 1 + depth(c))
        .max()
        .unwrap_or(0)
}

fn grid(width: usize, b: u32) -> Vec<String> {
    let mut labels = vec![];
    let mut caps = vec![];
    for suffix in ["16", "0", "2", "4", "8", "32", "a"] {
        let k = if suffix == "a" {
            if b == 32 { 8 } else { 25 }
        } else {
            suffix.parse().unwrap()
        };
        let effective = width.min(k);
        if !caps.contains(&effective) {
            caps.push(effective);
            for prefix in "TRUVPQG".chars() {
                labels.push(format!("{prefix}{suffix}"));
            }
        }
    }
    labels
}

fn run(x: &Input, b: u32, prior: u8, name: &str) -> Result<(u128, String)> {
    let start = Instant::now();
    let (config, spec) = method::plan(name, b, x.seed);
    let model = if prior == 0 { &x.model } else { &x.blended };
    let mut m = Measured::new(model.as_ref());
    let mut root = initial(x, &mut m)?;
    if let Prediction::Decision {
        actions, priors, ..
    } = &mut root
    {
        let mut pairs: Vec<_> = actions
            .iter()
            .copied()
            .zip(priors.iter().copied())
            .collect();
        Rng::new(!x.seed).shuffle(&mut pairs);
        for (k, (a, p)) in pairs.into_iter().enumerate() {
            actions[k] = a;
            priors[k] = p;
        }
    }
    let mut tree = ModelSearch::new(&root, config)?;
    tree.begin(spec)?;
    model::single_until(&mut tree, &mut m, 1, |s| s.visits().1 >= u64::from(b))?;
    let out = tree.outcome();
    let action = out.played_action().ok_or("no recommendation")?;
    let ns = start.elapsed().as_nanos();
    let c = m.counts();
    if c.initial_batches != c.initial_rows
        || c.recurrent_batches != c.recurrent_rows
        || out.visits().1 != u64::from(b)
        || tree.in_flight() != 0
    {
        return Err("work mismatch".into());
    }
    let mask = out.halving().map_or((1u64 << x.q.len()) - 1, |view| {
        view.candidates().fold(0u64, |v, i| v | (1 << i))
    });
    let mut visits = vec![0; x.q.len()];
    for (a, n, _) in out.visit_counts() {
        visits[a] = n;
    }
    let mut cell = format!(
        "{action},{},{},{},{mask}",
        c.initial_rows,
        c.recurrent_rows,
        depth(out.root_node())
    );
    for n in visits {
        use std::fmt::Write;
        write!(cell, ",{n}")?;
    }
    Ok((ns, cell))
}

fn collect(out: &mut impl Write, task: &str, index: usize, seed: u64) -> Result<()> {
    let pool = tasks::draw(task, seed)?;
    let width = pool.inputs[0].q.len();
    writeln!(
        out,
        "P\t{task}\t{index}\t{seed}\t{}\t{}",
        pool.observations, pool.fit_ns
    )?;
    for (x, truth) in pool.inputs.iter().zip(&pool.labels) {
        let start = Instant::now();
        let mean: Vec<_> = x.q.iter().zip(&x.r).map(|(a, b)| (a + b) * 0.5).collect();
        let prior = top(&mean);
        let read_ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let (single, i, r) = sweep(x)?;
        let sweep_ns = start.elapsed().as_nanos();
        write!(
            out,
            "R\t{}\t{}\t{prior}\t{single}\t{i}\t{r}\t{read_ns}\t{sweep_ns}",
            x.state, x.seed
        )?;
        for row in [&x.q, &x.r, truth] {
            for (i, q) in row.iter().enumerate() {
                write!(out, "{}{q}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        writeln!(out)?;
    }
    let mut order = Rng::new(!seed);
    for b in [32, 128] {
        let mut rules = vec![];
        for name in grid(width, b) {
            for prior in 0..=1 {
                rules.push((prior, name.clone()));
            }
        }
        order.shuffle(&mut rules);
        for (prior, name) in rules {
            let mut decisions = Vec::with_capacity(POOL);
            let mut total = 0;
            for x in &pool.inputs {
                let (ns, row) = run(x, b, prior, &name)?;
                total += ns;
                decisions.push(row);
            }
            writeln!(
                out,
                "D\t{b}\t{prior}\t{name}\t{total}\t{}",
                decisions.join("\t")
            )?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        let [task, i, key] = fields.as_slice() else {
            return Err("need a task, index, and seed".into());
        };
        collect(&mut out, task, i.parse()?, key.parse()?)?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn effective_caps() {
        for (w, b, n) in [
            (4, 32, 3),
            (24, 128, 6),
            (24, 32, 6),
            (48, 32, 6),
            (48, 128, 7),
        ] {
            let g = grid(w, b);
            assert_eq!(g.len(), 7 * n);
            assert!(g.contains(&"T16".to_string()));
        }
    }
    #[test]
    fn paths() -> Result<()> {
        for task in ["lake8", "stock", "dispatch"] {
            let p = tasks::draw(task, 41)?;
            assert_eq!(p.inputs.len(), POOL);
            for x in &p.inputs {
                let (single, i, n) = sweep(x)?;
                assert_eq!((i, n), (1, x.q.len()));
                assert!((x.q[single] - x.q[top(&x.q)]).abs() < 1e-10);
                let uniform = x.model.nodes();
                let informed = x.blended.nodes();
                for (a, b) in uniform.iter().zip(informed) {
                    assert_eq!(a.value, b.value);
                    if a.chance {
                        assert_eq!(a, b);
                    } else {
                        assert!(a.edges.iter().all(|e| e.prior == a.edges[0].prior));
                    }
                }
            }
            for name in grid(p.inputs[0].q.len(), 32) {
                run(&p.inputs[0], 32, 0, &name)?;
            }
        }
        Ok(())
    }
}
