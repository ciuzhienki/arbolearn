//! Record complete fixed-width searches on common roots for a paired comparison.

#[allow(
    dead_code,
    reason = "Only the fixed arm of the original grid runs here."
)]
#[path = "../src/policy.rs"]
mod policy;
#[path = "../src/search.rs"]
mod search;
#[path = "../src/tasks.rs"]
mod tasks;

use arbolearn::rng::Rng;
use policy::{Method, Rule};
use std::io::{self, BufRead, BufWriter, Write};

const POOL: usize = 8;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn signals(q: &[f64], r: &[f64]) -> (usize, u64) {
    let lower = q
        .iter()
        .zip(r)
        .map(|(x, y)| x.min(*y))
        .fold(f64::NEG_INFINITY, f64::max);
    let low = q.iter().chain(r).copied().fold(f64::INFINITY, f64::min);
    let high = q.iter().chain(r).copied().fold(f64::NEG_INFINITY, f64::max);
    let cutoff = lower - ((high - low) / 4.).max(1e-9);
    let overlap = q
        .iter()
        .zip(r)
        .filter(|(x, y)| x.max(**y) >= cutoff)
        .count();
    let mean = q
        .iter()
        .zip(r)
        .map(|(x, y)| (x + y) / 2.)
        .collect::<Vec<_>>();
    let weights = tasks::standardize(&mean)
        .into_iter()
        .map(f64::exp)
        .collect::<Vec<_>>();
    let mass = weights.iter().sum::<f64>();
    let entropy = weights
        .iter()
        .map(|x| {
            let p = x / mass;
            -p * p.ln()
        })
        .sum::<f64>();
    (overlap, (entropy * 1e6).round() as u64)
}

fn methods(task: &str, budget: u32) -> Vec<Method> {
    let mut methods = Vec::new();
    let full = if task == "stock" { 24 } else { 32 };
    for k in [2, 3, 4, 6, 8, 16, full] {
        if task == "stock" && budget == 32 {
            methods.push(Method::Fixed(Rule::Puct125, k, 4, true));
            methods.push(Method::Fixed(Rule::Puct125, k, 0, true));
        } else {
            methods.push(Method::Fixed(Rule::Puct04, k, 0, true));
        }
    }
    methods
}

fn collect(out: &mut impl Write, task: &str, index: usize, seed: u64) -> Result<()> {
    if !matches!(task, "contracts" | "stock") {
        return Err("unexpected task".into());
    }
    let pool = tasks::Pool::draw(task, seed)?;
    writeln!(
        out,
        "P\t{task}\t{index}\t{seed}\t{}\t{}",
        pool.fit_ns, pool.observations
    )?;
    for (input, truth) in pool.inputs.iter().zip(&pool.labels) {
        write!(out, "R\t{}\t{}", input.state, input.seed)?;
        for row in [&input.q, &input.r, truth] {
            for (i, x) in row.iter().enumerate() {
                write!(out, "{}{x}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        let (overlap, entropy) = signals(&input.q, &input.r);
        writeln!(out, "\t{overlap}\t{entropy}")?;
    }
    let mut order = Rng::new(!seed);
    for budget in [32, 128] {
        let mut grid = methods(task, budget);
        order.shuffle(&mut grid);
        for method in grid {
            search::measure(out, &pool.inputs, method, budget)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        let &[task, index, seed] = fields.as_slice() else {
            return Err("expected task, index, and seed".into());
        };
        collect(&mut out, task, index.parse()?, seed.parse()?)?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_and_entropy_follow_both_heads() {
        let flat = [0.; 4];
        let q = [1., 0., 0., 0.];
        let r = [0., 1., 0., 0.];
        assert_eq!(signals(&flat, &flat), (4, 1_386_294));
        assert_eq!(signals(&q, &q).0, 1);
        assert_eq!(signals(&q, &r), signals(&r, &q));
        assert_eq!(signals(&q, &r).0, 4);
    }

    #[test]
    fn complete_grids_use_the_original_search() -> Result<()> {
        for (task, n) in [("stock", 21), ("contracts", 14)] {
            let mut out = Vec::new();
            collect(&mut out, task, 0, 17)?;
            let text = String::from_utf8(out)?;
            assert_eq!(text.lines().count(), 1 + POOL + n);
            assert_eq!(
                text.lines()
                    .filter(|s| s.starts_with("D\t") && s.contains("mean-puct"))
                    .count(),
                n
            );
        }
        Ok(())
    }
}
