//! Read one task, pool number, and seed per line. Emit the fitted forecasts, reference values, and paired decisions.

mod policy;
mod search;
mod tasks;

use arbolearn::rng::Rng;
use policy::Method;
use std::io::{self, BufRead, BufWriter, Write};

const POOL: usize = 8;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn vector(out: &mut impl Write, values: &[f64]) -> Result<()> {
    for (i, q) in values.iter().enumerate() {
        write!(out, "{}{q}", if i == 0 { '\t' } else { ',' })?;
    }
    Ok(())
}

fn collect(out: &mut impl Write, task: &str, index: usize, seed: u64) -> Result<()> {
    let pool = tasks::Pool::draw(task, seed)?;
    writeln!(
        out,
        "P\t{task}\t{index}\t{seed}\t{}\t{}",
        pool.fit_ns, pool.observations
    )?;
    for (input, truth) in pool.inputs.iter().zip(&pool.labels) {
        write!(out, "R\t{}\t{}", input.state, input.seed)?;
        for row in [&input.q, &input.r, truth] {
            vector(out, row)?;
        }
        writeln!(out)?;
    }
    let mut order = Rng::new(!seed);
    for budget in [32, 128] {
        let mut methods = Method::grid(pool.inputs.first().ok_or("empty pool")?.q.len());
        order.shuffle(&mut methods);
        for method in methods {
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
            return Err("expected a task, pool number, and seed".into());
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
    fn full_grid_reaches_all_boundaries_on_both_kinds_of_task() -> Result<()> {
        for task in ["lake", "contracts"] {
            let mut bytes = Vec::new();
            collect(&mut bytes, task, 0, 17)?;
            let report = String::from_utf8(bytes)?;
            assert_eq!(
                report.lines().count(),
                1 + POOL + 2 * if task == "lake" { 112 } else { 256 }
            );
            assert!(
                report
                    .lines()
                    .filter(|line| line.starts_with("D\t"))
                    .all(|line| line.split('\t').count() == 4 + POOL)
            );
        }
        Ok(())
    }
}
