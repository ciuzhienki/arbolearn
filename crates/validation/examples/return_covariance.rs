//! Hold marginal errors fixed and measure the value of cross-horizon covariance.
//! See docs/performance/returns/covariance-protocol.md for the frozen comparison.

#[path = "common/inventory.rs"]
mod inventory;
#[path = "return_covariance/moments.rs"]
mod moments;
#[path = "return_covariance/population.rs"]
mod population;
#[path = "return_covariance/sampling.rs"]
mod sampling;
#[cfg(test)]
#[path = "return_covariance/tests.rs"]
mod tests;

use arbolearn::{
    rl::{
        mdp::Mdp,
        returns::{ReturnFit, ReturnPlan},
    },
    rng::Rng,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use sampling::{Path, Paths, Table, fitted, forecast, paths, references, values};
use std::{fmt::Write, num::NonZeroUsize};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const GAMMA: f64 = 0.9;
const LIMIT: usize = 13;
const DEPTHS: [usize; 5] = [1, 2, 4, 8, LIMIT];
const TRAIN: usize = 512;
const TEST: usize = 1024;
const RUNS: u64 = 64;

#[derive(Default)]
struct Cost {
    steps: usize,
    leaves: usize,
}

impl Cost {
    // Share the prefix across all active depths. The terminal transition and the last decision of the finite objective need no leaf.
    fn add(&mut self, length: usize, active: impl Iterator<Item = usize>, reads: bool) {
        let mut last = 0;
        for depth in active {
            last = depth;
            self.leaves += usize::from(reads && depth < length);
        }
        self.steps += length.min(last);
    }
}

struct Candidate<'a> {
    fields: String,
    hybrid: bool,
    critic: &'a Table,
    reads: bool,
    full: ReturnPlan,
    diagonal: ReturnPlan,
}

impl Candidate<'_> {
    fn score(&self, held: &Paths, truth: f64) -> Result<String> {
        let paths = if self.hybrid {
            &held.hybrid
        } else {
            &held.real
        };
        let n = self.full.n_step().get();
        let mut sums = [0.; 7];
        let (mut single, mut full, mut diagonal) =
            (Cost::default(), Cost::default(), Cost::default());
        for path in paths {
            let a = forecast(&self.full, path, self.critic)?;
            let b = forecast(&self.diagonal, path, self.critic)?;
            let at = |depth| {
                a.estimates()
                    .find(|(d, _)| *d == depth)
                    .map(|(_, x)| x)
                    .ok_or("bad depth")
            };
            let errors = [at(1)?, at(LIMIT)?, at(n)?, a.target(), b.target()].map(|v| v - truth);
            for (sum, x) in sums.iter_mut().zip(
                errors
                    .map(|e| e * e)
                    .into_iter()
                    .chain(errors.into_iter().skip(3)),
            ) {
                *sum += x;
            }
            single.add(path.len(), std::iter::once(n), self.reads);
            for (cost, plan) in [(&mut full, &self.full), (&mut diagonal, &self.diagonal)] {
                let active = plan.weights().filter(|&(_, w)| w > 0.).map(|(d, _)| d);
                cost.add(path.len(), active, self.reads);
            }
        }
        let mut fields = self.fields.clone();
        for sum in sums {
            assert!(sum.is_finite());
            write!(fields, ",{}", sum / paths.len() as f64)?;
        }
        write!(fields, ",{}", paths.iter().map(Path::len).sum::<usize>())?;
        for cost in [single, full, diagonal] {
            write!(fields, ",{},{}", cost.steps, cost.leaves)?;
        }
        Ok(fields)
    }
}

struct Snapshot {
    key: String,
    work: String,
    fit: ReturnFit,
    plan: ReturnPlan,
}

struct Cell<'a> {
    hybrid: bool,
    leaf: &'static str,
    critic: &'a Table,
    snapshots: Vec<Snapshot>,
}

fn trial(
    name: &str,
    task: &Mdp,
    exact: &Table,
    seed: u64,
    population: bool,
) -> Result<Vec<String>> {
    let limit = NonZeroUsize::try_from(LIMIT)?;
    let truth = *exact
        .first()
        .and_then(|row| row.get(task.start()))
        .ok_or("no start")?;
    let mut stream = Rng::new(seed);
    let (model, draws) = fitted(task, stream.fork())?;
    let (teacher, critic_draws) = fitted(task, stream.fork())?;
    assert_eq!(draws, critic_draws);
    let learned = values(&teacher)?;
    let zero = vec![vec![0.; task.states()]; LIMIT + 1];
    let count = if population { 8192 } else { TRAIN };
    let labels = references(task, count, stream.fork())?;
    let train = paths(task, &model, count, stream.fork())?;
    let cold = ReturnFit::<f64>::new(limit).freeze();
    let mut cells = Vec::new();
    for (source, paths, hybrid) in [
        ("real", &train.real, false),
        ("hybrid", &train.hybrid, true),
    ] {
        for (leaf, critic) in [("zero", &zero), ("fitted", &learned), ("exact", exact)] {
            let mut snapshots = Vec::new();
            let reads = leaf != "zero";
            let mut work = Cost::default();
            let mut direct = ReturnFit::new(limit);
            let mut noisy = ReturnFit::new(limit);
            let mut label_steps = 0;
            for (path, &(y, length)) in paths.iter().zip(&labels) {
                let sample = forecast(&cold, path, critic)?;
                direct.observe(sample.clone(), truth)?;
                noisy.observe(sample, y)?;
                work.add(path.len(), DEPTHS.into_iter(), reads);
                label_steps += length;
                let n = direct.count();
                if n != 32 && n != TRAIN as u64 && n != count as u64 {
                    continue;
                }
                let a = if hybrid { draws } else { 0 };
                let b = if leaf == "fitted" { critic_draws } else { 0 };
                for (target, fit, steps) in
                    [("exact", &direct, 0), ("rollout", &noisy, label_steps)]
                {
                    snapshots.push(Snapshot {
                        key: format!("{name},{seed},{source},{leaf},{target},{n}"),
                        work: format!("{truth},{a},{b},{},{},{steps}", work.steps, work.leaves),
                        fit: fit.clone(),
                        plan: fit.freeze(),
                    });
                }
            }
            cells.push(Cell {
                hybrid,
                leaf,
                critic,
                snapshots,
            });
        }
    }
    if population {
        return population::report(task, &model, exact, cells);
    }
    let mut candidates = Vec::new();
    for cell in cells {
        for snapshot in cell.snapshots {
            let full = snapshot.plan;
            let diagonal = moments::diagonal(&snapshot.fit)?;
            let mut fields = format!(
                "{},{TEST},{},{}",
                snapshot.key,
                snapshot.work,
                full.n_step()
            );
            for plan in [&full, &diagonal] {
                for x in moments::components(&snapshot.fit, plan) {
                    write!(fields, ",{x}")?;
                }
                for (_, w) in plan.weights() {
                    write!(fields, ",{w}")?;
                }
            }
            candidates.push(Candidate {
                fields,
                hybrid: cell.hybrid,
                critic: cell.critic,
                reads: cell.leaf != "zero",
                full,
                diagonal,
            });
        }
    }
    // Every weight, candidate, and comparison is fixed before drawing the holdout stream, including the choices for the smaller prefix.
    assert_eq!(candidates.len(), 24);
    let held = paths(task, &model, TEST, stream.fork())?;
    candidates.iter().map(|c| c.score(&held, truth)).collect()
}

const HEADER: &str = concat!(
    "task,seed,source,critic,label,train,test,truth,model_draws,critic_draws,train_steps,train_leaves,label_steps,n_step,",
    "full_bias,full_diagonal,full_cross,full_w1,full_w2,full_w4,full_w8,full_w13,",
    "diag_bias,diag_diagonal,diag_cross,diag_w1,diag_w2,diag_w4,diag_w8,diag_w13,",
    "one_mse,last_mse,single_mse,full_mse,diag_mse,full_test_bias,diag_test_bias,",
    "test_steps,single_steps,single_leaves,full_steps,full_leaves,diag_steps,diag_leaves"
);

fn tasks() -> Result<[(&'static str, Mdp, u64); 3]> {
    Ok([
        ("lake", FrozenLake::default().model()?, 9_113_000),
        ("cliff", CliffWalking::slippery().model()?, 9_114_000),
        ("inventory", inventory::model()?, 9_115_000),
    ])
}

fn main() -> Result<()> {
    let population = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--population") => true,
        Some("--coupling") => return population::coupling::run(),
        _ => return Err("expected no arguments, --population or --coupling".into()),
    };
    println!(
        "{}",
        if population {
            population::HEADER
        } else {
            HEADER
        }
    );
    for (name, task, base) in tasks()? {
        let exact = values(&task)?;
        let first = if population { base + 3000 } else { base };
        for seed in first..first + RUNS {
            for row in trial(name, &task, &exact, seed, population)? {
                println!("{row}");
            }
        }
    }
    Ok(())
}
