//! Paired Othello decisions with and without the equal-prior permutation.
//! See crates/bench/compare/budget/decision_order/protocol.md for the fixed panel.

// The benchmark also exposes adapters for experiments outside this example.
#[allow(dead_code)]
#[path = "../src"]
mod shared {
    pub mod othello;
    pub mod positions;
}
use shared::{othello, positions};

use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, ZeroSum},
    rng::Rng,
    search::{Config, Interior, Search, StopReason},
};
use othello::{Move, Othello, policy, solver::Solver};
use positions::Position;
use serde::Serialize;
use serde_json::json;
use std::{collections::HashSet, io::Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const COUNT: usize = 512;
const EMPTIES: u32 = 10;
const LINES: u64 = 37_841_000;
const REPEATS: u64 = 37_842_000;

fn panel(count: usize, empties: u32, seed: u64) -> Vec<(u64, Position)> {
    let mut seen = HashSet::new();
    let mut solver = Solver::default();
    let (mut skipped, mut duplicates, mut tied) = (0, 0, 0);
    let selected = (0..)
        .filter_map(|index| {
            let Some((root, moves)) = positions::random_line(index, empties, seed) else {
                skipped += 1;
                return None;
            };
            if !seen.insert(root) {
                duplicates += 1;
                return None;
            }
            let values = solver.values(&root);
            if values.windows(2).all(|pair| pair[0].1 == pair[1].1) {
                tied += 1;
                return None;
            }
            Some((index, Position { moves, values }))
        })
        .take(count)
        .collect();
    eprintln!("early_or_forced={skipped} duplicate={duplicates} all_equal={tied} retained={count}");
    selected
}

// Othello supplies a lossless graph key including color and consecutive passes.
// Mix both halves into a private stream. Evaluation order consumes no shared draws.
fn leaf_rng(state: &Othello, seed: u64) -> Rng {
    let key = state.key().expect("Othello has a graph key");
    let low = Rng::new(seed ^ key as u64).next_u64();
    Rng::new(low ^ (key >> 64) as u64)
}

#[derive(Default)]
struct Leaves {
    seed: u64,
    rows: u32,
    plies: u32,
}

impl Evaluator<Othello> for Leaves {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        for &state in batch {
            let mut row = Uniform::predict(state);
            let mut rng = leaf_rng(state, self.seed);
            let mut board = *state;
            while !board.is_over() {
                let Some(action) = board.pick(rng.next_u64()) else {
                    break;
                };
                board.play(action);
                self.plies += 1;
            }
            row.value = ZeroSum(f64::from(board.result_for(0)));
            self.rows += 1;
            out.push(row);
        }
    }
}

#[derive(Clone, Copy)]
struct Seeds {
    search: u64,
    leaf: u64,
}

impl Seeds {
    fn next(rng: &mut Rng) -> Self {
        Self {
            search: rng.next_u64(),
            leaf: rng.next_u64(),
        }
    }
}

#[derive(Debug, Serialize, PartialEq)]
struct Decision {
    order: Vec<Move>,
    action: Move,
    exact: i32,
    regret: i32,
    hit: bool,
    visits: u64,
    evaluations: u32,
    plies: u32,
    nodes: usize,
    solved: bool,
}

fn score(values: &[(Move, i32)], action: Move) -> Result<(i32, i32)> {
    let best = values.iter().map(|&(_, v)| v).max().ok_or("empty oracle")?;
    let &(_, exact) = values
        .iter()
        .find(|&&(a, _)| a == action)
        .ok_or("illegal recommendation")?;
    Ok((exact, best - exact))
}

fn decision(
    root: Othello,
    values: &[(Move, i32)],
    seeds: Seeds,
    budget: u32,
    shuffle: bool,
) -> Result<Decision> {
    let config = Config {
        seed: seeds.search,
        shuffle_equal_priors: shuffle,
        ..Config::default()
    };
    let mut search = Search::new(root, config);
    search.begin(policy::policy(budget, Interior::Tracking))?;
    let mut leaves = Leaves {
        seed: seeds.leaf,
        ..Leaves::default()
    };
    driver::single(&mut search, &mut leaves, 1, || false)?;
    let out = search.outcome();

    // Inspect the solver labels only after the search has finished.
    let order = out.visit_counts().map(|(a, _, _)| a).collect::<Vec<_>>();
    let mut sorted = order.clone();
    sorted.sort_unstable();
    if !sorted.iter().copied().eq(values.iter().map(|&(a, _)| a)) || (!shuffle && order != sorted) {
        return Err("root support or stable order changed".into());
    }
    let (visits, added) = out.visits();
    let solved = match out.stop_reason() {
        Some(StopReason::Budget) if visits == u64::from(budget) => false,
        Some(StopReason::Solved) if visits <= u64::from(budget) => true,
        reason => return Err(format!("unexpected stop {reason:?} after {visits} visits").into()),
    };
    if visits != added {
        return Err("undrained or inherited visits".into());
    }
    let action = out.played_action().ok_or("missing recommendation")?;
    let (exact, regret) = score(values, action)?;
    Ok(Decision {
        order,
        action,
        exact,
        regret,
        hit: regret == 0,
        visits,
        evaluations: leaves.rows,
        plies: leaves.plies,
        nodes: out.node_count(),
        solved,
    })
}

fn main() -> Result<()> {
    let mut seeds = Rng::new(REPEATS);
    let mut failures = 0;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for (id, (line, position)) in panel(COUNT, EMPTIES, LINES).into_iter().enumerate() {
        let root = position.state();
        let key = root.key().ok_or("missing graph key")?;
        for repeat in 0..4 {
            let pair = Seeds::next(&mut seeds);
            for budget in [32, 128] {
                let mut run =
                    |shuffle| match decision(root, &position.values, pair, budget, shuffle) {
                        Ok(row) => json!(row),
                        Err(error) => {
                            failures += 1;
                            json!({"error":error.to_string()})
                        }
                    };
                let stable = run(false);
                let shuffled = run(true);
                let record = json!({
                    "id":id,"line":line,"key":format!("{key:032x}"),"values":position.values,
                    "repeat":repeat,"budget":budget,"search":pair.search,"leaf":pair.leaf,
                    "stable":stable,"shuffled":shuffled
                });
                writeln!(out, "{record}")?;
            }
        }
    }
    out.flush()?;
    if failures != 0 {
        return Err(format!("{failures} failed searches").into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "decision_order/tests.rs"]
mod tests;
