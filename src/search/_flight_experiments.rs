//! The endgame experiment on visits in flight from earlier batches, step 2 of `archives/research/proposal-stage-6.md`: PUCT at every node with packets of 8 and two batches in flight, under the current rule and under a virtual loss, against packets of 1. Run it in release mode:
//!
//! `cargo test --release -- --ignored --nocapture experiment_two_batches`

use std::collections::VecDeque;

use super::_experiments::{fresh, sign_test};
use super::*;
use crate::_testing::endgame::{Endgame, Heuristic};
use crate::_testing::othello::Othello;
use crate::driver::{Evaluated, Evaluator};
use crate::game::ZeroSum;

/// One way to search: visits per packet, packets in flight at once, and the virtual loss.
#[derive(Clone, Copy, Debug)]
struct Way {
    k: u32,
    depth: usize,
    loss: Option<f64>,
    spill: Spill,
    /// The defaults of the library, tracking below a root of halving, instead of PUCT at every node.
    tracking: bool,
}

/// Counts the states and batches that reach the evaluator.
struct Counting {
    states: u64,
    batches: u64,
}

impl Evaluator<Othello> for Counting {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        self.states += batch.len() as u64;
        self.batches += 1;
        Heuristic.evaluate(batch, out);
    }
}

/// Searches one position and returns whether it played an optimal move, with the states and batches it evaluated.
fn optimal(e: &Endgame, index: usize, budget: u32, way: Way) -> Tally {
    let mut counting = Counting {
        states: 0,
        batches: 0,
    };
    if way.tracking {
        let mut search = Search::new(
            e.position,
            Config {
                seed: index as u64,
                spill: way.spill,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(budget)).unwrap();
        pipeline(&mut search, &mut counting, way.k, way.depth);
        let optimal = e.optimal(search.outcome().played_action().unwrap());
        return (optimal, counting.states, counting.batches);
    }
    let mut search = Search::new(
        e.position,
        Config {
            seed: index as u64,
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: way.loss,
            },
            spill: way.spill,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
    pipeline(&mut search, &mut counting, way.k, way.depth);
    let optimal = e.optimal(search.outcome().played_action().unwrap());
    (optimal, counting.states, counting.batches)
}

/// Keeps up to `depth` batches of up to `k` visits in flight and resolves the oldest first, as the threaded driver does with `depth` evaluators, without its packet limit.
pub(super) fn pipeline<E: Evaluator<Othello>>(
    search: &mut Search<Othello>,
    evaluator: &mut E,
    k: u32,
    depth: usize,
) {
    let mut pending: VecDeque<Vec<Request<Othello>>> = VecDeque::new();
    let mut evaluated: Vec<Evaluated<u8, ZeroSum>> = Vec::new();
    let mut finished = false;
    loop {
        while !finished && pending.len() < depth {
            let mut requests = Vec::new();
            let mut room = k;
            while room > 0 {
                let report = search.step(room, &mut requests);
                room = room.saturating_sub(report.placed);
                finished = matches!(report.status, Status::Finished(_));
                if report.placed == 0 || report.status != Status::Running {
                    break;
                }
            }
            if requests.is_empty() {
                break;
            }
            pending.push_back(requests);
        }
        let Some(batch) = pending.pop_front() else {
            if finished {
                return;
            }
            // Visits that ended at terminals produce no request; the search goes on.
            continue;
        };
        let states: Vec<&Othello> = batch.iter().map(|r| &r.state).collect();
        evaluated.clear();
        evaluator.evaluate(&states, &mut evaluated);
        for (request, result) in batch.iter().zip(&evaluated) {
            search
                .resolve(request.token, result.as_evaluation())
                .unwrap();
        }
    }
}

/// What one way did over every fresh position: whether each search played an optimal move, and the states and batches evaluated.
struct Run {
    optimal: Vec<bool>,
    states: u64,
    batches: u64,
}

/// Whether one search played an optimal move, with the states and batches it evaluated.
type Tally = (bool, u64, u64);

/// Runs one way over every fresh position on every core.
fn measure(budget: u32, way: Way) -> Run {
    let games = fresh();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let parts: Vec<Vec<(usize, Tally)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    games
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| i % threads == t)
                        .map(|(i, e)| (i, optimal(e, i, budget, way)))
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all: Vec<(usize, Tally)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|&(i, _)| i);
    Run {
        optimal: all.iter().map(|&(_, (o, _, _))| o).collect(),
        states: all.iter().map(|&(_, (_, s, _))| s).sum(),
        batches: all.iter().map(|&(_, (_, _, b))| b).sum(),
    }
}

/// The rate of optimal moves in percent, against `base` the difference in points with the p-value of the sign test, and the mean batch.
fn row(name: &str, budget: u32, r: &Run, base: Option<&Run>) {
    let n = r.optimal.len() as f64;
    let rate = 100.0 * r.optimal.iter().filter(|&&o| o).count() as f64 / n;
    let (diff, p) = base.map_or((0.0, 1.0), |b| {
        let pairs = || b.optimal.iter().zip(&r.optimal);
        let worse = pairs().filter(|&(&a, &c)| a && !c).count();
        let better = pairs().filter(|&(&a, &c)| !a && c).count();
        (
            100.0 * (better as f64 - worse as f64) / n,
            sign_test(worse, better),
        )
    });
    let batch = r.states as f64 / r.batches.max(1) as f64;
    println!(
        "N {budget:>4} {name:<40} optimal {rate:5.1}% diff {diff:+5.1} p {p:.3} batch {batch:6.1}"
    );
}

fn way(k: u32, depth: usize, loss: Option<f64>, spill: Spill) -> Way {
    Way {
        k,
        depth,
        loss,
        spill,
        tracking: false,
    }
}

#[test]
#[ignore = "experiment, minutes in release mode"]
fn experiment_two_batches() {
    println!(
        "{} fresh positions, Heuristic, PUCT at every node",
        fresh().len()
    );
    let (lateral, root, vl) = (Spill::Lateral, Spill::Root, Some(-1.0));
    for budget in [256, 1024] {
        let single = measure(budget, way(1, 1, None, lateral));
        row("packets of 1", budget, &single, None);
        for depth in [1, 2, 4] {
            for (rule, loss, spill) in [
                ("current", None, lateral),
                ("virtual loss (A)", vl, lateral),
                ("held on path (B)", None, root),
            ] {
                let name = format!("8 x {depth} in flight, {rule}");
                row(
                    &name,
                    budget,
                    &measure(budget, way(8, depth, loss, spill)),
                    Some(&single),
                );
            }
        }
    }
}

#[test]
#[ignore = "experiment, minutes in release mode"]
fn experiment_two_batches_tracking() {
    println!(
        "{} fresh positions, Heuristic, the defaults of the library",
        fresh().len()
    );
    let tracking = |k, depth, spill| Way {
        tracking: true,
        ..way(k, depth, None, spill)
    };
    for budget in [256, 1024] {
        let single = measure(budget, tracking(1, 1, Spill::Lateral));
        row("packets of 1", budget, &single, None);
        for depth in [1, 2, 4] {
            for (rule, spill) in [
                ("current", Spill::Lateral),
                ("held on path (B)", Spill::Root),
            ] {
                let name = format!("8 x {depth} in flight, {rule}");
                row(
                    &name,
                    budget,
                    &measure(budget, tracking(8, depth, spill)),
                    Some(&single),
                );
            }
        }
    }
}

#[test]
#[ignore = "experiment, minutes in release mode"]
fn experiment_spill_packets() {
    println!("{} fresh positions, Heuristic", fresh().len());
    for tracking in [false, true] {
        let rule = if tracking { "tracking" } else { "PUCT" };
        let at = |k, depth, spill| Way {
            tracking,
            ..way(k, depth, None, spill)
        };
        for budget in [256, 1024] {
            let single = measure(budget, at(1, 1, Spill::Lateral));
            row(&format!("{rule}, packets of 1"), budget, &single, None);
            for k in [16, 32, 64] {
                for depth in [1, 2] {
                    for (name, spill) in [("lateral", Spill::Lateral), ("root (B)", Spill::Root)] {
                        let label = format!("{rule}, {k} x {depth}, {name}");
                        row(
                            &label,
                            budget,
                            &measure(budget, at(k, depth, spill)),
                            Some(&single),
                        );
                    }
                }
            }
        }
    }
}
