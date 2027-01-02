//! The experiments of the fourth stage on bounds, on Othello endgames with the utility range declared: the pilot that chose the number of empty squares, and the check of the exit gate that every proof agrees with the solver. They print tables; run them in release mode:
//!
//! `cargo test --release -- --ignored --test-threads=1 --nocapture bounds_`
//!
//! The protocol is in `docs/verification.md` (bounds), and the results, with those of the comparisons whose losing variants are gone, are in `archives/research/experiments-stage-4.md`.

use std::time::Instant;

use super::*;
use crate::_testing::endgame::{Endgame, Heuristic, Rollouts, positions};
use crate::_testing::othello::Othello;
use crate::_testing::{Bounded, Inner};
use crate::driver::{Evaluated, Evaluator, single};
use crate::game::ZeroSum;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Eval {
    Rollouts,
    Heuristic,
}

/// What one search did.
#[derive(Clone, Copy, Debug, Default)]
struct One {
    optimal: bool,
    solved: bool,
    states: u64,
    visits: u64,
    /// Root values or exact root actions that disagree with the solver.
    disagreements: u32,
}

/// Counts states on the way to an inner evaluator.
struct Counting<'a, E> {
    inner: E,
    states: &'a mut u64,
}

impl<E: Evaluator<Bounded<Othello>>> Evaluator<Bounded<Othello>> for Counting<'_, E> {
    fn evaluate(&mut self, batch: &[&Bounded<Othello>], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        *self.states += batch.len() as u64;
        self.inner.evaluate(batch, out);
    }
}

/// The value for player 0 of a value for the player to move in `p`.
fn for_first(p: &Othello, v: i32) -> f64 {
    let v = f64::from(v);
    if p.to_move == 0 { v } else { -v }
}

/// Searches one position with halving over 16 candidates and the packet limit, and checks every proof against the solver.
fn search_one(e: &Endgame, index: usize, eval: Eval, budget: u32) -> One {
    let mut search = Search::new(
        Bounded(e.position),
        Config {
            seed: index as u64,
            // The transform of the recorded runs, which predate the standardized default.
            transform: Transform::Gumbel,
            // The spill of the recorded runs, which predate the default of spill to the root.
            spill: Spill::Lateral,
            ..Config::default()
        },
    );
    search.begin(Spec::halving(budget)).unwrap();
    let mut states = 0;
    let rng = Rng::new(0x5eed ^ index as u64);
    let k = budget / PACKET_DIVISOR;
    match eval {
        Eval::Rollouts => {
            let mut ev = Counting {
                inner: Inner(Rollouts { rng, playouts: 4 }),
                states: &mut states,
            };
            single(&mut search, &mut ev, k, || false).unwrap();
        }
        Eval::Heuristic => {
            let mut ev = Counting {
                inner: Inner(Heuristic),
                states: &mut states,
            };
            single(&mut search, &mut ev, k, || false).unwrap();
        }
    }
    let outcome = search.outcome();
    let played = outcome.played_action().unwrap();
    let best = e.moves.iter().map(|&(_, v)| v).max().unwrap();
    let mut disagreements = 0;
    let root = for_first(&e.position, best);
    if let Some((lo, hi)) = outcome.bounds()
        && !(lo <= root && root <= hi)
    {
        disagreements += 1;
    }
    let actions = outcome.actions();
    for a in &actions {
        let exact = e.moves.iter().find(|&&(m, _)| m == a.action).unwrap().1;
        let v = for_first(&e.position, exact);
        if let Some((lo, hi)) = a.bounds
            && !(lo <= v && v <= hi)
        {
            disagreements += 1;
        }
    }
    // A search that stopped solved must play an optimal move, whatever its bounds say about the root.
    let solved = outcome.stop_reason() == Some(StopReason::Solved);
    if solved && !e.optimal(played) {
        disagreements += 1;
    }
    One {
        optimal: e.optimal(played),
        solved,
        states,
        visits: u64::from(actions.iter().map(|a| a.new_visits).sum::<u32>()),
        disagreements,
    }
}

/// Runs one setting over every position on every core.
fn measure(games: &[Endgame], eval: Eval, budget: u32) -> Vec<One> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let parts: Vec<Vec<(usize, One)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    games
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| i % threads == t)
                        .map(|(i, e)| (i, search_one(e, i, eval, budget)))
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all: Vec<(usize, One)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|&(i, _)| i);
    all.into_iter().map(|(_, r)| r).collect()
}

fn count(r: &[One], f: impl Fn(&One) -> bool) -> usize {
    r.iter().filter(|o| f(o)).count()
}

/// The summary of one run: optimal and solved rates, evaluations per search, the share of visits without an evaluation, and disagreements.
fn summary(r: &[One]) -> String {
    let n = r.len() as f64;
    // The evaluation of the root is not a visit below it.
    let states: u64 = r.iter().map(|o| o.states.saturating_sub(1)).sum();
    let visits: u64 = r.iter().map(|o| o.visits).sum();
    format!(
        "optimal {:5.1}% solved {:5.1}% evals {:7.1} free {:5.1}% wrong {}",
        100.0 * count(r, |o| o.optimal) as f64 / n,
        100.0 * count(r, |o| o.solved) as f64 / n,
        states as f64 / n,
        100.0 * (1.0 - states as f64 / visits.max(1) as f64),
        r.iter().map(|o| o.disagreements).sum::<u32>(),
    )
}

#[test]
fn small_endgames_agree_with_the_solver_for_both_evaluators() {
    let games = positions(6, 3, 7);
    for eval in [Eval::Rollouts, Eval::Heuristic] {
        let results = measure(&games, eval, 128);
        assert_eq!(results.len(), games.len());
        for result in &results {
            assert_eq!(result.disagreements, 0, "{eval:?} {result:?}");
            assert!(result.solved && result.optimal, "{eval:?} {result:?}");
            assert!((1..=128).contains(&result.visits));
            assert!((1..=result.visits + 1).contains(&result.states));
        }
    }
}

#[test]
#[ignore = "experiment, minutes in release mode"]
fn bounds_pilot_of_empty_squares() {
    for empties in [10, 12, 14] {
        let start = Instant::now();
        let games = positions(100, empties, 3);
        let r = measure(&games, Eval::Heuristic, 1024);
        println!(
            "empties {empties:>2} N 1024 heuristic | {} | {:.1} s",
            summary(&r),
            start.elapsed().as_secs_f64()
        );
    }
}

/// The empty squares that the pilot chose: no count reached a fifth of solved searches, so the rule fell back to 10.
const EMPTIES: u32 = 10;

#[test]
#[ignore = "experiment, minutes in release mode"]
fn bounds_exit_gate() {
    let games = positions(1000, EMPTIES, 21);
    let mut wrong = 0;
    for eval in [Eval::Rollouts, Eval::Heuristic] {
        for budget in [64, 256, 1024] {
            let r = measure(&games, eval, budget);
            wrong += r.iter().map(|o| o.disagreements).sum::<u32>();
            println!("{eval:?} N {budget:>4} | {}", summary(&r));
        }
    }
    assert_eq!(wrong, 0, "proofs that disagree with the solver");
}

/// Compare two revisions with identical positions, draws, and evaluators.
/// Print the order of hits so differences can be paired by position.
#[test]
#[ignore = "halving with proofs on independently solved endgames"]
fn bounds_halving_choices() {
    for empties in [6, 8] {
        let games = positions(1024, empties, 14921 + u64::from(empties));
        for budget in [64, 256] {
            for eval in [Eval::Rollouts, Eval::Heuristic] {
                let mut hits = String::new();
                let (mut solved, mut refuted, mut visits, mut evaluations) = (0, 0, 0, 0);
                let start = Instant::now();
                for (i, position) in games.iter().enumerate() {
                    let mut search = Search::new(
                        Bounded(position.position),
                        Config {
                            seed: i as u64,
                            ..Config::default()
                        },
                    );
                    search.begin(Spec::halving(budget)).unwrap();
                    let k = search.packet_limit();
                    let mut ev = Counting {
                        inner: Inner(Heuristic),
                        states: &mut evaluations,
                    };
                    match eval {
                        Eval::Heuristic => single(&mut search, &mut ev, k, || false).unwrap(),
                        Eval::Rollouts => {
                            let mut ev = Counting {
                                inner: Inner(Rollouts {
                                    rng: Rng::new(i as u64 ^ 0x5eed),
                                    playouts: 1,
                                }),
                                states: &mut evaluations,
                            };
                            single(&mut search, &mut ev, k, || false).unwrap()
                        }
                    };
                    let out = search.outcome();
                    let m = out.played_action().unwrap();
                    let hit = position.optimal(m);
                    hits.push(if hit { '1' } else { '0' });
                    let is_solved = out.stop_reason() == Some(StopReason::Solved);
                    assert!(!is_solved || hit);
                    solved += usize::from(is_solved);
                    visits += out.visits().0;
                    refuted += usize::from(
                        !is_solved
                            && out.action_bounds(m, position.position.to_move) == Some((-1., -1.)),
                    );
                }
                let optimal = hits.matches('1').count();
                println!(
                    "empties={empties} visits={budget} {eval:?} hits={optimal} solved={solved} refuted={refuted} placed={visits} evals={evaluations} elapsed={:?}\n{hits}",
                    start.elapsed()
                );
            }
        }
    }
}
