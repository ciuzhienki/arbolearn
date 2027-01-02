//! The endgame experiment that decided the packet size of the second stage on Othello. It prints a table; run it in release mode:
//!
//! `cargo test --release -- --ignored --test-threads=1 --nocapture experiment_`
//!
//! The protocol is in `docs/verification.md` (endgame accuracy), and the results of this and the experiments on lateral spill and the refresh schedule, whose losing variants are gone, are in `archives/research/experiments-stage-2.md`.

mod _after_move;
mod _bandits;
mod _design;
mod _learning;
pub(super) use _design::Probe;

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::*;
use crate::_testing::endgame::{Endgame, Heuristic, Rollouts, positions};
use crate::_testing::othello::Othello;
use crate::driver::{Evaluated, Evaluator};
use crate::game::ZeroSum;
use crate::rng::Rng;

const POSITIONS: usize = 400;
const EMPTIES: u32 = 14;

/// The positions of the first runs, generated once per process.
fn endgames() -> &'static [Endgame] {
    static CELL: OnceLock<Vec<Endgame>> = OnceLock::new();
    CELL.get_or_init(|| positions(POSITIONS, EMPTIES, 1))
}

/// The fresh positions of the confirmation of the packet limit, from another seed.
pub(super) fn fresh() -> &'static [Endgame] {
    static CELL: OnceLock<Vec<Endgame>> = OnceLock::new();
    CELL.get_or_init(|| positions(4 * POSITIONS, EMPTIES, 2))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Eval {
    Rollouts,
    Heuristic,
}

#[derive(Clone, Copy, Debug)]
struct Setting {
    eval: Eval,
    budget: u32,
    k: u32,
    config: Config,
}

/// What one setting did over every position.
struct Result {
    optimal: Vec<bool>,
    states: u64,
    batches: u64,
    visits: u64,
    time: Duration,
}

/// Counts batches and states on the way to an inner evaluator.
struct Counting<'a, E> {
    inner: E,
    states: &'a mut u64,
    batches: &'a mut u64,
}

impl<E: Evaluator<Othello>> Evaluator<Othello> for Counting<'_, E> {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        *self.states += batch.len() as u64;
        *self.batches += 1;
        self.inner.evaluate(batch, out);
    }
}

/// What one search did: whether it played an optimal move, and the states, batches, and visits it used.
#[derive(Clone, Copy, Debug)]
struct One {
    optimal: bool,
    states: u64,
    batches: u64,
    visits: u64,
}

/// Searches one position under one setting.
fn search_one(e: &Endgame, index: usize, s: Setting) -> One {
    let mut search = Search::new(
        e.position,
        Config {
            seed: index as u64,
            ..s.config
        },
    );
    search.begin(Spec::halving(s.budget)).unwrap();
    let (mut states, mut batches) = (0, 0);
    let rng = Rng::new(0x5eed ^ index as u64);
    match s.eval {
        Eval::Rollouts => {
            let mut ev = Counting {
                inner: Rollouts { rng, playouts: 4 },
                states: &mut states,
                batches: &mut batches,
            };
            drive(&mut search, &mut ev, s.k);
        }
        Eval::Heuristic => {
            let mut ev = Counting {
                inner: Heuristic,
                states: &mut states,
                batches: &mut batches,
            };
            drive(&mut search, &mut ev, s.k);
        }
    }
    let played = search.outcome().played_action().unwrap();
    let visits: u32 = search
        .outcome()
        .actions()
        .iter()
        .map(|a| a.new_visits)
        .sum();
    One {
        optimal: e.optimal(played),
        states,
        batches,
        visits: u64::from(visits),
    }
}

/// The loop of [`crate::driver::single`] without its packet limit, so that the experiment can measure packets past it.
fn drive<E: Evaluator<Othello>>(search: &mut Search<Othello>, evaluator: &mut E, k: u32) {
    let mut requests = Vec::new();
    let mut evaluated = Vec::new();
    loop {
        requests.clear();
        let mut room = k;
        let mut finished = false;
        while room > 0 {
            let report = search.step(room, &mut requests);
            room = room.saturating_sub(report.placed);
            finished = matches!(report.status, Status::Finished(_));
            if report.placed == 0 || report.status != Status::Running {
                break;
            }
        }
        if requests.is_empty() {
            // Visits that ended at terminals produce no request; the search goes on unless it finished.
            if finished {
                return;
            }
            continue;
        }
        let batch: Vec<&Othello> = requests.iter().map(|r| &r.state).collect();
        evaluated.clear();
        evaluator.evaluate(&batch, &mut evaluated);
        for (request, result) in requests.iter().zip(&evaluated) {
            search
                .resolve(request.token, result.as_evaluation())
                .unwrap();
        }
    }
}

/// Runs one setting over every position of the first set on every core.
fn measure(s: Setting) -> Result {
    measure_on(endgames(), s)
}

/// Runs one setting over every position of `games` on every core.
fn measure_on(games: &[Endgame], s: Setting) -> Result {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let start = Instant::now();
    let parts: Vec<Vec<(usize, One)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    games
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| i % threads == t)
                        .map(|(i, e)| (i, search_one(e, i, s)))
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let time = start.elapsed();
    let mut all: Vec<(usize, One)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|&(i, _)| i);
    Result {
        optimal: all.iter().map(|&(_, r)| r.optimal).collect(),
        states: all.iter().map(|&(_, r)| r.states).sum(),
        batches: all.iter().map(|&(_, r)| r.batches).sum(),
        visits: all.iter().map(|&(_, r)| r.visits).sum(),
        time,
    }
}

/// The two-sided p-value of a sign test with `b` and `c` discordant positions.
pub(super) fn sign_test(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let ln_fact = |m: usize| (1..=m).map(|i| (i as f64).ln()).sum::<f64>();
    let tail: f64 = (0..=b.min(c))
        .map(|i| (ln_fact(n) - ln_fact(i) - ln_fact(n - i) - n as f64 * 2_f64.ln()).exp())
        .sum();
    (2.0 * tail).min(1.0)
}

/// The difference in optimal moves of `variant` against `base`, in points, with the p-value of the sign test.
fn compare(base: &Result, variant: &Result) -> (f64, f64) {
    let worse = base
        .optimal
        .iter()
        .zip(&variant.optimal)
        .filter(|&(&a, &b)| a && !b)
        .count();
    let better = base
        .optimal
        .iter()
        .zip(&variant.optimal)
        .filter(|&(&a, &b)| !a && b)
        .count();
    let n = base.optimal.len() as f64;
    (
        100.0 * (better as f64 - worse as f64) / n,
        sign_test(worse, better),
    )
}

fn rate(r: &Result) -> f64 {
    100.0 * r.optimal.iter().filter(|&&o| o).count() as f64 / r.optimal.len() as f64
}

fn row(s: &Setting, r: &Result, base: Option<&Result>) {
    let (diff, p) = base.map_or((0.0, 1.0), |b| compare(b, r));
    println!(
        "{:<9} N {:>4} k {:>3} | optimal {:5.1}% diff {:+5.1} p {:.3} | batch {:6.1} | {:6.2} us/visit",
        format!("{:?}", s.eval),
        s.budget,
        s.k,
        rate(r),
        diff,
        p,
        r.states as f64 / r.batches.max(1) as f64,
        r.time.as_secs_f64() * 1e6 / r.visits.max(1) as f64,
    );
}

/// Preserve the stage-two settings independently of changes in the defaults.
fn historical_config() -> Config {
    Config {
        transform: Transform::Gumbel,
        spill: Spill::Lateral,
        ..Config::default()
    }
}

#[test]
#[ignore = "experiment, minutes in release mode"]
fn experiment_packet_gap() {
    println!("{} positions with {EMPTIES} empties", endgames().len());
    for eval in [Eval::Rollouts, Eval::Heuristic] {
        for budget in [64, 256, 1024] {
            let base_setting = Setting {
                eval,
                budget,
                k: 1,
                config: historical_config(),
            };
            let base = measure(base_setting);
            row(&base_setting, &base, None);
            for k in [2, 4, 8, 16, 32, 64, 256]
                .into_iter()
                .filter(|&k| k <= budget)
            {
                let s = Setting { k, ..base_setting };
                row(&s, &measure(s), Some(&base));
            }
        }
    }
}

/// The confirmation of the packet limit in `docs/verification.md` (endgame accuracy): candidate ratios of the budget, the packets that test each, and the rule that picks the divisor.
#[test]
#[ignore = "experiment, minutes in release mode"]
fn experiment_packet_limit() {
    packet_limit(historical_config());
}

#[test]
#[ignore = "confirm the packet limit under the current search defaults"]
fn experiment_current_packet_limit() {
    packet_limit(Config::default());
}

fn packet_limit(config: Config) {
    println!("{:?} {:?}", config.transform, config.spill);
    let first: Vec<Othello> = endgames().iter().map(|e| e.position).collect();
    assert!(
        fresh().iter().all(|e| !first.contains(&e.position)),
        "the fresh positions overlap the first set"
    );
    println!("{} fresh positions with {EMPTIES} empties", fresh().len());
    let plan: [(u32, &[u32]); 3] = [
        (64, &[2, 4, 8]),
        (256, &[4, 8, 16, 32]),
        (1024, &[16, 32, 64, 128]),
    ];
    // Each candidate divisor, and whether every packet that tests its ratio passes.
    let mut verdicts: Vec<(u32, bool)> = [8, 16, 32, 64].iter().map(|&d| (d, true)).collect();
    for eval in [Eval::Rollouts, Eval::Heuristic] {
        for (budget, packets) in plan {
            let base_setting = Setting {
                eval,
                budget,
                k: 1,
                config,
            };
            let base = measure_on(fresh(), base_setting);
            row(&base_setting, &base, None);
            for &k in packets {
                let s = Setting { k, ..base_setting };
                let r = measure_on(fresh(), s);
                row(&s, &r, Some(&base));
                let (diff, p) = compare(&base, &r);
                let fails = diff < -2.0 || (diff < 0.0 && p < 0.05);
                for (d, pass) in &mut verdicts {
                    if budget / *d == k && fails {
                        *pass = false;
                    }
                }
            }
        }
    }
    for (d, pass) in &verdicts {
        println!("ratio 1/{d}: {}", if *pass { "passes" } else { "fails" });
    }
    let divisor = verdicts
        .iter()
        .find(|(_, pass)| *pass)
        .map_or(64, |&(d, _)| d);
    println!("divisor {divisor}");
}

#[test]
fn packet_measurements_count_visits_and_keep_positions_paired() {
    let games = positions(8, 5, 7);
    let setting = Setting {
        eval: Eval::Heuristic,
        budget: 32,
        k: 1,
        config: Config::default(),
    };
    let single = measure_on(&games, setting);
    let packet = measure_on(
        &games,
        Setting {
            k: 4,
            eval: Eval::Rollouts,
            ..setting
        },
    );
    assert_eq!(single.batches, single.states);
    assert!(packet.batches < packet.states && packet.states <= 4 * packet.batches);
    for results in [&single, &packet] {
        assert_eq!(results.visits, 32 * games.len() as u64);
        assert_eq!(results.optimal.len(), games.len());
    }
    for (i, game) in games.iter().enumerate() {
        assert_eq!(single.optimal[i], search_one(game, i, setting).optimal);
    }
    let (delta, p) = compare(&single, &packet);
    assert_eq!(delta, rate(&packet) - rate(&single));
    assert_eq!(compare(&packet, &single), (-delta, p));
}

#[test]
fn the_sign_test_matches_known_values() {
    assert!((sign_test(0, 0) - 1.0).abs() < 1e-12);
    // Ten discordant positions all one way: 2 / 1024.
    assert!((sign_test(0, 10) - 2.0 / 1024.0).abs() < 1e-12);
    assert!((sign_test(5, 5) - 1.0).abs() < 1e-12);
}
