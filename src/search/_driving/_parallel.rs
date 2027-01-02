//! Compare concurrent groups against one independent sequential driver per group.

use super::{Hashed, Othello, Tree, Uniform};
use crate::driver::{Evaluated, Evaluator, lockstep, lockstep_parallel};
use crate::game::ZeroSum;
use crate::search::_graph::assert_drained_graph;
use crate::search::{Config, Error, RootPolicy, Search, Spec};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

fn tree(index: usize, budget: Option<u32>) -> Search<Othello> {
    let mut search = Search::new(
        Othello::new(),
        Config {
            seed: index as u64,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root: if budget.is_none() || index.is_multiple_of(2) {
                RootPolicy::Interior
            } else {
                RootPolicy::Halving { candidates: 3 }
            },
            budget,
            ..Spec::halving(1)
        })
        .unwrap();
    search
}

#[test]
fn worker_and_group_counts_preserve_every_result_and_tree_order() {
    let input: Vec<_> = (0..17)
        .map(|i| tree(i, Some((i * 17 % 63) as u32)))
        .collect();
    for k in [0, 1, 3, 16] {
        let mut reference = input.clone();
        lockstep(&mut reference, &mut Hashed, k, || false).unwrap();
        for workers in [1, 4] {
            for group in [0, 1, 4, 5, 17, usize::MAX] {
                let mut searches = input.clone();
                let mut evaluators: Vec<_> = (0..workers).map(|_| Hashed).collect();
                lockstep_parallel(&mut searches, &mut evaluators, k, group, || false).unwrap();
                for (search, expected) in searches.iter().zip(&reference) {
                    let (out, other) = (search.outcome(), expected.outcome());
                    assert_eq!(out.actions(), other.actions());
                    assert_eq!(out.value(), other.value());
                    assert_eq!(out.stop_reason(), other.stop_reason());
                    assert_eq!(out.principal_variation(), other.principal_variation());
                    assert!(search.drained());
                    assert_drained_graph(search);
                }
            }
        }
    }
}

#[test]
fn a_foreign_request_in_the_last_group_prevents_all_dispatch() {
    let mut searches = [tree(0, Some(8)), tree(1, Some(8))];
    let mut none: [Uniform; 0] = [];
    lockstep_parallel::<Othello, _>(&mut [], &mut none, 0, 0, || false).unwrap();
    assert_eq!(
        lockstep_parallel(&mut searches, &mut none, 1, 1, || false),
        Err(Error::EvaluationCount)
    );
    let mut requests = Vec::new();
    searches[1].step(1, &mut requests);
    assert_eq!(
        lockstep_parallel(&mut searches, &mut [Uniform, Uniform], 1, 1, || false),
        Err(Error::NotDrained)
    );
    assert!(searches[0].outcome().evaluation().is_none());
    searches[1].cancel_request(requests[0].token).unwrap();
    lockstep_parallel(&mut searches, &mut [Uniform, Uniform], 1, 1, || true).unwrap();
    assert!(
        searches
            .iter()
            .all(|s| s.drained() && s.outcome().evaluation().is_none())
    );
}

enum Worker {
    Wait(Sender<()>, Receiver<()>),
    Run(Receiver<()>, Sender<()>, usize),
}

impl Evaluator<Othello> for Worker {
    fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        let timeout = Duration::from_secs(5);
        match self {
            Self::Wait(start, end) => {
                start.send(()).unwrap();
                end.recv_timeout(timeout).unwrap();
            }
            Self::Run(start, end, calls) => {
                *calls += 1;
                if *calls == 1 {
                    start.recv_timeout(timeout).unwrap();
                } else {
                    end.send(()).unwrap();
                }
            }
        }
        Uniform.evaluate(batch, out);
    }
}

#[test]
fn a_free_worker_can_take_another_group_while_the_first_call_is_blocked() {
    // Each tree needs only its root evaluation. Neither worker can finish this test alone.
    let mut searches: Vec<_> = (0..3).map(|i| tree(i, Some(0))).collect();
    let (start, started) = channel();
    let (end, finished) = channel();
    let mut workers = [Worker::Wait(start, finished), Worker::Run(started, end, 0)];
    lockstep_parallel(&mut searches, &mut workers, 1, 1, || false).unwrap();
    assert!(matches!(workers[1], Worker::Run(_, _, 2)));
    for search in &searches {
        assert!(search.outcome().evaluation().is_some());
        assert!(search.drained());
    }
}

fn open() -> Search<Tree<Othello>> {
    let mut search = Search::new(Tree(Othello::new()), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            budget: None,
            ..Spec::halving(1)
        })
        .unwrap();
    search
}

#[test]
fn one_stop_signal_drains_other_groups_and_leaves_unstarted_groups_alone() {
    let mut searches: Vec<_> = (0..15).map(|_| open()).collect();
    let calls = AtomicUsize::new(0);
    let start = Instant::now();
    let limit = Duration::from_secs(5);
    lockstep_parallel(
        &mut searches,
        &mut [Uniform, Uniform, Uniform],
        2,
        2,
        || {
            let ticket = calls.fetch_add(1, Ordering::Relaxed);
            assert!(
                start.elapsed() < limit,
                "parallel search still polling after {limit:?} and {ticket} earlier polls"
            );
            // Hold the signal once raised. The worker taking ticket 50
            // can be descheduled before it returns from this callback.
            ticket >= 50
        },
    )
    .unwrap();
    let calls = calls.load(Ordering::Relaxed);
    let elapsed = start.elapsed();
    assert!(
        elapsed < limit,
        "parallel search took {elapsed:?} to drain after {calls} polls (limit {limit:?})"
    );
    // Each of the three workers can return true at most once.
    assert!((51..=53).contains(&calls), "unexpected poll count {calls}");
    assert!(searches.iter().all(|s| s.drained()));
    assert!(searches.iter().any(|s| s.outcome().visits().0 > 0));
    assert!(
        searches
            .iter()
            .skip(6)
            .all(|s| s.outcome().evaluation().is_none())
    );
}

#[test]
fn panicking_stop_interrupts_other_open_groups() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    for workers in [1, 2, 4] {
        let mut searches: Vec<_> = (0..8).map(|_| open()).collect();
        let mut evaluators: Vec<_> = (0..workers).map(|_| Uniform).collect();
        let calls = AtomicUsize::new(0);
        let start = Instant::now();
        let limit = Duration::from_secs(5);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            lockstep_parallel(&mut searches, &mut evaluators, 1, 1, || {
                if calls.fetch_add(1, Ordering::Relaxed) == 20 {
                    panic!("stop interrupted");
                }
                start.elapsed() > limit
            })
        }));
        assert!(start.elapsed() < limit);
        assert_eq!(
            outcome.unwrap_err().downcast_ref::<&str>(),
            Some(&"stop interrupted")
        );
        assert!(searches.iter().all(|s| s.drained()));
        for search in &searches {
            assert_drained_graph(search);
        }
    }
}

enum Failure {
    Healthy,
    Empty,
    Panic,
}

impl Evaluator<Tree<Othello>> for Failure {
    fn evaluate(&mut self, batch: &[&Tree<Othello>], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        match self {
            Self::Healthy => Uniform.evaluate(batch, out),
            Self::Empty => {}
            Self::Panic => panic!("worker interrupted"),
        }
    }
}

#[test]
fn a_worker_failure_stops_open_budgets_before_joining() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    for fail in [Failure::Empty, Failure::Panic] {
        let mut searches = [open(), open()];
        let mut workers = [Failure::Healthy, fail];
        let start = Instant::now();
        let limit = Duration::from_secs(5);
        let result = catch_unwind(AssertUnwindSafe(|| {
            lockstep_parallel(&mut searches, &mut workers, 2, 1, || {
                start.elapsed() > limit
            })
        }));
        assert!(start.elapsed() < limit);
        if matches!(workers[1], Failure::Empty) {
            assert_eq!(result.unwrap(), Err(Error::EvaluationCount));
        } else {
            assert_eq!(
                result.unwrap_err().downcast_ref::<&str>(),
                Some(&"worker interrupted")
            );
        }
        assert_eq!(searches.iter().filter(|s| !s.drained()).count(), 1);
        for search in &mut searches {
            search.cancel();
            assert_drained_graph(search);
        }
    }
}

/// Compare the same 98,304 visits spread evenly or concentrated in the first quarter of the input.
#[test]
#[ignore = "a measurement for release builds with several CPU cores"]
fn compare_parallel_group_sizes() {
    let options = [(0, 256), (1, 8), (2, 8), (4, 1), (4, 8), (4, 32), (4, 64)];
    for skew in [false, true] {
        let input: Vec<_> = (0..256)
            .map(|i| tree(i, Some(if skew { u32::from(i < 64) * 1536 } else { 384 })))
            .collect();
        let mut reference = input.clone();
        lockstep(&mut reference, &mut Uniform, 1, || false).unwrap();
        let visits: u64 = reference.iter().map(|s| s.outcome().visits().0).sum();
        assert_eq!(visits, 98_304);
        for trial in 0..options.len() {
            for offset in 0..options.len() {
                // Every option occupies each position in the timing order once.
                let (workers, size) = options[(trial + offset) % options.len()];
                let mut searches = input.clone();
                let mut evaluators: Vec<_> = (0..workers).map(|_| Uniform).collect();
                let start = Instant::now();
                if workers == 0 {
                    lockstep(&mut searches, &mut Uniform, 1, || false).unwrap();
                } else {
                    lockstep_parallel(&mut searches, &mut evaluators, 1, size, || false).unwrap();
                }
                let elapsed = start.elapsed().as_micros();
                for (s, expected) in searches.iter().zip(&reference) {
                    assert_eq!(s.outcome().actions(), expected.outcome().actions());
                    assert_eq!(
                        s.outcome().played_action(),
                        expected.outcome().played_action()
                    );
                }
                println!(
                    "parallel skew={skew} trial={trial} workers={workers} group={size} us={elapsed}"
                );
            }
        }
    }
}
