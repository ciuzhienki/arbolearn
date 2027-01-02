//! Tests of the drivers and of invariants that hold after whole searches.

mod _delivery;
mod _parallel;
mod _progress;
mod _ready;

use super::_tests::run;
use super::*;
use crate::_testing::othello::Othello;
use crate::_testing::{Hashed, Tree, Uniform};
use crate::driver::{Evaluated, Evaluator, lockstep, threaded};
use crate::game::ZeroSum;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

#[test]
fn lockstep_plays_many_othello_games_to_the_end_reproducibly() {
    let play = || {
        let mut games: Vec<Othello> = vec![Othello::new(); 6];
        let mut records: Vec<Vec<u8>> = vec![Vec::new(); 6];
        while games.iter().any(|g| !g.is_over()) {
            let live: Vec<usize> = (0..games.len()).filter(|&i| !games[i].is_over()).collect();
            let mut searches: Vec<Search<Othello>> = live
                .iter()
                .map(|&i| {
                    let mut s = Search::new(
                        games[i],
                        Config {
                            seed: i as u64 + 100 * records[i].len() as u64,
                            ..Config::default()
                        },
                    );
                    s.begin(Spec::halving(16)).unwrap();
                    s
                })
                .collect();
            lockstep(&mut searches, &mut Hashed, 1, || false).unwrap();
            for (&i, s) in live.iter().zip(&searches) {
                let action = s.outcome().played_action().unwrap();
                games[i].play(action);
                records[i].push(action);
            }
        }
        records
    };
    let first = play();
    assert_eq!(first, play());
    assert!(first.iter().all(|r| r.len() >= 50));
}

#[test]
fn a_stop_callback_ends_an_unbounded_tracking_search() {
    let mut searches = vec![Search::new(Othello::new(), Config::default())];
    searches[0]
        .begin(Spec {
            budget: None,
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            exclude: vec![],
            statistics: Statistics::Reset,
        })
        .unwrap();
    let mut rounds = 0;
    lockstep(&mut searches, &mut Uniform, 1, || {
        rounds += 1;
        rounds > 200
    })
    .unwrap();
    assert!(
        searches[0]
            .outcome()
            .actions()
            .iter()
            .map(|a| a.visits)
            .sum::<u32>()
            >= 150
    );
    assert_eq!(searches[0].outcome().stop_reason(), None);
}

/// Checks every cached decision mean against a fresh sum in the same order.
fn assert_values_follow_their_definition<G: Game<Utility = ZeroSum>>(search: &Search<G>) {
    let store = &search.store;
    for (n, node) in store.nodes.iter().enumerate() {
        if node.kind != Kind::Decision {
            continue;
        }
        let mut sum = node.eval.0;
        let mut count = 1;
        for i in store.touched(n as u32) {
            let (visits, child) = (store.stats.visits[i], store.stats.child[i]);
            if visits > 0 {
                sum += visits as f64 * store.value(child).0;
                count += visits;
            }
        }
        assert_eq!(node.count, count, "node {n}");
        assert_eq!(node.mean.0, sum * (1. / count as f64), "node {n}");
    }
}

#[test]
fn values_follow_their_definition_after_a_search() {
    for (k, root) in [
        (1, RootPolicy::Halving { candidates: 8 }),
        (7, RootPolicy::Interior),
    ] {
        let mut search = Search::new(
            Tree(Othello::new()),
            Config {
                seed: 2,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                root,
                ..Spec::halving(500)
            })
            .unwrap();
        run(&mut search, k, &mut Hashed);
        assert_values_follow_their_definition(&search);
    }
}

#[test]
fn the_single_driver_fills_batches_from_one_search() {
    let mut search = Search::new(
        Tree(Othello::new()),
        Config {
            seed: 4,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(400)
        })
        .unwrap();
    crate::driver::single(&mut search, &mut Hashed, 16, || false).unwrap();
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
    assert_eq!(
        search
            .outcome()
            .actions()
            .iter()
            .map(|a| a.visits)
            .sum::<u32>(),
        400
    );
    assert_values_follow_their_definition(&search);
}

/// Wraps [`Hashed`], sleeps for a time that depends on its offset and on the number of calls, and records the most states that all copies evaluate at once.
struct Watched<'a> {
    offset: u64,
    calls: u64,
    inside: &'a AtomicU32,
    most: &'a AtomicU32,
}

impl<G: Game<Utility = ZeroSum> + std::hash::Hash> Evaluator<G> for Watched<'_> {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, ZeroSum>>) {
        let n = batch.len() as u32;
        let now = self.inside.fetch_add(n, Ordering::SeqCst) + n;
        self.most.fetch_max(now, Ordering::SeqCst);
        self.calls += 1;
        std::thread::sleep(Duration::from_micros(
            200 + (self.offset + 37 * self.calls) % 400,
        ));
        Hashed.evaluate(batch, out);
        self.inside.fetch_sub(n, Ordering::SeqCst);
    }
}

fn threaded_search(
    root: RootPolicy,
    budget: u32,
    offsets: &[u64],
    k: u32,
) -> (Search<Tree<Othello>>, u32) {
    let (inside, most) = (AtomicU32::new(0), AtomicU32::new(0));
    let mut evaluators: Vec<Watched> = offsets
        .iter()
        .map(|&offset| Watched {
            offset,
            calls: 0,
            inside: &inside,
            most: &most,
        })
        .collect();
    let mut search = Search::new(
        Tree(Othello::new()),
        Config {
            seed: 9,
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root,
            ..Spec::halving(budget)
        })
        .unwrap();
    threaded(&mut search, &mut evaluators, k, || false).unwrap();
    (search, most.load(Ordering::SeqCst))
}

#[test]
fn threaded_rejects_missing_workers_and_foreign_requests_before_retry() {
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(8)).unwrap();
    let mut empty: [Hashed; 0] = [];
    assert_eq!(
        threaded(&mut search, &mut empty, 1, || false),
        Err(Error::EvaluationCount)
    );
    assert!(search.drained());
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    assert_eq!(requests.len(), 1);
    assert_eq!(
        threaded(&mut search, &mut [Hashed], 1, || false),
        Err(Error::NotDrained)
    );
    assert!(!search.drained());
    search.cancel();
    threaded(&mut search, &mut [Hashed], 1, || false).unwrap();
    assert!(search.drained());
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
}

#[test]
fn the_threaded_driver_with_one_evaluator_is_the_single_driver() {
    for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 8 }] {
        let (threaded, _) = threaded_search(root, 400, &[0], 8);
        let mut single = Search::new(
            Tree(Othello::new()),
            Config {
                seed: 9,
                ..Config::default()
            },
        );
        single
            .begin(Spec {
                root,
                ..Spec::halving(400)
            })
            .unwrap();
        crate::driver::single(&mut single, &mut Hashed, 8, || false).unwrap();
        assert_eq!(threaded.outcome().actions(), single.outcome().actions());
        assert_eq!(threaded.outcome().stop_reason(), Some(StopReason::Budget));
    }
}

#[test]
fn threaded_runs_reproduce_themselves_whatever_the_timing() {
    for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 16 }] {
        let (first, _) = threaded_search(root, 1600, &[0, 130, 260], 8);
        let (second, _) = threaded_search(root, 1600, &[300, 0, 90], 8);
        assert_eq!(first.outcome().actions(), second.outcome().actions());
        assert!(first.drained());
        assert_values_follow_their_definition(&first);
    }
}

#[test]
fn threaded_visits_in_flight_stay_within_the_packet_limit() {
    // A budget of 256 allows 8 visits in flight, a single packet; 3200 allows 100, more than the 4 packets of 8.
    let (_, most) = threaded_search(RootPolicy::Interior, 256, &[0, 0, 0, 0], 8);
    assert!(most <= 8, "{most} states at once");
    let (_, most) = threaded_search(RootPolicy::Interior, 3200, &[0, 0, 0, 0], 8);
    assert!(most > 8 && most <= 32, "{most} states at once");
}

#[test]
fn a_stopped_threaded_search_is_drained() {
    let mut search = Search::new(Tree(Othello::new()), Config::default());
    search
        .begin(Spec {
            budget: None,
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            exclude: vec![],
            statistics: Statistics::Reset,
        })
        .unwrap();
    let mut calls = 0;
    threaded(&mut search, &mut [Hashed, Hashed, Hashed], 4, || {
        calls += 1;
        calls > 50
    })
    .unwrap();
    assert!(search.drained());
    assert!(
        search
            .outcome()
            .actions()
            .iter()
            .map(|a| a.visits)
            .sum::<u32>()
            >= 20
    );
    assert_values_follow_their_definition(&search);
}

#[test]
fn bounded_rounds_preserve_the_packet_order_across_unequal_budgets() {
    #[derive(Default)]
    struct Recorded {
        rows: Vec<Othello>,
        sizes: Vec<usize>,
    }
    impl Evaluator<Othello> for Recorded {
        fn evaluate(&mut self, batch: &[&Othello], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
            assert!(!batch.is_empty() && out.is_empty());
            self.rows.extend(batch.iter().copied().copied());
            self.sizes.push(batch.len());
            Hashed.evaluate(batch, out);
        }
    }
    let start = || {
        [0, 256, 7, 64, 1, 512].map(|budget| {
            let mut s = Search::new(Othello::new(), Config::default());
            s.begin(Spec::halving(budget)).unwrap();
            s
        })
    };
    for k in [0, 1, 8, 256] {
        // Schedule each tree explicitly in slice order, independent of the driver's active list.
        let mut reference = start();
        let mut full = Recorded::default();
        let mut pending = Vec::new();
        let mut replies = Vec::new();
        while reference
            .iter()
            .any(|s| s.outcome().stop_reason().is_none())
        {
            let mut owners = Vec::new();
            for (id, search) in reference.iter_mut().enumerate() {
                if search.outcome().stop_reason().is_none() {
                    search.step(k.max(1).min(search.packet_limit()), &mut pending);
                    owners.resize(pending.len(), id);
                }
            }
            if pending.is_empty() {
                continue;
            }
            let inputs: Vec<_> = pending.iter().map(|r| &r.state).collect();
            full.evaluate(&inputs, &mut replies);
            for ((id, request), output) in owners
                .into_iter()
                .zip(pending.drain(..))
                .zip(replies.drain(..))
            {
                reference[id]
                    .resolve(request.token, output.as_evaluation())
                    .unwrap();
            }
        }
        for limit in [0, 1, 3, 5, 17, usize::MAX] {
            let mut searches = start();
            let mut bounded = Recorded::default();
            crate::driver::lockstep_bounded(&mut searches, &mut bounded, k, limit, || false)
                .unwrap();
            let expected: Vec<usize> = full
                .sizes
                .iter()
                .flat_map(|&n| {
                    (0..n)
                        .step_by(limit.max(1))
                        .map(move |i| (n - i).min(limit.max(1)))
                })
                .collect();
            assert_eq!(bounded.sizes, expected);
            assert_eq!(bounded.rows, full.rows);
            for (result, original) in searches.iter().zip(&reference) {
                assert!(result.drained());
                assert_eq!(result.outcome().actions(), original.outcome().actions());
                assert_eq!(
                    result.outcome().stop_reason(),
                    original.outcome().stop_reason()
                );
            }
        }
    }
}

#[test]
fn a_bounded_stop_finishes_the_whole_round_and_preserves_foreign_requests() {
    let mut group: Vec<_> = (0..7)
        .map(|_| {
            let mut s = Search::new(Othello::new(), Config::default());
            s.begin(Spec::halving(256)).unwrap();
            s
        })
        .collect();
    let mut pending = Vec::new();
    group[4].step(1, &mut pending);
    assert_eq!(
        crate::driver::lockstep_bounded(&mut group, &mut Hashed, 4, 2, || false),
        Err(Error::NotDrained)
    );
    assert_eq!(group.iter().map(Search::pending_requests).sum::<usize>(), 1);
    group[4].cancel_request(pending[0].token).unwrap();
    let mut rounds = 0;
    crate::driver::lockstep_bounded(&mut group, &mut Hashed, 4, 2, || {
        rounds += 1;
        rounds > 2
    })
    .unwrap();
    for s in &group {
        assert!(s.drained());
        assert_eq!(s.outcome().visits(), (4, 4));
    }
}
