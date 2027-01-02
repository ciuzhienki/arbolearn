//! Partial, out-of-order and malformed batches of evaluator replies.

use super::*;
use crate::_testing::dice::{Dice, RISKY};
use crate::_testing::othello::Othello;
use crate::_testing::paid::PaidZeroSum;
use crate::_testing::shuttle::{Repetition, Shuttle};
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Bounded, Hashed};
use crate::driver::Evaluator;
use crate::search::_experiments::Probe;
use crate::search::{BatchError, Error, Evaluation, Reply, Statistics, Token};
use std::hash::Hash;

fn compare<G: Game<Utility = ZeroSum> + Hash>(root: G) {
    let mut search = Search::new(
        root,
        Config {
            variance: true,
            afterstates: true,
            ..Config::default()
        },
    );
    for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Reset] {
        search
            .begin(Spec {
                statistics,
                ..Spec::halving(176)
            })
            .unwrap();
        let mut requests = Vec::new();
        for round in 0..500 {
            let report = search.step(16, &mut requests);
            if matches!(report.status, Status::Finished(_)) {
                assert!(requests.is_empty());
                break;
            }
            if round % 13 == 2
                && let Some(r) = requests.pop()
            {
                search.cancel_request(r.token).unwrap();
            }
            requests.reverse();
            let mut results = Vec::new();
            let states = requests.iter().map(|r| &r.state).collect::<Vec<_>>();
            Hashed.evaluate(&states, &mut results);
            let replies = requests
                .iter()
                .zip(&results)
                .map(|(r, v)| (r.token, v.as_evaluation()))
                .collect::<Vec<_>>();
            // Some pending rows outlive this batch. Read the live report before and after delivery.
            let count = if round % 3 == 0 {
                replies.len().div_ceil(2)
            } else {
                replies.len()
            };
            drop(search.outcome().actions());
            let mut reference = search.clone();
            reference.probe = Probe::Packet;
            for &(token, result) in &replies[..count] {
                reference.resolve(token, result).unwrap();
            }
            search.resolve_batch(&replies[..count]).unwrap();
            requests.drain(..count);
            assert_eq!(search.pending_requests(), requests.len());
            assert_eq!(search.in_flight(), reference.in_flight());
            assert_eq!(search.noise, reference.noise);
            assert_eq!(search.store.stats.visits, reference.store.stats.visits);
            assert_eq!(search.store.stats.q, reference.store.stats.q);
            assert_eq!(search.store.stats.flight, reference.store.stats.flight);
            let a = search.outcome();
            let b = reference.outcome();
            assert_eq!(a.stop_reason(), b.stop_reason());
            assert_eq!(a.value(), b.value());
            assert_eq!(a.spread(0), b.spread(0));
            assert_eq!(a.actions(), b.actions());
            assert_eq!(a.training_targets(), b.training_targets());
        }
        assert!(search.outcome().stop_reason().is_some());
        assert_drained_graph(&search);
    }
}

#[test]
fn partial_batches_match_individual_replies_after_every_call() {
    compare(Othello::new());
    compare(PaidZeroSum::new(102, 5, 4, true));
    compare(Bounded(TicTacToe::default()));
    compare(Shuttle::new(Repetition::Threefold));
    compare(Dice::new(4));
    let mut roll = Dice::new(4);
    roll.play(RISKY);
    compare(roll);
}

type Answer = Reply<Evaluation<'static, u16, ZeroSum>>;

fn answer(token: Token, a: u16) -> Answer {
    (
        token,
        Evaluation {
            actions: &[0],
            priors: &[1.0],
            value: ZeroSum(f64::from(a) / 4096.0),
        },
    )
}

fn open(width: u16) -> (Search<Fan>, Vec<Answer>) {
    let root = Fan {
        layer: Layer::Cached,
        width,
        selected: None,
        done: false,
    };
    let mut search = Search::new_ordered(root, Config::default());
    search.begin(packet(width)).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let mut results = Vec::new();
    Uniform.evaluate(&[&requests[0].state], &mut results);
    search
        .resolve_batch(&[(requests.pop().unwrap().token, results[0].as_evaluation())])
        .unwrap();
    search.step(u32::from(width), &mut requests);
    assert_eq!(requests.len(), usize::from(width));
    let replies = requests
        .iter()
        .rev()
        .map(|r| answer(r.token, r.state.selected.unwrap()))
        .collect();
    (search, replies)
}

fn rejected(search: &mut Search<Fan>, replies: &[Answer], index: usize, error: Error) {
    let before = search.clone();
    let failure = search.resolve_batch(replies).unwrap_err();
    assert_eq!(failure, BatchError { index, error });
    assert_eq!(Error::from(failure), error);
    assert_eq!(search.pending_requests(), before.pending_requests());
    assert_eq!(search.in_flight(), before.in_flight());
    assert_eq!(search.outcome().actions(), before.outcome().actions());
    assert_eq!(search.noise, before.noise);
    assert_eq!(search.store.stats.flight, before.store.stats.flight);
}

#[test]
fn bad_row_in_a_short_or_wide_batch_preserves_every_request_for_retry() {
    for width in [2, 16, 17, 128] {
        let (mut search, replies) = open(width);
        search.resolve_batch(&[]).unwrap();
        let last = replies.len() - 1;
        let mut bad = replies.clone();
        bad[last].1.value = ZeroSum(f64::NAN);
        rejected(&mut search, &bad, last, Error::NonFiniteValue);
        bad[last].1.priors = &[f32::INFINITY];
        rejected(&mut search, &bad, last, Error::NonFinitePrior);
        bad[last].0 = bad[0].0;
        rejected(&mut search, &bad, last, Error::UnknownToken);
        bad[last] = open(width).1[0];
        rejected(&mut search, &bad, last, Error::UnknownToken);
        search.resolve_batch(&replies).unwrap();
        assert_drained_graph(&search);
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
        rejected(&mut search, &replies[..1], 0, Error::UnknownToken);
    }
}

#[test]
fn dense_batches_and_sparse_subsets_detect_duplicates_across_machine_words() {
    let (mut search, replies) = open(1024);
    let mut duplicate = replies.clone();
    duplicate[1000] = duplicate[1];
    rejected(&mut search, &duplicate, 1000, Error::UnknownToken);
    let high = replies.iter().find(|(t, _)| t.index == 1023).unwrap();
    let low = replies.iter().find(|(t, _)| t.index == 63).unwrap();
    rejected(&mut search, &[*high, *low, *high], 2, Error::UnknownToken);
    search.resolve_batch(&[*high, *low]).unwrap();
    let rest = replies
        .iter()
        .copied()
        .filter(|(t, _)| *t != high.0 && *t != low.0)
        .collect::<Vec<_>>();
    search.resolve_batch(&rest).unwrap();
    assert_drained_graph(&search);
}

#[test]
fn partial_replies_can_start_anywhere_in_a_larger_request_pool() {
    let (mut search, replies) = open(1024);
    let reply = |index| *replies.iter().find(|(t, _)| t.index == index).unwrap();
    // Mix equal bit positions in different words with slots beyond the
    // bitmap. A duplicate token takes priority over its bad value.
    let group = [550, 5, 421, 1017, 742, 486, 614].map(reply);
    for repeat in group {
        let mut invalid = group.to_vec();
        invalid.push(repeat);
        invalid.last_mut().unwrap().1.value = ZeroSum(f64::NAN);
        rejected(&mut search, &invalid, group.len(), Error::UnknownToken);
    }
    let mut reference = search.clone();
    for (token, prediction) in group {
        reference.resolve(token, prediction).unwrap();
    }
    search.resolve_batch(&group).unwrap();
    assert_eq!(search.outcome().actions(), reference.outcome().actions());
    let rest = replies
        .into_iter()
        .filter(|(token, _)| group.iter().all(|(t, _)| token != t))
        .collect::<Vec<_>>();
    search.resolve_batch(&rest).unwrap();
    assert_drained_graph(&search);
}

#[test]
fn late_reply_does_not_consume_other_tokens_even_after_slot_reuse() {
    let (mut search, mut replies) = open(32);
    let late = replies.pop().unwrap();
    search.cancel_request(late.0).unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let retry = requests.pop().unwrap();
    assert_eq!(retry.token.index, late.0.index);
    assert_ne!(retry.token, late.0);
    replies.push(answer(retry.token, retry.state.selected.unwrap()));
    replies.push(late);
    rejected(&mut search, &replies, 32, Error::UnknownToken);
    search.cancel();
    search.step(32, &mut requests);
    let mut current = requests
        .iter()
        .map(|r| answer(r.token, r.state.selected.unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(current.len(), 32);
    current.push(late);
    rejected(&mut search, &current, 32, Error::StaleToken);
    search.resolve_batch(&current[..32]).unwrap();
    assert_drained_graph(&search);
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn cost_of_reply_batches() {
    use std::hint::black_box;
    use std::time::Instant;

    for (width, repeats) in [(2, 4096), (16, 1024), (128, 128), (1024, 6), (4096, 1)] {
        let (base, replies) = open(width);
        let mut expected = None;
        for round in 0..18 {
            let batch = matches!(round % 4, 1 | 2);
            let mut elapsed = 0;
            for _ in 0..repeats {
                let mut search = base.clone();
                let start = Instant::now();
                if batch {
                    search.resolve_batch(black_box(&replies)).unwrap();
                } else {
                    for &(token, result) in black_box(&replies) {
                        search.resolve(token, result).unwrap();
                    }
                }
                elapsed += start.elapsed().as_nanos();
                assert_eq!(search.outcome().visits().0, u64::from(width));
                let value = search.outcome().value();
                assert_eq!(*expected.get_or_insert(value), value);
                assert!(search.drained());
            }
            println!(
                "replies width={width} batch={batch} round={round} ns={}",
                elapsed / repeats
            );
        }
    }
}
