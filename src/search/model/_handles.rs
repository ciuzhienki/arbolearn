//! Check the ownership of numeric handles against a separate table of action histories.

mod _freeze;

use super::*;
use crate::game::ZeroSum;
use crate::search::{Noise, RootPolicy, Statistics, Status, StopReason};
use std::collections::BTreeMap;

type Table = BTreeMap<usize, Vec<u8>>;

fn decision(handle: usize) -> Prediction<usize, u8, ZeroSum> {
    Prediction::Decision {
        handle,
        player: 0,
        value: ZeroSum(0.0),
        actions: (0..8).collect(),
        priors: vec![1.0; 8],
    }
}

fn retire(table: &mut Table, retired: Vec<usize>) {
    for handle in retired {
        assert!(table.remove(&handle).is_some(), "released twice: {handle}");
    }
}

#[test]
fn compaction_preserves_the_handles_of_exactly_the_retained_subtree() {
    let mut table = Table::from([(0, Vec::new())]);
    let mut next = 1;
    let mut search = ModelSearch::new(&decision(0), Config::default()).unwrap();
    let mut prefix = Vec::new();
    for turn in 0..12 {
        let mut requests = Vec::new();
        search
            .begin(Spec {
                root: if turn % 2 == 0 {
                    RootPolicy::Interior
                } else {
                    RootPolicy::Halving { candidates: 8 }
                },
                statistics: [Statistics::Reset, Statistics::Keep, Statistics::Extend][turn % 3],
                noise: Noise::Zero,
                exclude: Vec::new(),
                budget: Some(96),
            })
            .unwrap();
        let mut cancelled = false;
        for _ in 0..150 {
            let step = search.step(12, &mut requests);
            if !cancelled && !requests.is_empty() {
                search.cancel();
                assert!(search.drained());
                assert!(search.take_released().is_empty());
                cancelled = true;
                requests.clear();
                continue;
            }
            for request in requests.drain(..).rev() {
                let mut history = table[&request.state.parent].clone();
                assert!(history.starts_with(&prefix));
                history.push(request.state.action);
                assert!(
                    !table.values().any(|h| h == &history),
                    "duplicate inference of {history:?}"
                );
                let child = decision(next);
                search
                    .resolve(
                        request.token,
                        &Transition {
                            child,
                            reward: ZeroSum(0.0),
                            discount: 1.0,
                        },
                    )
                    .unwrap();
                table.insert(next, history);
                next += 1;
            }
            if matches!(step.status, Status::Finished(_)) {
                break;
            }
        }
        assert!(cancelled);
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
        let action = u8::try_from(turn % 8).unwrap();
        prefix.push(action);
        search.advance(action).unwrap();
        let handle = *search.root_handle().unwrap();
        assert_eq!(table[&handle], prefix);
        let before = table.len();
        let retained: Table = table
            .iter()
            .filter(|(_, path)| path.starts_with(&prefix))
            .map(|(&slot, path)| (slot, path.clone()))
            .collect();
        retire(&mut table, search.take_released());
        assert_eq!(retained, table);
        assert!(table.len() < before && table.len() > 1);
    }
    assert!(next > 800);
    retire(&mut table, search.into_handles());
    assert!(table.is_empty());
}

#[test]
fn dropping_a_pending_root_returns_its_parent_and_uncollected_siblings() {
    let mut search = ModelSearch::new(&decision(0), Config::default()).unwrap();
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(2)
        })
        .unwrap();
    let mut requests = Vec::new();
    search.step(2, &mut requests);
    assert_eq!(requests.len(), 2);
    for (i, r) in requests.iter().enumerate() {
        search
            .resolve(
                r.token,
                &Transition {
                    child: decision(i + 1),
                    reward: ZeroSum(0.0),
                    discount: 1.0,
                },
            )
            .unwrap();
    }
    search.advance(7).unwrap();
    assert_eq!(search.root_handle(), None);
    let mut handles = search.into_handles();
    handles.sort_unstable();
    assert_eq!(handles, [0, 1, 2]);
}

/// A batch can finish on the device even when an earlier batch has failed.
struct Fault {
    next: usize,
    invalid: Option<usize>,
    extra: bool,
}

impl Evaluator<usize, u8, ZeroSum> for Fault {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, u8>],
        out: &mut Vec<Transition<usize, u8, ZeroSum>>,
    ) {
        for _ in 0..batch.len() + usize::from(self.extra) {
            let discount = if self.invalid == Some(self.next) {
                -1.0
            } else {
                1.0
            };
            out.push(Transition {
                child: decision(self.next),
                reward: ZeroSum(0.0),
                discount,
            });
            self.next += 1;
        }
    }
}

fn started() -> ModelSearch<usize, u8, ZeroSum> {
    let mut s = ModelSearch::new(&decision(0), Config::default()).unwrap();
    s.begin(Spec {
        root: RootPolicy::Interior,
        ..Spec::halving(512)
    })
    .unwrap();
    s
}

#[test]
fn an_invalid_response_retires_the_unused_suffix_but_keeps_accepted_handles() {
    let mut search = started();
    let mut bad = Fault {
        next: 1,
        invalid: Some(2),
        extra: false,
    };
    assert_eq!(
        single(&mut search, &mut bad, 4, || false),
        Err(Error::InvalidDiscount)
    );
    assert_eq!(search.take_released(), [2, 3, 4]);
    search.cancel();
    assert_eq!(search.into_handles(), [0, 1]);
}

struct FaultWithRewards;

impl Evaluator<usize, u8, ZeroSum> for FaultWithRewards {
    fn evaluate(
        &mut self,
        batch: &[&Input<usize, u8>],
        out: &mut Vec<Transition<usize, u8, ZeroSum>>,
    ) {
        assert_eq!(batch.len(), 12);
        for i in 1..=batch.len() {
            out.push(Transition {
                reward: ZeroSum(i as f64),
                discount: if i == 7 { f64::NAN } else { 1.0 },
                child: decision(i),
            });
        }
    }
}

#[test]
fn an_error_midway_through_the_second_owner_flushes_both_accepted_prefixes() {
    let mut searches = [started(), started(), started()];
    assert_eq!(
        lockstep(&mut searches, &mut FaultWithRewards, 4, || false),
        Err(Error::InvalidDiscount)
    );
    for (i, (mut search, n)) in searches.into_iter().zip([4, 2, 0]).enumerate() {
        let first = i * 4 + 1;
        let expected = (first..first + n).collect::<Vec<_>>();
        let rejected = (first + n..first + 4).collect::<Vec<_>>();
        let value = ZeroSum(expected.iter().sum::<usize>() as f64 * (1.0 / (1 + n) as f64));
        assert_eq!(search.pending_requests(), 4 - n);
        assert_eq!(search.outcome().value(), value);
        assert_eq!(search.take_released(), rejected);
        search.cancel();
        assert_eq!(search.outcome().value(), value);
        let mut returns = search
            .outcome()
            .actions()
            .into_iter()
            .filter_map(|a| a.value.map(|v| v.0 as usize))
            .collect::<Vec<_>>();
        returns.sort_unstable();
        assert_eq!(returns, expected);
        assert_eq!(search.into_handles(), [vec![0], expected].concat());
    }
}

#[test]
fn a_wrong_result_count_retires_every_returned_handle() {
    let mut searches = [started(), started()];
    let mut bad = Fault {
        next: 1,
        invalid: None,
        extra: true,
    };
    assert_eq!(
        lockstep(&mut searches, &mut bad, 2, || false),
        Err(Error::EvaluationCount)
    );
    assert_eq!(searches[0].take_released(), [1, 2, 5]);
    assert_eq!(searches[1].take_released(), [3, 4]);
}

#[test]
fn a_failed_pipeline_retires_later_results_without_installing_them() {
    let mut search = started();
    let mut workers = [
        Fault {
            next: 1,
            invalid: Some(1),
            extra: false,
        },
        Fault {
            next: 3,
            invalid: None,
            extra: false,
        },
    ];
    assert_eq!(
        threaded(&mut search, &mut workers, 2, || false),
        Err(Error::InvalidDiscount)
    );
    assert_eq!(search.take_released(), [1, 2, 3, 4]);
    search.cancel();
    assert_eq!(search.into_handles(), [0]);
}

#[test]
fn cancelling_a_single_inference_preserves_its_parent_and_the_other_tokens() {
    let mut search = started();
    let mut requests = Vec::new();
    search.step(4, &mut requests);
    let cancelled = requests.remove(0);
    search.cancel_request(cancelled.token).unwrap();
    assert_eq!(search.pending_requests(), 3);
    assert_eq!(search.in_flight(), 3);
    let result = |handle| Transition {
        child: decision(handle),
        reward: ZeroSum(0.0),
        discount: 1.0,
    };
    assert_eq!(
        search.resolve(cancelled.token, &result(10)),
        Err(Error::UnknownToken)
    );
    for (i, r) in requests.drain(..).enumerate() {
        search.resolve(r.token, &result(i + 1)).unwrap();
    }
    assert!(search.drained());
    search.advance(cancelled.state.action).unwrap();
    search.step(1, &mut requests);
    let root = requests.pop().unwrap();
    assert_eq!(root.state, cancelled.state);
    assert_eq!((search.pending_requests(), search.in_flight()), (1, 0));
    search.cancel_request(root.token).unwrap();
    assert!(search.drained());
    assert_eq!(search.take_released(), [1, 2, 3]);
    search.step(1, &mut requests);
    let retry = requests.pop().unwrap();
    assert_eq!(root.state, retry.state);
    assert_ne!(root.token, retry.token);
    search.resolve(retry.token, &result(4)).unwrap();
    assert_eq!(search.take_released(), [0]);
    assert_eq!(search.into_handles(), [4]);
}

fn limited(limit: u32) -> ModelSearch<usize, u8, ZeroSum> {
    ModelSearch::new(
        &decision(0),
        Config {
            node_limit: Some(limit),
            ..Config::default()
        },
    )
    .unwrap()
}

#[test]
fn a_full_tree_still_batches_cancelled_inferences() {
    let mut search = limited(5);
    search.begin(Spec::halving(512)).unwrap();
    let mut requests = Vec::new();
    search.step(4, &mut requests);
    assert_eq!(requests.len(), 4);
    search.cancel();
    assert_eq!(search.outcome().node_count(), 5);
    assert_eq!(search.outcome().visits(), (0, 0));

    // Cancellation returned the visits but kept all four unevaluated leaves.
    // One lockstep round can retry them together without allocating new nodes.
    let mut model = Fault {
        next: 1,
        invalid: None,
        extra: false,
    };
    lockstep_until(
        std::slice::from_mut(&mut search),
        &mut model,
        4,
        usize::MAX,
        |_, out| out.visits().1 > 0,
    )
    .unwrap();
    assert!(search.drained());
    let out = search.outcome();
    assert_eq!(out.node_count(), 5);
    for request in requests {
        assert_eq!(out.action_visits(request.state.action), Some((1, 1)));
    }
    let mut handles = search.into_handles();
    handles.sort_unstable();
    assert_eq!(handles, [0, 1, 2, 3, 4]);
}

#[test]
fn a_failed_chunk_retires_only_its_unaccepted_results() {
    let mut group = [started(), started(), started()];
    let mut bad = Fault {
        next: 1,
        invalid: Some(4),
        extra: false,
    };
    assert_eq!(
        lockstep_bounded(&mut group, &mut bad, 4, 3, || false),
        Err(Error::InvalidDiscount)
    );
    assert_eq!(bad.next, 7);
    assert_eq!(group[0].take_released(), [4]);
    assert_eq!(group[1].take_released(), [5, 6]);
    assert!(group[2].take_released().is_empty());
    for s in &mut group {
        s.cancel();
    }
    let [first, second, third] = group;
    assert_eq!(first.into_handles(), [0, 1, 2, 3]);
    assert_eq!(second.into_handles(), [0]);
    assert_eq!(third.into_handles(), [0]);
}

#[test]
fn a_node_limit_bounds_predictions_and_compaction_releases_the_other_handles() {
    let mut s = limited(4);
    let mut next = 1;
    let mut requests = Vec::new();
    for round in 0..2 {
        s.begin(Spec::halving(256)).unwrap();
        let report = s.step(16, &mut requests);
        assert_eq!((report.placed, report.status), (3, Status::Waiting));
        assert_eq!(s.outcome().node_count(), 4);
        assert_eq!(s.pending_requests(), 3);
        for request in requests.drain(..) {
            s.resolve(
                request.token,
                &Transition {
                    reward: ZeroSum(0.0),
                    discount: 1.0,
                    child: decision(next),
                },
            )
            .unwrap();
            next += 1;
        }
        assert_eq!(s.outcome().stop_reason(), Some(StopReason::NodeLimit));
        assert!(s.drained());
        if round == 0 {
            let action = s.outcome().played_action().unwrap();
            s.advance(action).unwrap();
            assert_eq!(s.outcome().node_count(), 1);
            let released = s.take_released();
            assert_eq!(released.len(), 3);
            assert!(!released.contains(s.root_handle().unwrap()));
        }
    }
    assert_eq!(s.into_handles().len(), 4);
}

#[test]
fn a_ready_failure_retires_both_batches_in_either_order() {
    let mut search = started();
    let mut workers = [1, 3].map(|next| Fault {
        next,
        invalid: Some(next),
        extra: false,
    });
    assert_eq!(
        threaded_ready(&mut search, &mut workers, 2, || false),
        Err(Error::InvalidDiscount)
    );
    let mut unused = search.take_released();
    unused.sort_unstable();
    assert_eq!(unused, [1, 2, 3, 4]);
    assert_eq!(search.outcome().visits().0, 0);
    search.cancel();
    assert_eq!(search.into_handles(), [0]);
}

#[test]
fn parallel_groups_account_for_every_handle_even_after_an_error() {
    let starts = [1000, 2000, 3000];
    for fail in [false, true] {
        let mut searches: Vec<_> = (0..13)
            .map(|i| {
                let mut search = ModelSearch::new(&decision(i), Config::default()).unwrap();
                search.begin(Spec::halving(13)).unwrap();
                search
            })
            .collect();
        let mut workers = starts.map(|next| Fault {
            next,
            invalid: fail.then_some(next + 1),
            extra: false,
        });
        let result = lockstep_parallel(&mut searches, &mut workers, 2, 3, || false);
        assert_eq!(
            result,
            if fail {
                Err(Error::InvalidDiscount)
            } else {
                Ok(())
            }
        );

        let mut expected: Vec<_> = (0..searches.len()).collect();
        for (start, worker) in starts.into_iter().zip(workers) {
            expected.extend(start..worker.next);
        }
        let mut handles = Vec::new();
        for mut search in searches {
            if !fail {
                assert_eq!(search.outcome().visits(), (13, 13));
                assert!(search.drained());
                assert!(search.take_released().is_empty());
            }
            search.cancel();
            handles.extend(search.take_released());
            handles.extend(search.into_handles());
        }
        handles.sort_unstable();
        assert_eq!(handles, expected);
    }
}

mod _horizon;
mod _panics;
