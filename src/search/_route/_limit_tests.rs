//! A node limit applies at allocation, including within a packet and below chance nodes.

use crate::_testing::{Uniform, dice::Dice, othello::Othello};
use crate::driver;
use crate::game::{Game, ZeroSum};
use crate::search::_graph::assert_drained_graph;
use crate::search::_tests::run;
use crate::search::{
    Config, Error, Evaluation, Interior, Noise, RootPolicy, Search, Spec, Spill, Statistics,
    Status, StopReason,
};

fn config(limit: u32) -> Config {
    Config {
        node_limit: Some(limit),
        ..Config::default()
    }
}

#[derive(Clone)]
struct Branch(u8);

impl Game for Branch {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.0 < 12 {
            out.extend(0..4);
        }
    }
    fn play(&mut self, _: u8) {
        self.0 += 1;
    }
    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 == 12).then_some(ZeroSum(0.0))
    }
}

fn reply() -> Evaluation<'static, u8, ZeroSum> {
    Evaluation {
        actions: &[0, 1, 2, 3],
        priors: &[1.; 4],
        value: ZeroSum(0.0),
    }
}

#[test]
fn stop_only_after_a_partial_packet_drains() {
    for spill in [Spill::Root, Spill::Lateral] {
        for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 4 }] {
            for cancel in [false, true] {
                let mut search = Search::new(Branch(0), Config { spill, ..config(3) });
                let spec = Spec {
                    root,
                    noise: Noise::Zero,
                    ..Spec::halving(128)
                };
                search.begin(spec.clone()).unwrap();
                let mut requests = Vec::new();
                search.step(16, &mut requests);
                search
                    .resolve(requests.pop().unwrap().token, reply())
                    .unwrap();
                let report = search.step(16, &mut requests);
                assert_eq!((report.placed, report.status), (2, Status::Waiting));
                assert_eq!((search.in_flight(), search.pending_requests()), (2, 2));
                assert_eq!(search.outcome().node_count(), 3);
                assert_eq!(search.outcome().visits(), (0, 2));
                assert_eq!(search.outcome().stop_reason(), None);
                let first = requests.pop().unwrap();
                search.resolve(first.token, reply()).unwrap();
                assert_eq!(search.step(16, &mut requests).status, Status::Waiting);
                assert_eq!(requests.len(), 1);
                let last = requests.pop().unwrap();
                if cancel {
                    search.cancel_request(last.token).unwrap();
                    assert_eq!(search.outcome().stop_reason(), Some(StopReason::NodeLimit));
                } else {
                    search.resolve(last.token, reply()).unwrap();
                }
                assert_eq!(
                    search.step(16, &mut requests).status,
                    Status::Finished(StopReason::NodeLimit)
                );
                assert!(requests.is_empty() && search.drained());
                let total = if cancel { 1 } else { 2 };
                assert_eq!(search.outcome().visits(), (total, total));
                assert_drained_graph(&search);
                let action = search.outcome().played_action().unwrap();
                search.advance(action).unwrap();
                assert_eq!(search.outcome().node_count(), 1);
                assert_eq!(search.resolve(last.token, reply()), Err(Error::StaleToken));
                search.begin(spec).unwrap();
                run(&mut search, 1, &mut Uniform);
                assert_eq!(search.outcome().visits(), (2, 2));
                assert_drained_graph(&search);
                assert_eq!(search.outcome().stop_reason(), Some(StopReason::NodeLimit));
            }
        }
    }
}

#[test]
fn existing_nodes_can_still_receive_cached_visits_when_full() {
    let mut s = Search::new(Branch(0), config(5));
    let spec = Spec {
        root: RootPolicy::Interior,
        ..Spec::halving(4)
    };
    s.begin(spec.clone()).unwrap();
    run(&mut s, 4, &mut Uniform);
    assert_eq!(s.outcome().stop_reason(), Some(StopReason::Budget));
    assert_eq!(s.outcome().node_count(), 5);
    for _ in 0..2 {
        s.begin(spec.clone()).unwrap();
        let mut requests = Vec::new();
        let report = s.step(4, &mut requests);
        assert_eq!(report.placed, 4);
        assert_eq!(report.status, Status::Finished(StopReason::Budget));
        assert!(requests.is_empty());
    }
    s.begin(Spec {
        budget: None,
        statistics: Statistics::Keep,
        ..spec
    })
    .unwrap();
    run(&mut s, 1, &mut Uniform);
    assert_eq!(s.outcome().stop_reason(), Some(StopReason::NodeLimit));
    assert_eq!(s.outcome().visits(), (4, 0));
    s.begin(Spec::halving(0)).unwrap();
    run(&mut s, 1, &mut Uniform);
    assert_eq!(s.outcome().stop_reason(), Some(StopReason::Budget));
}

#[derive(Clone)]
struct SharedEnd(bool);

impl Game for SharedEnd {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if !self.0 {
            out.extend(0..4);
        }
    }
    fn play(&mut self, _: u8) {
        self.0 = true;
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.0.then_some(ZeroSum(1.))
    }
    fn key(&self) -> Option<u128> {
        Some(u128::from(self.0))
    }
}

#[test]
fn a_new_link_to_a_stored_terminal_needs_no_capacity() {
    let mut s = Search::new(SharedEnd(false), config(2));
    s.begin(Spec::halving(32)).unwrap();
    run(&mut s, 8, &mut Uniform);
    assert_eq!(s.outcome().node_count(), 2);
    assert_eq!(s.outcome().visits(), (32, 32));
    assert!(s.outcome().actions().iter().all(|a| a.visits > 0));
    assert_eq!(s.outcome().stop_reason(), Some(StopReason::Budget));
    s.advance(0).unwrap();
    assert_eq!(s.outcome().node_count(), 1);
    assert_eq!(
        s.step(1, &mut Vec::new()).status,
        Status::Finished(StopReason::TerminalRoot)
    );
}

#[test]
fn a_full_tree_still_batches_cached_terminal_visits() {
    let mut s = Search::new(SharedEnd(false), config(2));
    s.begin(Spec::halving(4)).unwrap();
    driver::single(&mut s, &mut Uniform, 1, || false).unwrap();
    assert_eq!(s.outcome().node_count(), 2);

    // Restart on the stored graph and pause after the first packet.
    // Every action reaches the same terminal without allocating a slot.
    s.begin(Spec::halving(512)).unwrap();
    driver::single_until(&mut s, &mut Uniform, 4, |out| out.visits().1 > 0).unwrap();
    assert!((2..=4).contains(&s.outcome().visits().1));
    assert_eq!(s.outcome().node_count(), 2);
    assert_drained_graph(&s);
}

#[test]
fn zero_means_space_for_the_root_including_its_prediction() {
    for limit in [0, 1] {
        let mut s = Search::new(Branch(0), config(limit));
        s.begin(Spec::halving(128)).unwrap();
        driver::single(&mut s, &mut Uniform, 1, || false).unwrap();
        let out = s.outcome();
        assert_eq!(out.node_count(), 1);
        assert_eq!(out.evaluation(), Some(ZeroSum(0.)));
        assert_eq!(out.stop_reason(), Some(StopReason::NodeLimit));
        assert_eq!(out.visits(), (0, 0));
        assert!(s.drained());
    }
}

#[test]
fn chance_can_consume_the_last_slot_in_the_middle_of_a_visit() {
    for afterstates in [false, true] {
        let mut s = Search::new(
            Dice::new(3),
            Config {
                afterstates,
                ..config(2)
            },
        );
        s.begin(Spec {
            root: RootPolicy::Interior,
            exclude: vec![0, 3],
            ..Spec::halving(64)
        })
        .unwrap();
        run(&mut s, 1, &mut Uniform);
        assert_eq!(s.outcome().node_count(), 2);
        assert_eq!(s.outcome().stop_reason(), Some(StopReason::NodeLimit));
        let expected = u64::from(afterstates);
        assert_eq!(s.outcome().visits(), (expected, expected));
        assert!(s.drained());
    }
}

#[test]
fn drivers_honor_each_trees_own_limit() {
    for interior in [Interior::Tracking, Interior::Uct { c: 1. }] {
        let mut searches = [2, 7, 31, 60].map(|limit| {
            let mut s = Search::new(
                Othello::new(),
                Config {
                    interior,
                    ..config(limit)
                },
            );
            s.begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(512)
            })
            .unwrap();
            s
        });
        driver::lockstep_bounded(&mut searches, &mut Uniform, 12, 5, || false).unwrap();
        for (s, limit) in searches.iter().zip([2, 7, 31, 60]) {
            assert_eq!(s.outcome().stop_reason(), Some(StopReason::NodeLimit));
            assert_eq!(s.outcome().node_count(), limit);
            assert!(s.drained());
        }
        let mut s = Search::new(
            Branch(0),
            Config {
                interior,
                ..config(32)
            },
        );
        s.begin(Spec::halving(2048)).unwrap();
        driver::threaded(&mut s, &mut [Uniform, Uniform], 8, || false).unwrap();
        assert_eq!(s.outcome().node_count(), 32);
        assert_eq!(s.outcome().stop_reason(), Some(StopReason::NodeLimit));
        assert!(s.drained());
    }
}

#[test]
fn every_interrupted_prefix_keeps_consistent_graph_counts() {
    for limit in [1, 2, 3, 4, 7, 8, 17, 32, 95] {
        for spill in [Spill::Root, Spill::Lateral] {
            for k in [1, 8, 128] {
                for afterstates in [false, true] {
                    let config = Config {
                        spill,
                        afterstates,
                        variance: true,
                        ..config(limit)
                    };
                    let mut s = Search::new(Dice::new(5), config);
                    for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Reset] {
                        s.begin(Spec {
                            statistics,
                            ..Spec::halving(256)
                        })
                        .unwrap();
                        run(&mut s, k, &mut Uniform);
                        assert!(s.drained());
                        assert!(s.outcome().node_count() <= limit as usize);
                        let reason = s.outcome().stop_reason().unwrap();
                        assert!(matches!(reason, StopReason::NodeLimit | StopReason::Budget));
                        if reason == StopReason::NodeLimit {
                            assert_eq!(s.outcome().node_count(), limit as usize);
                        }
                        assert_drained_graph(&s);
                    }
                }
            }
        }
    }
}
