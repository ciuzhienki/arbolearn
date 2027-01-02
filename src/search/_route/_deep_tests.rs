//! Finite paths can contain many transitions before a single request or backup.

use crate::game::{Game, ZeroSum};
use crate::search::{Config, Evaluation, Search, Spec, Spill, Status, StopReason};

#[derive(Clone)]
struct Chain {
    depth: u32,
    evaluate_leaf: bool,
}

impl Game for Chain {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.outcome().is_none() {
            out.push(0);
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.depth == 0 {
            return false;
        }
        out.push((0, 1.0));
        true
    }

    fn play(&mut self, _: u8) {
        if self.depth == 0 {
            self.evaluate_leaf = false;
        } else {
            self.depth -= 1;
        }
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.depth == 0 && !self.evaluate_leaf).then_some(ZeroSum(0.75))
    }
}

#[test]
fn a_long_chance_chain_uses_no_recursive_descent() {
    let depth = 16_384;
    for (k, force_packet) in [(1, false), (1, true), (32, false)] {
        let mut search = Search::new(
            Chain {
                depth,
                evaluate_leaf: false,
            },
            Config::default(),
        );
        if force_packet {
            search.probe = crate::search::_experiments::Probe::Packet;
        }
        search.begin(Spec::halving(k)).unwrap();
        let mut requests = Vec::new();
        let report = search.step(k, &mut requests);
        assert_eq!(report.placed, k);
        assert_eq!(search.buffers.packet.is_none(), k == 1 && !force_packet);
        assert_eq!(report.status, Status::Finished(StopReason::Budget));
        assert!(requests.is_empty());
        assert!(search.drained());
        let outcome = search.outcome();
        assert_eq!(outcome.node_count(), depth as usize + 1);
        assert_eq!(outcome.visits(), (u64::from(k), u64::from(k)));
        assert_eq!(outcome.value(), ZeroSum(0.75));
    }
}

fn verify_path(search: &Search<Chain>, depth: u32, pending: bool, flight: u64, visits: u64) {
    assert!(search.buffers.packet.as_ref().unwrap().idle());
    let mut node = search.outcome().root_node();
    for _ in 0..depth {
        let edge = node.edges().next().unwrap();
        assert_eq!(edge.in_flight(), flight);
        assert_eq!(edge.visits, visits);
        node = edge.child.unwrap();
    }
    assert_eq!(node.pending(), pending);
}

#[test]
fn cancelling_a_deep_request_releases_and_retries_every_edge() {
    let depth = 4096;
    for spill in [Spill::Root, Spill::Lateral] {
        let mut search = Search::new(
            Chain {
                depth,
                evaluate_leaf: true,
            },
            Config {
                spill,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(20)).unwrap();
        let mut requests = Vec::new();
        for k in [20, 7] {
            let report = search.step(k, &mut requests);
            assert_eq!(report.placed, 1);
            assert_eq!(requests.len(), 1);
            let leaf = requests.pop().unwrap();
            assert_eq!(leaf.state.depth, 0);
            let flight = if spill == Spill::Root {
                u64::from(k)
            } else {
                1
            };
            verify_path(&search, depth, true, flight, 0);
            if k == 20 {
                search.cancel_request(leaf.token).unwrap();
                verify_path(&search, depth, false, 0, 0);
            } else {
                search
                    .resolve(
                        leaf.token,
                        Evaluation {
                            value: ZeroSum(0.5),
                            actions: &[0],
                            priors: &[1.0],
                        },
                    )
                    .unwrap();
                verify_path(&search, depth, false, 0, 1);
                assert_eq!(search.outcome().value(), ZeroSum(0.5));
            }
        }
        assert!(search.drained());
        assert_eq!(search.outcome().node_count(), depth as usize + 1);
    }
}

#[test]
fn a_node_limit_unwinds_the_whole_packet_without_spending_visits() {
    let mut search = Search::new(
        Chain {
            depth: 8192,
            evaluate_leaf: false,
        },
        Config {
            node_limit: Some(4096),
            ..Config::default()
        },
    );
    search.begin(Spec::halving(33)).unwrap();
    let mut requests = Vec::new();
    let report = search.step(33, &mut requests);
    assert_eq!(report.placed, 0);
    assert_eq!(report.status, Status::Finished(StopReason::NodeLimit));
    assert!(requests.is_empty());
    assert_eq!(search.outcome().node_count(), 4096);
    verify_path(&search, 4095, false, 0, 0);
}

/// Copy and immediately drop a snapshot. Build each source only once, outside the timing loop.
#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn cost_of_search_snapshot() {
    use crate::_testing::Uniform;
    use crate::_testing::othello::Othello;
    use crate::search::_throughput::Wide;
    use std::hint::black_box;
    use std::time::Instant;

    fn measure<G: Game>(name: &str, search: &Search<G>, copies: u32) {
        drop(black_box((*search).clone()));
        let start = Instant::now();
        for _ in 0..copies {
            drop(black_box((*search).clone()));
        }
        let ns = start.elapsed().as_nanos() / u128::from(copies);
        println!(
            "snapshot {name} nodes={} requests={} ns={ns}",
            search.outcome().node_count(),
            search.pending_requests()
        );
    }

    for (depth, evaluate_leaf, name) in [(4096, true, "pending"), (16_384, false, "terminal")] {
        let mut search = Search::new(
            Chain {
                depth,
                evaluate_leaf,
            },
            Config::default(),
        );
        search.begin(Spec::halving(32)).unwrap();
        let mut requests = Vec::new();
        let report = search.step(32, &mut requests);
        assert_eq!(report.placed, if evaluate_leaf { 1 } else { 32 });
        measure(name, &search, 96);
    }
    let mut search = Search::new(Othello::new(), Config::default());
    search.begin(Spec::halving(512)).unwrap();
    crate::driver::single(&mut search, &mut Uniform, 16, || false).unwrap();
    measure("othello", &search, 1024);

    let mut wide = Search::new(Wide(None), Config::default());
    wide.begin(Spec::adaptive(1024)).unwrap();
    crate::driver::single(&mut wide, &mut Uniform, 128, || false).unwrap();
    measure("wide", &wide, 1024);
}

#[test]
fn a_snapshot_keeps_the_graph_and_pending_path_without_a_stack_of_frames() {
    let depth = 4096;
    for evaluate_leaf in [true, false] {
        let mut original = Search::new(
            Chain {
                depth,
                evaluate_leaf,
            },
            Config::default(),
        );
        original.begin(Spec::halving(32)).unwrap();
        let mut requests = Vec::new();
        original.step(32, &mut requests);
        assert!(original.buffers.packet.is_some());
        let mut copy = original.clone();
        assert!(copy.buffers.packet.is_none());
        assert!(copy.buffers.immediate.is_empty());
        assert_eq!(copy.buffers.stack.capacity(), 0);
        original.release_scratch();
        for search in [&mut copy, &mut original] {
            assert!(search.buffers.packet.is_none());
            assert_eq!(search.outcome().node_count(), depth as usize + 1);
            if let Some(leaf) = requests.first() {
                assert_eq!(search.in_flight(), 1);
                search.cancel_request(leaf.token).unwrap();
                let mut next = Vec::new();
                assert_eq!(search.step(32, &mut next).placed, 1);
                assert_ne!(next[0].token, leaf.token);
                verify_path(search, depth, true, 32, 0);
            } else {
                assert_eq!(search.outcome().value(), ZeroSum(0.75));
                assert_eq!(search.outcome().visits(), (32, 32));
            }
        }
    }
}
