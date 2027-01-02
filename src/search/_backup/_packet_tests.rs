//! Replay wide packets of immediate results, with and without transpositions.

mod _batch_tests;

use crate::_testing::Uniform;
use crate::game::{Game, ZeroSum};
use crate::search::_graph::assert_drained_graph;
use crate::search::_tests::run;
use crate::search::{Config, RootPolicy, Search, Spec, Status, StopReason};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    Terminal,
    Chance,
    Cached,
    Shared,
}

#[derive(Clone)]
struct Fan {
    layer: Layer,
    width: u16,
    selected: Option<u16>,
    done: bool,
}

impl Game for Fan {
    type Action = u16;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u16>) {
        if self.selected.is_none() {
            out.extend(0..self.width);
        } else if !self.done {
            out.push(0);
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(u16, f64)>) -> bool {
        if self.layer == Layer::Chance && self.selected.is_none() {
            let p = 1.0 / f64::from(self.width);
            out.extend((0..self.width).map(|a| (a, p)));
            return true;
        }
        false
    }

    fn play(&mut self, action: u16) {
        self.done =
            self.selected.is_some() || matches!(self.layer, Layer::Terminal | Layer::Chance);
        self.selected.get_or_insert(if self.layer == Layer::Shared {
            action / 4
        } else {
            action
        });
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.done
            .then(|| ZeroSum(f64::from(self.selected.unwrap()) / f64::from(self.width)))
    }

    fn key(&self) -> Option<u128> {
        (self.layer == Layer::Shared).then(|| match self.selected {
            None => 0,
            Some(id) => 1 + 2 * u128::from(id) + u128::from(self.done),
        })
    }
}

fn packet(width: u16) -> Spec<u16> {
    Spec {
        root: RootPolicy::Interior,
        ..Spec::halving(u32::from(width))
    }
}

fn prepare(layer: Layer, width: u16, variance: bool) -> Search<Fan> {
    let root = Fan {
        layer,
        width,
        selected: None,
        done: false,
    };
    let mut search = Search::new(
        root,
        Config {
            variance,
            ..Config::default()
        },
    );
    search.begin(packet(width)).unwrap();
    run(&mut search, u32::from(width), &mut Uniform);
    assert_drained_graph(&search);
    search
}

fn replay(search: &mut Search<Fan>, width: u16) {
    search.begin(packet(width)).unwrap();
    let mut requests = Vec::new();
    let report = search.step(u32::from(width), &mut requests);
    assert!(requests.is_empty());
    assert_eq!(report.status, Status::Finished(StopReason::Budget));
    assert_eq!(report.placed, u32::from(width));
}

#[test]
fn one_visit_per_edge_after_reset_including_shared_children() {
    for width in [4, 32, 36, 128] {
        for layer in [Layer::Terminal, Layer::Chance, Layer::Cached, Layer::Shared] {
            for variance in [false, true] {
                let mut search = prepare(layer, width, variance);
                let before = search.outcome().value();
                for _ in 0..2 {
                    replay(&mut search, width);
                    assert_drained_graph(&search);
                    let out = search.outcome();
                    assert_eq!(out.value(), before);
                    assert_eq!(out.spread(0).is_some(), variance);
                    assert!(out.root_node().edges().all(|e| e.visits == 1));
                    search.release_scratch();
                }
            }
        }
    }
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn cost_of_immediate_packets() {
    use std::hint::black_box;
    use std::time::Instant;

    for layer in [Layer::Terminal, Layer::Chance, Layer::Cached, Layer::Shared] {
        for (width, repeats) in [(16, 1024), (128, 128), (1024, 6), (4096, 1)] {
            let mut search = prepare(layer, width, false);
            replay(&mut search, width);
            let start = Instant::now();
            for _ in 0..repeats {
                replay(black_box(&mut search), width);
            }
            let elapsed = start.elapsed().as_nanos() / repeats;
            assert_drained_graph(&search);
            let out = search.outcome();
            let sum: u64 = out.root_node().edges().map(|e| e.visits).sum();
            println!(
                "immediate {layer:?} width={width} visits={sum} nodes={} value={:x} ns={elapsed}",
                out.node_count(),
                out.value().0.to_bits()
            );
        }
    }
}
