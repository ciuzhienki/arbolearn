//! Completion order may change the search. Ownership, stopping, and budgeting stay unchanged.

use super::{Othello, Tree, Uniform, assert_values_follow_their_definition};
use crate::driver::{Evaluated, Evaluator, single, threaded, threaded_ready};
use crate::game::ZeroSum;
use crate::search::_graph::assert_drained_graph;
use crate::search::{Config, Error, RootPolicy, Search, Spec, Spill, StopReason};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

type Board = Tree<Othello>;

fn started(budget: u32, root: RootPolicy, cap: Option<u32>) -> Search<Board> {
    let mut s = Search::new(
        Tree(Othello::new()),
        Config {
            spill: Spill::Lateral,
            node_limit: cap,
            ..Config::default()
        },
    );
    s.begin(Spec {
        root,
        ..Spec::halving(budget)
    })
    .unwrap();
    let mut turns = 0;
    single(&mut s, &mut Uniform, 1, || {
        turns += 1;
        turns > 1
    })
    .unwrap();
    assert!(s.drained());
    assert_eq!(s.outcome().visits(), (0, 0));
    s
}

enum Gate {
    Wait(Receiver<()>),
    Notify(Sender<()>, usize),
}

impl Evaluator<Board> for Gate {
    fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        match self {
            Gate::Wait(rx) => rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            Gate::Notify(tx, calls) => {
                *calls += 1;
                if *calls == 2 {
                    tx.send(()).unwrap();
                }
            }
        }
        Uniform.evaluate(batch, out);
    }
}

#[test]
fn a_second_fast_batch_can_finish_before_the_first_slow_batch() {
    let mut s = started(512, RootPolicy::Interior, None);
    let (tx, rx) = channel();
    let mut workers = [Gate::Wait(rx), Gate::Notify(tx, 0)];
    let mut polls = 0;
    threaded_ready(&mut s, &mut workers, 1, || {
        polls += 1;
        polls > 2
    })
    .unwrap();
    assert_eq!(s.outcome().visits(), (3, 3));
    assert_eq!(s.outcome().stop_reason(), None);
    assert!(s.drained());
    assert_drained_graph(&s);
    assert_values_follow_their_definition(&s);
}

#[test]
fn a_single_ready_evaluator_reproduces_the_single_driver() {
    for root in [RootPolicy::Halving { candidates: 4 }, RootPolicy::Interior] {
        for k in [0, 1, 4, 64] {
            let mut s = started(320, root, None);
            let mut reference = s.clone();
            single(&mut reference, &mut Uniform, k, || false).unwrap();
            threaded_ready(&mut s, &mut [Uniform], k, || false).unwrap();
            assert_eq!(s.outcome().actions(), reference.outcome().actions());
            assert_eq!(s.outcome().stop_reason(), Some(StopReason::Budget));
            assert_drained_graph(&s);
        }
    }
}

#[test]
fn a_ready_search_drains_at_the_node_limit_or_phase_barrier() {
    for cap in [None, Some(1), Some(8), Some(99)] {
        for root in [RootPolicy::Halving { candidates: 4 }, RootPolicy::Interior] {
            for k in [1, 4, 16] {
                let mut s = started(512, root, cap);
                threaded_ready(&mut s, &mut [Uniform, Uniform, Uniform], k, || false).unwrap();
                let reason = cap.map_or(StopReason::Budget, |_| StopReason::NodeLimit);
                assert_eq!(s.outcome().stop_reason(), Some(reason));
                assert_eq!(s.outcome().node_count(), cap.unwrap_or(513) as usize);
                assert_eq!(s.outcome().visits().0 + 1, s.outcome().node_count() as u64);
                assert!(s.drained());
                assert_drained_graph(&s);
                assert_values_follow_their_definition(&s);
            }
        }
    }
}

#[test]
fn a_ready_search_checks_ownership_before_dispatch() {
    let mut s = started(256, RootPolicy::Interior, None);
    let mut empty: [Uniform; 0] = [];
    assert_eq!(
        threaded_ready(&mut s, &mut empty, 4, || false),
        Err(Error::EvaluationCount)
    );
    let mut jobs = Vec::new();
    s.step(1, &mut jobs);
    assert_eq!(
        threaded_ready(&mut s, &mut [Uniform], 4, || false),
        Err(Error::NotDrained)
    );
    s.cancel_request(jobs[0].token).unwrap();
    threaded_ready(&mut s, &mut [Uniform, Uniform], 4, || true).unwrap();
    assert_eq!(s.outcome().visits(), (0, 0));
    assert_drained_graph(&s);
}

struct Delayed {
    micros: u64,
    calls: usize,
    rows: usize,
}

impl Evaluator<Board> for Delayed {
    fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        self.calls += 1;
        self.rows += batch.len();
        std::thread::sleep(Duration::from_micros(self.micros));
        Uniform.evaluate(batch, out);
    }
}

#[test]
#[ignore = "paired comparison of two evaluators with different delays"]
fn compare_threaded_completion_orders() {
    for delays in [[1000, 1000], [3000, 250]] {
        for trial in 0..=8 {
            for ready in [trial % 2 == 0, trial % 2 != 0] {
                let mut s = started(512, RootPolicy::Interior, None);
                let mut workers = delays.map(|micros| Delayed {
                    micros,
                    calls: 0,
                    rows: 0,
                });
                let start = Instant::now();
                if ready {
                    threaded_ready(&mut s, &mut workers, 4, || false).unwrap();
                } else {
                    threaded(&mut s, &mut workers, 4, || false).unwrap();
                }
                let elapsed = start.elapsed().as_micros();
                assert_eq!(s.outcome().visits(), (512, 512));
                assert_eq!(workers.iter().map(|w| w.rows).sum::<usize>(), 512);
                assert_drained_graph(&s);
                println!(
                    "delay {delays:?} trial {trial} ready {ready} us {elapsed} rows {:?} calls {:?}",
                    workers.each_ref().map(|w| w.rows),
                    workers.each_ref().map(|w| w.calls)
                );
            }
        }
    }
}
