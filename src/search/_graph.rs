//! Tests of transpositions, reuse across moves, statistics resets, and cancellation.

use super::_tests::run;
use super::*;
use crate::_testing::othello::Othello;
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Hashed, Tree, Uniform};
use crate::driver::{Evaluated, Evaluator};
use crate::game::ZeroSum;

/// Counts the states it evaluates.
struct Counting<E> {
    inner: E,
    calls: usize,
}

impl<G: Game<Utility = ZeroSum>, E: Evaluator<G>> Evaluator<G> for Counting<E> {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, ZeroSum>>) {
        self.calls += batch.len();
        self.inner.evaluate(batch, out);
    }
}

/// Reconstructs the expected means using the evaluation and the cached child values. A decision weights them by visits and a chance node by outcome probabilities.
pub(super) fn assert_sums_match_caches<G: Game<Utility = ZeroSum>>(search: &Search<G>) {
    assert_eq!(search.total_new, search.root_new.iter().sum::<u64>());
    let store = &search.store;
    for (n, node) in store.nodes.iter().enumerate() {
        if node.kind == Kind::Chance {
            let (mut weighted, mut mass, mut visits) = (0.0, 0.0, 0);
            for i in store.touched(n as u32) {
                let v = store.stats.visits[i];
                let child = store.stats.child[i];
                let p = store.probability(n as u32, store.stats.edge[i]);
                let q = if v == 0 {
                    // Exact outcomes keep their probability after a reset. Reconstruct the edge return independently, including a zero discount.
                    let (reward, discount) = store.reward(i);
                    if !store.bounded() || child == NONE || (discount != 0.0 && !store.exact(child))
                    {
                        continue;
                    }
                    reward.0 + discount * store.value(child).0
                } else {
                    store.stats.q[i].0
                };
                weighted += p * q;
                mass += p;
                visits += v;
            }
            let own = u64::from(node.afterstate);
            let base = if node.afterstate { node.eval.0 } else { 0.0 };
            let sum = if visits > 0 {
                base + visits as f64 * weighted / mass
            } else {
                base
            };
            assert_eq!(node.count, own + visits, "chance node {n}");
            let expected = sum / (own + visits).max(1) as f64;
            assert!(
                (node.mean.0 - expected).abs() < 1e-9,
                "chance node {n} of {} has {}, expected {expected} from {visits} visits and mass {mass}",
                std::any::type_name::<G>(),
                node.mean.0
            );
            continue;
        }
        if node.kind != Kind::Decision {
            continue;
        }
        let mut sum = node.eval.0;
        let mut count = 1;
        for i in store.touched(n as u32) {
            let visits = store.stats.visits[i];
            sum += visits as f64 * store.stats.q[i].0;
            count += visits;
        }
        assert_eq!(node.count, count, "node {n}");
        assert_eq!(node.mean.0, sum * (1. / count as f64), "node {n}");
    }
}

/// The number of parents of each node.
fn in_degrees<G: Game>(search: &Search<G>) -> Vec<u32> {
    let store = &search.store;
    let mut degree = vec![0; store.nodes.len()];
    for n in 0..store.nodes.len() {
        for i in store.touched(n as u32) {
            let c = store.stats.child[i];
            if c != NONE {
                degree[c as usize] += 1;
            }
        }
    }
    degree
}

#[test]
fn transpositions_share_nodes_and_keep_sums_consistent() {
    for k in [1, 8] {
        let mut graph = Search::new(
            Othello::new(),
            Config {
                seed: 1,
                ..Config::default()
            },
        );
        graph
            .begin(Spec {
                root: RootPolicy::Interior,
                ..Spec::halving(3000)
            })
            .unwrap();
        run(&mut graph, k, &mut Hashed);
        let mut tree = Search::new(
            Tree(Othello::new()),
            Config {
                seed: 1,
                ..Config::default()
            },
        );
        tree.begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(3000)
        })
        .unwrap();
        run(&mut tree, k, &mut Hashed);
        assert!(
            in_degrees(&graph).iter().any(|&d| d >= 2),
            "k {k}: no transposition found"
        );
        assert!(graph.store.nodes.len() < tree.store.nodes.len(), "k {k}");
        assert_sums_match_caches(&graph);
        assert_eq!(
            graph
                .outcome()
                .actions()
                .iter()
                .map(|a| a.visits)
                .sum::<u32>(),
            3000
        );
    }
}

/// Checks the invariants of a drained graph: no visit in flight, no edge that sent more visits to its decision child than the child has, and sums that match the caches.
pub(super) fn assert_drained_graph<G: Game<Utility = ZeroSum>>(search: &Search<G>) {
    let store = &search.store;
    assert_eq!(search.in_flight(), 0);
    for n in 0..store.nodes.len() as u32 {
        for i in store.touched(n) {
            assert_eq!(store.stats.flight[i], 0, "edge {i} of node {n}");
            let child = store.stats.child[i];
            if child != NONE
                && matches!(
                    store.nodes[child as usize].kind,
                    Kind::Decision | Kind::Chance
                )
            {
                let sent = store.stats.visits[i] - store.path_visits(n, store.stats.edge[i]);
                if !store.nodes[child as usize].shared {
                    assert_eq!(
                        sent,
                        store.visits_in_search(child),
                        "sole incoming edge {i} of {n}"
                    );
                }
                assert!(
                    sent <= store.visits_in_search(child),
                    "edge {i} of node {n}: {sent} visits sent, child {}",
                    store.visits_in_search(child)
                );
            }
        }
    }
    assert_sums_match_caches(search);
}

#[test]
fn packets_keep_edges_within_their_children_across_resets_and_moves() {
    for k in [4, 16, 64] {
        let mut search = Search::new(Othello::new(), Config::default());
        for ply in 0..6 {
            let statistics = if ply % 2 == 0 {
                Statistics::Reset
            } else {
                Statistics::Keep
            };
            search
                .begin(Spec {
                    root: RootPolicy::Interior,
                    statistics,
                    ..Spec::halving(1500)
                })
                .unwrap();
            run(&mut search, k, &mut Hashed);
            assert_drained_graph(&search);
            let action = search.outcome().played_action().unwrap();
            search.advance(action).unwrap();
        }
    }
}

/// A diamond: the root leads through two states to one shared state, whose two children end the game a move later. Keys make the shared state one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Diamond(pub(super) u8);

impl Game for Diamond {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> crate::game::Player {
        match self.0 {
            0 | 3 | 6 => 0,
            _ => 1,
        }
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self.0 {
            0 | 3 => out.extend([0, 1]),
            1 | 2 | 4 | 5 => out.push(0),
            _ => {}
        }
    }

    fn play(&mut self, action: u8) {
        self.0 = match self.0 {
            0 => 1 + action,
            1 | 2 => 3,
            3 => 4 + action,
            _ => 6,
        };
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 == 6).then_some(ZeroSum(0.0))
    }

    fn key(&self) -> Option<u128> {
        Some(u128::from(self.0))
    }
}

mod catch_up;

#[test]
fn graph_search_values_tictactoe_as_a_draw() {
    let mut search = Search::new(TicTacToe::default(), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(20_000)
        })
        .unwrap();
    run(&mut search, 4, &mut Uniform);
    assert!(
        search.outcome().value().0.abs() < 0.25,
        "value {}",
        search.outcome().value().0
    );
    assert!(in_degrees(&search).iter().any(|&d| d >= 2));
}

#[test]
fn advance_keeps_the_subtree_and_its_statistics() {
    let mut search = Search::new(Othello::new(), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(800)
        })
        .unwrap();
    run(&mut search, 4, &mut Hashed);
    let action = search.outcome().played_action().unwrap();
    let kept: u32 = search
        .outcome()
        .actions()
        .iter()
        .find(|a| a.action == action)
        .unwrap()
        .visits;
    search.advance(action).unwrap();
    let inherited: u32 = search.outcome().actions().iter().map(|a| a.visits).sum();
    // The new root had one evaluation and the rest of the edge visits below it.
    assert_eq!(inherited + 1, kept);
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            statistics: Statistics::Keep,
            ..Spec::halving(200)
        })
        .unwrap();
    run(&mut search, 4, &mut Hashed);
    let total: u32 = search.outcome().actions().iter().map(|a| a.visits).sum();
    assert_eq!(total, inherited + 200);
    assert_eq!(
        search
            .outcome()
            .actions()
            .iter()
            .map(|a| a.new_visits)
            .sum::<u32>(),
        200
    );
    assert_sums_match_caches(&search);
}

#[test]
fn a_reset_reuses_evaluations_but_not_visits() {
    let mut search = Search::new(Othello::new(), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(600)
        })
        .unwrap();
    let mut first = Counting {
        inner: Hashed,
        calls: 0,
    };
    run(&mut search, 1, &mut first);
    let action = search.outcome().played_action().unwrap();
    search.advance(action).unwrap();
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(300)
        })
        .unwrap();
    let mut reused = Counting {
        inner: Hashed,
        calls: 0,
    };
    run(&mut search, 1, &mut reused);
    assert_eq!(
        search
            .outcome()
            .actions()
            .iter()
            .map(|a| a.visits)
            .sum::<u32>(),
        300
    );
    let mut fresh_search = Search::new(*search.root_state(), Config::default());
    fresh_search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(300)
        })
        .unwrap();
    let mut fresh = Counting {
        inner: Hashed,
        calls: 0,
    };
    run(&mut fresh_search, 1, &mut fresh);
    assert_eq!(search.noise, fresh_search.noise);
    assert_eq!(search.outcome().actions(), fresh_search.outcome().actions());
    assert!(
        reused.calls < fresh.calls,
        "{} evaluations after reuse, {} fresh",
        reused.calls,
        fresh.calls
    );
    assert_sums_match_caches(&search);
}

#[test]
fn cancel_drains_the_search_and_rejects_late_results() {
    let mut search = Search::new(Othello::new(), Config::default());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(200)
        })
        .unwrap();
    run_steps(&mut search, 30);
    let mut requests = Vec::new();
    search.step(8, &mut requests);
    assert!(search.in_flight() > 0);
    assert_eq!(search.advance(43), Err(Error::NotDrained));
    search.cancel();
    assert_eq!(search.in_flight(), 0);
    let mut out = Vec::new();
    let batch: Vec<&Othello> = requests.iter().map(|r| &r.state).collect();
    Hashed.evaluate(&batch, &mut out);
    for (r, e) in requests.iter().zip(&out) {
        assert_eq!(
            search.resolve(
                r.token,
                Evaluation {
                    value: e.value,
                    actions: &e.actions,
                    priors: &e.priors
                }
            ),
            Err(Error::StaleToken)
        );
    }
    // The cancelled nodes are requested again, and the search still spends its budget.
    run(&mut search, 8, &mut Hashed);
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
    assert_eq!(
        search
            .outcome()
            .actions()
            .iter()
            .map(|a| a.new_visits)
            .sum::<u32>(),
        200
    );
    assert_eq!(search.advance(0), Err(Error::UnknownAction));
    let action = search.outcome().played_action().unwrap();
    assert_eq!(search.advance(action), Ok(()));
}

/// Runs `n` steps of one visit with immediate resolution.
fn run_steps(search: &mut Search<Othello>, n: usize) {
    for _ in 0..n {
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        let batch: Vec<&Othello> = requests.iter().map(|r| &r.state).collect();
        let mut out = Vec::new();
        Hashed.evaluate(&batch, &mut out);
        for (r, e) in requests.iter().zip(&out) {
            search.resolve(r.token, e.as_evaluation()).unwrap();
        }
    }
}

#[test]
fn extend_counts_kept_visits_toward_the_budget() {
    let spec = |budget, root, statistics| Spec {
        root,
        statistics,
        ..Spec::halving(budget)
    };
    let below = |s: &Search<Tree<Othello>>| s.store.visits_in_search(s.root).saturating_sub(1);
    let mut search = Search::new(Tree(Othello::new()), Config::default());
    search
        .begin(spec(800, RootPolicy::Interior, Statistics::Reset))
        .unwrap();
    run(&mut search, 4, &mut Hashed);
    let action = search.outcome().played_action().unwrap();
    search.advance(action).unwrap();
    let kept = below(&search);
    assert!(kept > 0 && kept < 800, "{kept} visits kept");
    search
        .begin(spec(800, RootPolicy::Interior, Statistics::Extend))
        .unwrap();
    run(&mut search, 4, &mut Hashed);
    assert_eq!(below(&search), 800);
    let new: u32 = search
        .outcome()
        .actions()
        .iter()
        .map(|a| a.new_visits)
        .sum();
    assert_eq!(u64::from(new), 800 - kept);
    // A budget that the kept visits already cover adds nothing and still plays, under either root.
    for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 16 }] {
        search.begin(spec(500, root, Statistics::Extend)).unwrap();
        run(&mut search, 4, &mut Hashed);
        assert_eq!(below(&search), 800);
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Budget));
        assert!(search.outcome().played_action().is_some());
    }
}
