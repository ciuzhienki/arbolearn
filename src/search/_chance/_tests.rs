//! Tests of chance nodes on a dice game with exact expectimax values.

mod _afterstates;

use crate::_testing::dice::{Dice, HOLD, PUSH, RISKY, SAFE, face};
use crate::_testing::{Bounded, Inner, Tree, Uniform};
use crate::driver::single;
use crate::game::ZeroSum;
use crate::search::_graph::assert_drained_graph;
use crate::search::_tests::run;
use crate::search::*;

/// The second player to move on the last ply, three points behind: holding and the safe die lose, a push is worth two thirds to the first player, and the risky die 0.3.
fn last_ply() -> Dice {
    Dice {
        scores: [3, 0],
        plies: 1,
        rounds: 1,
        rolling: None,
    }
}

fn interior(budget: u32) -> Spec<u8> {
    Spec {
        root: RootPolicy::Interior,
        ..Spec::halving(budget)
    }
}

#[test]
fn tiny_untouched_tail_keeps_all_outcomes_after_a_path_exclusion() {
    for p in [2_f64.powi(-60), f64::from_bits(1)] {
        let mut search = Search::new(last_ply(), Config::default());
        let mut outcomes = vec![(0, 1.), (1, 4. * p)];
        outcomes.extend((2..9).map(|i| (i, p)));
        let node = search.store.push_chance(&outcomes, false);
        let first = search.store.touch(node, 1).unwrap();
        search.store.stats.visits[first] = 1;
        search.store.node_mut(node).unwrap().count = 1;

        // Without outcome 0, the visited outcome has 4/11 of the mass.
        // Counting just one reachable untouched outcome would give it 4/5.
        let mut units = Vec::new();
        search.allocate_chance(node, false, 1, &[0], &mut units);
        assert_eq!(units, [(2, 1)]);
        search.allocate_chance(node, false, 1, &[], &mut units);
        assert_eq!(units, [(0, 1)]);
    }
}

/// The improved policy and the values of the root actions, by action.
fn action_values<G: Game<Action = u8, Utility = ZeroSum>>(search: &Search<G>) -> Vec<(u8, f64)> {
    let mut out: Vec<(u8, f64)> = search
        .outcome()
        .actions()
        .iter()
        .filter_map(|a| a.value.map(|v| (a.action, v.0)))
        .collect();
    out.sort_by_key(|a| a.0);
    out
}

/// Searches `root`, the last ply of [`last_ply`] with or without its key, and checks that every root action has its exact expected value.
fn check_exact_expectations<G: Game<Action = u8, Utility = ZeroSum>>(root: G, k: u32) {
    let mut search = Search::new(root, Config::default());
    // Sequential halving gives each of the four actions eight visits in its first phase, which reach every outcome of its die.
    search.begin(Spec::halving(64)).unwrap();
    run(&mut search, k, &mut Uniform);
    let values = action_values(&search);
    let expected = [(HOLD, 1.0), (SAFE, 1.0), (RISKY, 0.3), (PUSH, 2.0 / 3.0)];
    assert_eq!(values.len(), 4, "k {k}");
    for ((a, v), (b, w)) in values.iter().zip(expected) {
        assert_eq!(*a, b);
        assert!((v - w).abs() < 1e-12, "k {k}, action {a}: {v} vs {w}");
    }
    assert_eq!(search.outcome().played_action(), Some(RISKY));
    assert_drained_graph(&search);
}

/// The last ply has no evaluation below the root, only chance nodes and terminals, so the standardized transform sees no noise and must trust the exact expectations that it gathers.
#[test]
fn the_standardized_transform_plays_the_best_expectation() {
    for k in [1, 4] {
        let config = Config {
            transform: Transform::Standardized,
            ..Config::default()
        };
        let mut search = Search::new(last_ply(), config);
        search
            .begin(Spec {
                noise: Noise::Zero,
                ..Spec::halving(64)
            })
            .unwrap();
        run(&mut search, k, &mut Uniform);
        assert_eq!(search.outcome().played_action(), Some(RISKY), "k {k}");
    }
}

#[test]
fn chance_values_become_exact_once_every_outcome_is_visited() {
    for k in [1, 4] {
        check_exact_expectations(last_ply(), k);
        check_exact_expectations(Tree(last_ply()), k);
    }
}

#[test]
fn a_pending_afterstate_already_belongs_to_nature() {
    let root = Dice {
        rolling: Some(RISKY),
        ..last_ply()
    };
    let mut search = Search::new(
        root,
        Config {
            afterstates: true,
            ..Config::default()
        },
    );
    search.begin(Spec::halving(10)).unwrap();
    for _ in 0..2 {
        search.step(1, &mut Vec::new());
        let outcome = search.outcome();
        assert_eq!(outcome.played_action(), None);
        assert!(outcome.principal_variation().is_empty());
        assert_eq!(
            outcome.improved_policy(),
            [(face(0), 0.5), (face(3), 0.3), (face(5), 0.2)]
        );
        search.cancel();
    }
}

/// A deterministic event. No state in this game has a player to move.
#[derive(Clone)]
struct Certain(bool);

impl Game for Certain {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        panic!("only decision nodes have a player")
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if !self.0 {
            out.push(0);
        }
    }

    fn play(&mut self, _: u8) {
        self.0 = true;
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if !self.0 {
            out.push((0, 1.0));
        }
        !self.0
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.0.then_some(ZeroSum(0.75))
    }
}

#[test]
fn a_single_outcome_still_needs_a_value() {
    for afterstates in [false, true] {
        let config = Config {
            afterstates,
            ..Config::default()
        };
        let mut search = Search::new(Bounded(Certain(false)), config);
        search.begin(Spec::halving(8)).unwrap();
        run(&mut search, 2, &mut Uniform);
        assert_eq!(search.outcome().value(), ZeroSum(0.75));
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));
        assert_eq!(search.outcome().actions()[0].value, Some(ZeroSum(0.75)));
        search.advance(0).unwrap();
        assert!(search.outcome().actions().is_empty());
        assert_eq!(search.outcome().value(), ZeroSum(0.75));
        assert!(
            Search::new(Certain(true), config)
                .outcome()
                .actions()
                .is_empty()
        );
    }
}

#[test]
fn an_open_ended_chance_search_counts_more_than_one_maximum_packet() {
    let mut root = last_ply();
    root.play(RISKY);
    for afterstates in [false, true] {
        let mut search = Search::new(
            root,
            Config {
                afterstates,
                variance: true,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                budget: None,
                ..interior(0)
            })
            .unwrap();
        let mut requests = Vec::new();
        if afterstates {
            search.step(1, &mut requests);
            search
                .resolve(
                    requests.pop().unwrap().token,
                    Evaluation {
                        value: ZeroSum(0.0),
                        actions: &[],
                        priors: &[],
                    },
                )
                .unwrap();
        }
        for _ in 0..3 {
            let report = search.step(u32::MAX, &mut requests);
            assert_eq!(report.placed, u32::MAX);
            assert_eq!(report.status, Status::Running);
            assert!(requests.is_empty());
        }
        let outcome = search.outcome();
        let total = 3 * u64::from(u32::MAX);
        let (visits, added) = outcome.action_visits(face(0)).unwrap();
        assert_eq!(visits, added);
        assert_eq!(visits, total.div_ceil(2));
        assert_eq!(outcome.actions()[0].new_visits, u32::MAX);
        let n = total as f64;
        let share = n / (n + f64::from(afterstates));
        assert!((outcome.value().0 - 0.3 * share).abs() < 1e-12);
        assert!((outcome.policy_value().unwrap().0 - 0.3).abs() < 1e-12);
        let spread = outcome.spread(0).unwrap();
        assert!((spread.luck - 0.61 * share).abs() < 1e-12);
        assert!((spread.noise - 0.09 * share * (1.0 - share)).abs() < 1e-12);
    }
}

#[test]
fn outcome_frequencies_track_their_probabilities() {
    let root = Dice {
        scores: [0, 0],
        plies: 1,
        rounds: 2,
        rolling: Some(RISKY),
    };
    for (k, slack) in [(1, 1.0), (8, 8.0)] {
        for spec in [interior(500), Spec::halving(500)] {
            let mut search = Search::new(root, Config::default());
            search.begin(spec).unwrap();
            run(&mut search, k, &mut Uniform);
            let outcome = search.outcome();
            let actions = outcome.actions();
            let total: u32 = actions.iter().map(|a| a.visits).sum();
            assert_eq!(total, 500, "k {k}");
            for a in &actions {
                let target = a.prior * f64::from(total);
                assert!(
                    (f64::from(a.visits) - target).abs() <= slack,
                    "k {k}, outcome {}: {} visits for {target}",
                    a.action,
                    a.visits
                );
                assert!((a.improved - a.prior).abs() < 1e-6);
            }
            // Nature chooses at a chance root, so the search plays nothing.
            assert_eq!(outcome.played_action(), None);
            assert!(outcome.principal_variation().is_empty());
            assert_eq!(outcome.stop_reason(), Some(StopReason::Budget));
            assert_drained_graph(&search);
        }
    }
}

/// Checks that every exact chance node is exact in every outcome of positive probability and proves its value through the longest of their proofs.
fn assert_chance_proofs<G: Game<Utility = ZeroSum>>(search: &Search<G>) -> usize {
    let store = &search.store;
    let mut checked = 0;
    for n in 0..store.nodes.len() as u32 {
        if store.nodes[n as usize].kind != Kind::Chance || !store.exact(n) {
            continue;
        }
        let len = store.nodes[n as usize].len;
        let mut longest = 0;
        for e in 0..len {
            if store.probability(n, e) <= 0.0 {
                continue;
            }
            let child = search.child_of(n, e);
            assert!(store.exact(child), "chance node {n}, edge {e}");
            longest = longest.max(store.bounds[child as usize].proof);
        }
        assert_eq!(
            store.bounds[n as usize].proof,
            longest + 1,
            "chance node {n}"
        );
        checked += 1;
    }
    checked
}

#[test]
fn bounds_prove_expectimax_values() {
    // A chance root stops only when its value is exact; a decision root as soon as its decision is.
    let roots = [
        Dice {
            scores: [0, 0],
            plies: 1,
            rounds: 2,
            rolling: Some(RISKY),
        },
        Dice::new(2),
        Dice::new(3),
    ];
    for (r, root) in roots.into_iter().enumerate() {
        for k in [1, 8] {
            let exact = root.expectimax();
            let mut graph = Search::new(Bounded(root), Config::default());
            graph.begin(interior(400_000)).unwrap();
            single(&mut graph, &mut Inner(Uniform), k, || false).unwrap();
            let mut checks = vec![(graph.outcome().bounds(), graph.outcome().stop_reason())];
            let proofs = assert_chance_proofs(&graph);
            assert!(proofs > 0, "root {r}");
            if root.rounds <= 2 {
                let mut tree = Search::new(Tree(Bounded(root)), Config::default());
                tree.begin(interior(400_000)).unwrap();
                single(&mut tree, &mut Inner(Uniform), k, || false).unwrap();
                checks.push((tree.outcome().bounds(), tree.outcome().stop_reason()));
                assert_chance_proofs(&tree);
            }
            for (bounds, reason) in checks {
                assert_eq!(reason, Some(StopReason::Solved), "root {r}, k {k}");
                let (lo, hi) = bounds.unwrap();
                assert!(
                    lo <= exact + 1e-9 && exact <= hi + 1e-9,
                    "root {r}, k {k}: {exact} outside [{lo}, {hi}]"
                );
                if root.rolling.is_some() {
                    assert!((hi - lo).abs() < 1e-12, "root {r}, k {k}");
                }
            }
            // The played action is optimal.
            if let Some(a) = graph.outcome().played_action() {
                let mut next = root;
                next.play(a);
                assert!((next.expectimax() - exact).abs() < 1e-9, "root {r}, k {k}");
            }
        }
    }
}
