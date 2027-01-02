//! Afterstate evaluation, shared chance nodes and search reuse.

use super::*;
use crate::driver::{Evaluated, Evaluator};
use crate::search::_graph::assert_sums_match_caches;

/// Scores chance states with a constant afterstate value and counts them; decision states get zero and uniform priors.
struct Afterstates {
    z: f64,
    chance: usize,
}

impl<G: Game<Utility = ZeroSum>> Evaluator<G> for Afterstates {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, ZeroSum>>) {
        for state in batch {
            if state.chance_outcomes(&mut Vec::new()) {
                self.chance += 1;
                out.push(Evaluated {
                    value: ZeroSum(self.z),
                    actions: Vec::new(),
                    priors: Vec::new(),
                });
            } else {
                Uniform.evaluate(&[*state], out);
            }
        }
    }
}

#[test]
fn afterstate_values_blend_with_the_weight_of_one_visit() {
    for k in [1, 4] {
        let config = Config {
            afterstates: true,
            ..Config::default()
        };
        let mut search = Search::new(Tree(last_ply()), config);
        search.begin(interior(12)).unwrap();
        let mut evaluator = Afterstates { z: 0.5, chance: 0 };
        run(&mut search, k, &mut evaluator);
        assert_eq!(evaluator.chance, 3, "k {k}");
        assert_sums_match_caches(&search);
        // A chance child holds `(z + N * m) / (1 + N)`, where `m` is the renormalized mean of its visited outcomes.
        let risky = search.child_of(search.root, 2);
        let store = &search.store;
        let node = &store.nodes[risky as usize];
        assert!(node.afterstate);
        let n = node.count - 1;
        let visited: Vec<(f64, f64)> = store
            .touched(risky)
            .filter(|&i| store.stats.visits[i] > 0)
            .map(|i| {
                (
                    store.probability(risky, store.stats.edge[i]),
                    store.stats.q[i].0,
                )
            })
            .collect();
        let mass: f64 = visited.iter().map(|v| v.0).sum();
        let m: f64 = visited.iter().map(|v| v.0 * v.1).sum::<f64>() / mass;
        let expected = (0.5 + n as f64 * m) / (1.0 + n as f64);
        assert!((store.value(risky).0 - expected).abs() < 1e-12, "k {k}");
    }
    // Without afterstate values the evaluator never sees a chance state.
    let mut search = Search::new(Tree(last_ply()), Config::default());
    search.begin(interior(12)).unwrap();
    let mut evaluator = Afterstates { z: 0.5, chance: 0 };
    run(&mut search, 1, &mut evaluator);
    assert_eq!(evaluator.chance, 0);
}

/// The number of parents of each node.
fn in_degrees<G: Game>(search: &Search<G>) -> Vec<u32> {
    let store = &search.store;
    let mut degree = vec![0; store.nodes.len()];
    for n in 0..store.nodes.len() as u32 {
        for i in store.touched(n) {
            let c = store.stats.child[i];
            if c != NONE {
                degree[c as usize] += 1;
            }
        }
    }
    degree
}

#[test]
fn transpositions_share_chance_nodes() {
    for k in [1, 8] {
        for afterstates in [false, true] {
            // PUCT explores wider than tracking, which a value of zero at every decision lets concentrate on few lines, so both paths into a shared afterstate receive visits.
            let config = Config {
                afterstates,
                interior: Interior::Puct {
                    c: 1.25,
                    fpu: 0.0,
                    loss: None,
                },
                ..Config::default()
            };
            let mut graph = Search::new(Dice::new(3), config);
            graph.begin(interior(3000)).unwrap();
            run(&mut graph, k, &mut Afterstates { z: 0.1, chance: 0 });
            let degrees = in_degrees(&graph);
            let shared = (0..graph.store.nodes.len())
                .filter(|&n| graph.store.nodes[n].kind == Kind::Chance && degrees[n] >= 2)
                .count();
            assert!(shared > 0, "k {k}: no chance node is shared");
            assert_drained_graph(&graph);
            let mut tree = Search::new(Tree(Dice::new(3)), config);
            tree.begin(interior(3000)).unwrap();
            run(&mut tree, k, &mut Afterstates { z: 0.1, chance: 0 });
            assert!(graph.store.nodes.len() < tree.store.nodes.len());
            assert_drained_graph(&tree);
        }
    }
}

#[test]
fn reuse_and_cancellation_carry_chance_nodes_through_a_game() {
    for afterstates in [false, true] {
        for statistics in [Statistics::Keep, Statistics::Reset, Statistics::Extend] {
            let config = Config {
                afterstates,
                ..Config::default()
            };
            let mut search = Search::new(Dice::new(3), config);
            let mut evaluator = Afterstates { z: -0.2, chance: 0 };
            let mut rng = crate::rng::Rng::new(5);
            let mut moves = 0;
            while search.root_state().outcome().is_none() {
                search
                    .begin(Spec {
                        statistics,
                        ..interior(200)
                    })
                    .unwrap();
                // Abandon a packet with requests in flight, chance ones among them under afterstate values, then search again.
                let mut requests = Vec::new();
                search.step(4, &mut requests);
                search.cancel();
                assert!(search.drained());
                search
                    .begin(Spec {
                        statistics,
                        ..interior(200)
                    })
                    .unwrap();
                single(&mut search, &mut evaluator, 4, || false).unwrap();
                assert_drained_graph(&search);
                let mut outcomes = Vec::new();
                let action = if search.root_state().chance_outcomes(&mut outcomes) {
                    assert_eq!(search.outcome().played_action(), None);
                    let pick = (rng.next_u64() % outcomes.len() as u64) as usize;
                    outcomes[pick].0
                } else {
                    search.outcome().played_action().unwrap()
                };
                search.advance(action).unwrap();
                moves += 1;
            }
            // Three rounds of two players, and a roll after some of the six decisions.
            assert!(moves >= 6, "{moves}");
            assert!(search.advance(face(0)).is_err());
        }
    }
}
