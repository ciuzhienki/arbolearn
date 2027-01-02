//! Tests of the baseline rules of interior nodes against plain sequential implementations.

mod _validation;

use super::_reference::{RefNode, make_node};
use super::_tests::run;
use super::*;
use crate::_testing::othello::Othello;
use crate::_testing::tictactoe::TicTacToe;
use crate::_testing::{Hashed, Tree};
use crate::driver::Evaluator;
use crate::game::ZeroSum;

const C: f64 = 1.25;
const FPU: f64 = 0.2;

/// Plays one simulation by scanning every edge, without the packet allocator.
fn simulate<G: Game<Utility = ZeroSum>, E: Evaluator<G>>(
    node: &mut RefNode<G::Action>,
    mut state: G,
    evaluator: &mut E,
    rule: Interior,
) {
    let p = node.player;
    let parent = ZeroSum(node.value()).of(p);
    let visited_prior: f64 = (0..node.actions.len())
        .filter(|&a| node.visits[a] > 0)
        .map(|a| node.priors[a])
        .sum();
    let unvisited = parent - FPU * visited_prior.sqrt();
    let factor = C * f64::from(node.count).sqrt();
    let a = (0..node.actions.len())
        .fold(None, |best: Option<(usize, f64)>, a| {
            let q = match &node.children[a] {
                Some(c) if node.visits[a] > 0 => ZeroSum(c.value()).of(p),
                _ => unvisited,
            };
            let n = f64::from(node.visits[a]);
            let s = if let Interior::Uct { c } = rule {
                if n == 0.0 {
                    f64::INFINITY
                } else {
                    q + c * (f64::from(node.count).ln() / n).sqrt()
                }
            } else {
                q + factor * node.priors[a] / (1.0 + n)
            };
            match best {
                Some((_, bs)) if bs >= s => best,
                _ => Some((a, s)),
            }
        })
        .unwrap()
        .0;
    state.play(node.actions[a]);
    match &mut node.children[a] {
        Some(child) if !child.terminal => simulate(child, state, evaluator, rule),
        Some(_) => {}
        slot @ None => *slot = Some(make_node(&state, evaluator)),
    }
    node.visits[a] += 1;
    node.count += 1;
    node.sum = node.eval
        + node
            .children
            .iter()
            .zip(&node.visits)
            .filter_map(|(c, &n)| c.as_ref().map(|c| f64::from(n) * c.value()))
            .sum::<f64>();
}

fn puct_config() -> Config {
    puct_with(None)
}

fn puct_with(loss: Option<f64>) -> Config {
    Config {
        interior: Interior::Puct {
            c: C,
            fpu: FPU,
            loss,
        },
        ..Config::default()
    }
}

fn compare<G: Game<Utility = ZeroSum> + std::hash::Hash>(state: G, budget: u32) {
    // One visit at a time leaves nothing in flight, so a virtual loss changes nothing.
    for config in [
        puct_config(),
        puct_with(Some(-1.0)),
        Config {
            interior: Interior::Uct { c: 1.4 },
            ..Config::default()
        },
    ] {
        compare_with(state.clone(), budget, config);
    }
}

fn compare_with<G: Game<Utility = ZeroSum> + std::hash::Hash>(
    state: G,
    budget: u32,
    config: Config,
) {
    let mut root = make_node(&state, &mut Hashed);
    for _ in 0..budget {
        simulate(&mut root, state.clone(), &mut Hashed, config.interior);
    }
    let mut search = Search::new(state, config);
    search
        .begin(Spec {
            budget: Some(budget),
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            exclude: vec![],
            statistics: Statistics::Reset,
        })
        .unwrap();
    run(&mut search, 1, &mut Hashed);
    let visits: Vec<u32> = search
        .outcome()
        .actions()
        .iter()
        .map(|a| a.visits)
        .collect();
    assert_eq!(visits, root.visits);
    let most = *root.visits.iter().max().unwrap();
    let played = root.visits.iter().position(|&v| v == most).unwrap();
    assert_eq!(search.outcome().played_action(), Some(root.actions[played]));
    assert!((search.outcome().value().0 - root.value()).abs() < 1e-9);
}

#[test]
fn index_rules_match_sequential_search_one_visit_at_a_time() {
    compare(Tree(TicTacToe::default()), 600);
    compare(Tree(Othello::new()), 400);
    let mut p = Othello::new();
    for m in [19, 18, 17] {
        p.play(m);
    }
    compare(Tree(p), 300);
}

#[test]
fn puct_after_reset_scores_unvisited_moves_like_a_fresh_search() {
    use crate::_testing::Uniform;

    let mut root = TicTacToe::default();
    for cell in [4, 2, 6, 3, 7, 5] {
        root.play(cell);
    }
    // Moves 1 and 8 win immediately. Without bounds, a reset gives all three moves the same first-play value.
    let mut cached = Search::new(root, puct_config());
    cached.begin(Spec::halving(3)).unwrap();
    run(&mut cached, 3, &mut Uniform);
    for k in [1, 2] {
        let mut fresh = Search::new(root, puct_config());
        for search in [&mut fresh, &mut cached] {
            search
                .begin(Spec {
                    root: RootPolicy::Interior,
                    statistics: Statistics::Reset,
                    ..Spec::halving(k)
                })
                .unwrap();
            run(search, k, &mut Uniform);
        }
        assert_eq!(cached.outcome().actions(), fresh.outcome().actions());
    }
}

#[test]
fn single_index_scan_matches_the_packet_allocator_on_every_decision() {
    use super::_store::NONE;
    use crate::_testing::{Bounded, Inner, Uniform};

    for config in [
        puct_with(Some(-1.0)),
        Config {
            interior: Interior::Uct { c: 2.0 },
            ..Config::default()
        },
    ] {
        let mut search = Search::new(Bounded(Othello::new()), config);
        let mut one = Vec::new();
        let mut packet = Vec::new();
        for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Reset] {
            search
                .begin(Spec {
                    statistics,
                    root: RootPolicy::Interior,
                    ..Spec::halving(128)
                })
                .unwrap();
            if statistics == Statistics::Keep {
                run(&mut search, 4, &mut Uniform);
            } else {
                run(&mut search, 1, &mut Inner(Hashed));
            }
            for node in 0..search.store.nodes.len() as u32 {
                let root = node == search.root;
                search.allocate_index(node, root, 1, &[], &[], &mut one);
                // A sentinel blocks no real edge, but requires the general allocator.
                search.allocate_index(node, root, 1, &[NONE], &[], &mut packet);
                assert_eq!(one, packet, "node {node}, {statistics:?}");
            }
        }
    }
}

#[test]
fn uct_visits_zero_prior_edges_before_revisiting_an_edge_in_flight() {
    let mut search = Search::new(
        Othello::new(),
        Config {
            interior: Interior::Uct { c: 0.0 },
            ..Config::default()
        },
    );
    let actions = crate::_testing::legal(search.root_state());
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            exclude: vec![actions[1]],
            ..Spec::halving(3)
        })
        .unwrap();
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    search
        .resolve(
            requests.pop().unwrap().token,
            Evaluation {
                value: ZeroSum(0.25),
                actions: &actions,
                priors: &[1.0, 0.0, 0.0, 0.0],
            },
        )
        .unwrap();
    assert_eq!(search.step(1, &mut requests).placed, 1);
    assert_eq!(search.step(2, &mut requests).placed, 2);
    assert_eq!(requests.len(), 3);
    for (request, index) in requests.iter().zip([0, 2, 3]) {
        let mut expected = Othello::new();
        expected.play(actions[index]);
        assert_eq!(request.state, expected);
    }
}

#[test]
fn tied_puct_scores_prefer_the_first_edge_regardless_of_touch_order() {
    for (k, expected) in [(1, [1, 0, 0, 0]), (3, [1, 1, 1, 0])] {
        let mut search = Search::new(Othello::new(), puct_config());
        search.begin(Spec::halving(0)).unwrap();
        run(&mut search, 1, &mut crate::_testing::Uniform);
        let root = search.root;
        for edge in (0..4).rev() {
            search.store.touch(root, edge).unwrap();
        }
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                statistics: Statistics::Keep,
                ..Spec::halving(k)
            })
            .unwrap();
        run(&mut search, k, &mut crate::_testing::Uniform);
        let visits: Vec<_> = search.outcome().visit_counts().map(|(_, n, _)| n).collect();
        assert_eq!(visits, expected);
    }
}

#[test]
fn index_packets_preserve_the_budget_with_both_root_rules() {
    for interior in [puct_config().interior, Interior::Uct { c: 2.0 }] {
        for progressive_widening in [false, true] {
            let config = Config {
                interior,
                progressive_widening,
                ..Config::default()
            };
            for root in [RootPolicy::Halving { candidates: 16 }, RootPolicy::Interior] {
                for k in [2, 4, 8, 64] {
                    let mut search = Search::new(Othello::new(), config);
                    search
                        .begin(Spec {
                            root,
                            ..Spec::halving(200)
                        })
                        .unwrap();
                    run(&mut search, k, &mut Hashed);
                    let out = search.outcome();
                    assert_eq!(out.stop_reason(), Some(StopReason::Budget));
                    assert_eq!(out.visits(), (200, 200));
                    assert_eq!(out.visit_counts().map(|(_, n, _)| n).sum::<u64>(), 200);
                }
            }
        }
    }
}

/// The distinct root edges that one packet of `k` visits reaches after the root and its children have some visits.
fn edges_of_one_packet(loss: Option<f64>, k: u32) -> usize {
    let mut search = Search::new(Tree(Othello::new()), puct_with(loss));
    search
        .begin(Spec {
            budget: Some(100 + k),
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            exclude: vec![],
            statistics: Statistics::Reset,
        })
        .unwrap();
    // A first part of the budget one visit at a time, then one packet whose requests stay in flight.
    let mut requests = Vec::new();
    let mut out = Vec::new();
    let mut placed = 0;
    while placed < 100 {
        requests.clear();
        placed += search.step(1, &mut requests).placed;
        let batch: Vec<&Tree<Othello>> = requests.iter().map(|r| &r.state).collect();
        out.clear();
        Hashed.evaluate(&batch, &mut out);
        for (r, e) in requests.iter().zip(&out) {
            search.resolve(r.token, e.as_evaluation()).unwrap();
        }
    }
    let before: Vec<u32> = search
        .outcome()
        .actions()
        .iter()
        .map(|a| a.new_visits)
        .collect();
    requests.clear();
    search.step(k, &mut requests);
    search
        .outcome()
        .actions()
        .iter()
        .zip(&before)
        .filter(|(a, b)| a.new_visits > **b)
        .count()
}

#[test]
fn a_virtual_loss_spreads_a_packet_over_more_edges() {
    let (plain, loss) = (
        edges_of_one_packet(None, 8),
        edges_of_one_packet(Some(-1.0), 8),
    );
    assert!(
        loss > plain,
        "{loss} edges with a virtual loss, {plain} without"
    );
}

#[test]
fn optimistic_virtual_values_still_follow_greedy_packet_order() {
    use crate::game::Utility;
    let mut search = Search::new(
        Othello::new(),
        Config {
            interior: Interior::Puct {
                c: 0.,
                fpu: 0.,
                loss: Some(1.),
            },
            ..Config::default()
        },
    );
    search
        .begin(Spec {
            root: RootPolicy::Interior,
            ..Spec::halving(0)
        })
        .unwrap();
    run(&mut search, 1, &mut crate::_testing::Uniform);
    let n = search.root;
    let player = search.store.node(n).unwrap().player;
    for (a, v, q) in [(0, 1, -0.5), (1, 4, 0.)] {
        let i = search.store.touch(n, a).unwrap();
        search.store.stats.visits[i] = v;
        search.store.stats.q[i] = ZeroSum(q * ZeroSum(1.).of(player));
    }
    search.store.node_mut(n).unwrap().count = 6;
    // Arm 1 wins the first unit. Each pending visit only makes it better.
    // Arm 0 would overtake it on a split that greedy play can never reach.
    for k in [1, 2, 8, 64, 8192, u32::MAX] {
        let mut out = vec![];
        search.allocate_index(n, true, k, &[2, 3], &[], &mut out);
        assert_eq!(out, [(1, k)], "k={k}");
    }
}
