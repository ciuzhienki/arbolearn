//! A sequential reference for the fast allocation paths in this kernel.
//! Recompute every score from scratch and take exactly one visit per iteration.

use super::*;
use crate::{Config, Edge, Outcome, Root, RootPolicy, Rule, State, Table, Transform, plan};
use arbolearn::rng::Rng;

fn sequential(table: &Table, roots: &[Root], cfg: Config) -> Vec<Outcome> {
    plan::cpu(table, roots, cfg, 1, |batch, _, rows| {
        let params = &batch.params;
        let reals = &batch.reals;
        let mut tree = vec![0; batch.tree];
        let mut data = vec![0.; batch.data];
        let mut out = vec![0; batch.result];
        let mut scores = vec![0.; batch.scores];
        let d = dims(params);
        for row in 0..rows {
            begin(
                d,
                row,
                params,
                reals,
                &table.index,
                &table.weights,
                &table.values,
                &mut tree,
                &mut data,
                &mut out,
                &mut scores,
            );
            // Disable the sparse scan without changing the initial candidate mask, first round, or cut schedule.
            let mut dense = params.clone();
            let width = &mut dense[HEADER + row + 2 * d.b];
            if *width != 0 {
                *width = d.a as u32;
            }
            let mut expanded = 0;
            for v in 0..params[HEADER + row + d.b] {
                if d.standard {
                    let count = scores[row + 2 * d.b].max(1.);
                    let sigma = (scores[row + d.b] / (2. * count)).sqrt();
                    assert_eq!(
                        scores[row + (3 + 2 * d.a) * d.b],
                        sigma.max(1e-8 * scores[row]),
                        "stale exploration scale before visit {v}, row {row}"
                    );
                }
                let mut node = row;
                for depth in 1..=d.depth {
                    let action = policy::choose(
                        d,
                        row,
                        node,
                        &tree,
                        &data,
                        &mut out,
                        &mut scores,
                        &dense,
                        reals,
                        v,
                        false,
                    );
                    if node == row && params[HEADER + row + 2 * d.b] != 0 {
                        // Recompute the winner from scratch after elimination in natural slot order. The fast path picks it while scoring, before the cut.
                        let rank = |a| row + (3 + d.a + a) * d.b;
                        let mut expected = None;
                        for a in 0..d.a {
                            if out[rank(a)] != 1 {
                                continue;
                            }
                            let count = visits(d, &tree, row, a);
                            let score = scores[rank(a)];
                            let prior = prob(d, &data, row, a);
                            let key = (std::cmp::Reverse(count), score, prior);
                            if expected.is_none_or(|(best, _)| key > best) {
                                expected = Some((key, a));
                            }
                        }
                        assert_eq!(expected.unwrap().1, action);
                    }
                    let mut child = link(d, &tree, node, action);
                    let fresh = child == 0;
                    if fresh {
                        expanded += 1;
                        child = allocate_node(d, &mut tree, row, depth < d.depth, expanded);
                        expand(
                            d,
                            &table.index,
                            &table.data,
                            &table.weights,
                            &table.values,
                            &mut tree,
                            &mut data,
                            node,
                            action,
                            child,
                        );
                    }
                    if fresh || depth == d.depth || tree[child + 5 * d.n] == 0 {
                        backup::backup(
                            d,
                            row,
                            params,
                            reals,
                            &mut tree,
                            &mut data,
                            &mut out,
                            &mut scores,
                            child,
                            fresh,
                        );
                        break;
                    }
                    node = child;
                }
            }
            policy::finish(d, row, &tree, &data, &mut out, &mut scores, params, reals);
        }
        batch.decode(&out, &scores)
    })
    .unwrap()
}

fn model(width: usize, stochastic: bool, alternating: bool) -> Table {
    let mut rng = Rng::new(77);
    let n = 17;
    let rows = (0..n)
        .map(|i| State {
            player: if alternating { i % 2 } else { 0 },
            chance: stochastic && i % 4 == 3,
            value: vec![2. * rng.open01() - 1., rng.open01()],
            actions: (0..width)
                .map(|a| {
                    if i == n - 1 || (i + a) % 7 == 5 && i > 0 {
                        return None;
                    }
                    let prior = if i % 3 == 0 || a == 0 {
                        1.
                    } else {
                        rng.index(5).unwrap() as f64
                    };
                    Some(Edge {
                        prior,
                        child: rng.index(n).unwrap(),
                        reward: vec![2. * rng.open01() - 1., rng.open01()],
                        discount: [1., 0.8, 0., 0.5][(i + a) % 4],
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    Table::new(&rows).unwrap()
}

#[test]
fn every_shortcut_preserves_sequential_visits_and_returns() {
    for width in [1, 2, 3, 8, 11, 32] {
        for stochastic in [true, false] {
            let table = model(width, stochastic, true);
            let roots = (0..35)
                .map(|i| {
                    let mut r = Root::new(if i < 17 { i } else { 0 });
                    r.seed = Some(110 + i as u64);
                    r.budget = Some(if i < 17 { i as u32 } else { 1 + 3 * i as u32 });
                    if i % 4 == 2 {
                        r.exclude.push(i % width);
                    }
                    r
                })
                .collect::<Vec<_>>();
            for transform in [Transform::Gumbel, Transform::Standardized] {
                for (root, rule, noise) in [
                    (None, Rule::Tracking, 0.),
                    (
                        Some(RootPolicy::Halving { candidates: 5 }),
                        Rule::Tracking,
                        0.7,
                    ),
                    (
                        Some(RootPolicy::Halving { candidates: 32 }),
                        Rule::Tracking,
                        0.,
                    ),
                    (
                        Some(RootPolicy::Halving { candidates: 1 }),
                        Rule::Puct { c: 1.2, fpu: 0.5 },
                        1.,
                    ),
                    (Some(RootPolicy::Interior), Rule::Tracking, 0.),
                    (
                        Some(RootPolicy::Interior),
                        Rule::Puct { c: 0., fpu: -0.8 },
                        0.,
                    ),
                    (Some(RootPolicy::Interior), Rule::Uct { c: 1.5 }, 0.),
                ] {
                    for max_depth in [Some(1), Some(2), None] {
                        let cfg = Config {
                            budget: 93,
                            root,
                            rule,
                            transform,
                            max_depth,
                            gumbel_scale: noise,
                            search_single_action: true,
                            ..Default::default()
                        };
                        let expected = sequential(&table, &roots, cfg);
                        let actual = table.search(&roots, cfg).unwrap();
                        for (row, (left, right)) in actual.iter().zip(expected).enumerate() {
                            assert_eq!(
                                *left, right,
                                "width {width}, stochastic {stochastic}, row {row}, {cfg:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn shortlists_match_dense_scans_through_delayed_and_partial_cuts() {
    let table = model(65, false, true);
    let roots = (0..32)
        .map(|i| Root {
            state: i % 16,
            budget: Some((3 * i + 1) as u32),
            exclude: vec![(i + 9) % 65, (i + 34) % 65],
            seed: Some(30 + i as u64),
        })
        .collect::<Vec<_>>();
    for transform in [Transform::Standardized, Transform::Gumbel] {
        for reconsider in [true, false] {
            for max_depth in [Some(1), Some(4)] {
                let cfg = Config {
                    budget: 100,
                    max_depth,
                    transform,
                    reconsider,
                    root: Some(RootPolicy::Halving { candidates: 7 }),
                    gumbel_scale: 0.25,
                    ..Config::default()
                };
                let expected = sequential(&table, &roots, cfg);
                assert_eq!(table.search(&roots, cfg).unwrap(), expected, "{cfg:?}");
                #[cfg(feature = "cuda")]
                {
                    let actual = table.cuda(0).search(&roots, cfg).unwrap();
                    for (a, b) in actual.iter().zip(&expected) {
                        assert_eq!(a.action, b.action, "{cfg:?}");
                        assert_eq!(a.visits, b.visits, "{cfg:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn flat_columns_preserve_input_order_masks_and_every_player() {
    let table = model(7, true, true);
    let roots = (0..53)
        .map(|i| Root {
            state: i % 17,
            budget: Some((i % 19) as u32),
            seed: Some(i as u64),
            exclude: vec![i % 7],
        })
        .collect::<Vec<_>>();
    let cfg = Config {
        gumbel_scale: 0.9,
        ..Default::default()
    };
    let rows = table.search(&roots, cfg).unwrap();
    for workers in [1, 4] {
        let columns = table.search_columns(&roots, cfg, workers).unwrap();
        assert_eq!((columns.actions, columns.players), (7, 2));
        assert_eq!(
            columns.action,
            rows.iter()
                .map(|r| r.action.map_or(-1, |a| a as i64))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            columns.visits,
            rows.iter()
                .flat_map(|r| r.visits.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            columns.improved,
            rows.iter()
                .flat_map(|r| r.improved.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            columns.value,
            rows.iter()
                .flat_map(|r| r.value.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            columns.policy_value,
            rows.iter()
                .flat_map(|r| r.policy_value.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            columns.qvalues,
            rows.iter()
                .flat_map(|r| r.qvalues.clone())
                .flatten()
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_wide_bandit_needs_linear_space_even_if_every_action_is_visited() {
    let width = 1024;
    let table = model(width, false, false);
    let cfg = Config {
        max_depth: Some(1),
        root: Some(RootPolicy::Halving {
            candidates: width as u32,
        }),
        budget: width as u32,
        ..Default::default()
    };
    let roots = [Root::new(0)];
    let result: Vec<Outcome> = plan::cpu(&table, &roots, cfg, 1, |batch, _, _| {
        assert_eq!(batch.nodes, width + 1);
        assert_eq!(batch.tree, 6 * batch.nodes + width);
        assert_eq!(batch.data, 7 * batch.nodes + width);
        Ok(Vec::new())
    })
    .unwrap();
    assert!(result.is_empty());
    let [row] = &table.search(&roots, cfg).unwrap()[..] else {
        unreachable!()
    };
    assert_eq!(row.visits, vec![1; width]);
}

#[test]
fn delayed_cuts_skip_only_complete_bandit_rounds() {
    for width in [3, 5, 9, 16, 31] {
        let table = model(width, false, false);
        let roots = (0..=97)
            .map(|n| {
                let mut root = Root::new(n as usize % 17);
                root.budget = Some(n);
                root
            })
            .collect::<Vec<_>>();
        for transform in [Transform::Gumbel, Transform::Standardized] {
            for root in [None, Some(RootPolicy::Halving { candidates: 16 })] {
                let cfg = Config {
                    budget: 97,
                    root,
                    max_depth: Some(1),
                    transform,
                    gumbel_scale: 0.4,
                    reconsider: true,
                    ..Default::default()
                };
                assert_eq!(
                    sequential(&table, &roots, cfg),
                    table.search(&roots, cfg).unwrap()
                );
            }
        }
    }
}

#[test]
fn a_link_without_a_completed_visit_changes_neither_mean() {
    let d = dims(&[1, 2, 1, 3, 2, 0, 0, 0, 0, 3, 3, 0, 3]);
    let mut tree = [0; 24];
    let mut data = [0.; 18];
    // Both children are linked but only the first has returned a sample.
    tree[6 * d.n] = 1;
    tree[6 * d.n + d.edges] = 2;
    tree[4 * d.n + 1] = 1;
    data[d.n] = 1.;
    data[3 * d.n + 1] = 1.;
    data[3 * d.n + 2] = f64::MAX;
    data[4 * d.n] = 0.5;
    data[4 * d.n + d.edges] = 0.5;
    assert_eq!(
        backup::means(d, &tree, &data, 0, 0, true, true, false),
        (1., 1.)
    );
}

#[test]
fn empty_trees_match_the_full_report_with_masks_chance_and_noise() {
    for width in [1, 2, 9, 65] {
        for stochastic in [false, true] {
            let table = model(width, stochastic, true);
            let roots = (0..17)
                .map(|i| {
                    let mut root = Root::new(i);
                    root.seed = Some(782 + i as u64);
                    if i % 3 == 0 {
                        root.exclude.push(i % width);
                    }
                    root
                })
                .collect::<Vec<_>>();
            for (root, rule, noise) in [
                (None, Rule::Tracking, 0.),
                (
                    Some(RootPolicy::Halving { candidates: 1 }),
                    Rule::Tracking,
                    1.,
                ),
                (
                    Some(RootPolicy::Halving { candidates: 7 }),
                    Rule::Tracking,
                    0.75,
                ),
                (Some(RootPolicy::Interior), Rule::Uct { c: 1. }, 0.),
                (
                    Some(RootPolicy::Interior),
                    Rule::Puct { c: 1.2, fpu: 0.5 },
                    0.,
                ),
            ] {
                let cfg = Config {
                    root,
                    rule,
                    budget: 0,
                    gumbel_scale: noise,
                    ..Config::default()
                };
                assert_eq!(
                    table.search(&roots, cfg).unwrap(),
                    sequential(&table, &roots, cfg)
                );
            }
        }
    }
}

#[test]
fn huge_uct_bonuses_cannot_starve_unseen_actions() {
    equal_arms(|c| Rule::Uct { c });
}

#[test]
fn huge_puct_bonuses_still_rank_the_arms() {
    equal_arms(|c| Rule::Puct { c, fpu: 0. });
}

#[path = "_tests/bonuses.rs"]
mod bonuses;
use bonuses::equal_arms;

#[path = "_tests/horizon.rs"]
mod horizon;
