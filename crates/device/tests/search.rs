use arbolearn_device::{Config, Edge, Root, RootPolicy, Rule, State, Table, Transform};

#[cfg(feature = "cuda")]
#[path = "search/single_child.rs"]
mod single_child;

#[path = "search/lambda.rs"]
mod lambda;

#[path = "search/puct.rs"]
mod puct;

#[path = "search/ranking.rs"]
mod ranking;

#[path = "search/uct.rs"]
mod uct;

#[path = "search/tables.rs"]
mod tables;
use tables::model;

#[test]
fn root_calibration_preserves_the_entire_search() {
    let table = model(true);
    let mut roots = (0..12).map(Root::new).collect::<Vec<_>>();
    roots[3].budget = Some(3);
    roots[6].exclude = vec![0, 2];
    let mut changes = 0;
    for (root, reconsider) in [
        (None, true),
        (Some(RootPolicy::Halving { candidates: 4 }), false),
        (Some(RootPolicy::Interior), false),
    ] {
        for rule in [
            Rule::Tracking,
            Rule::Uct { c: 1. },
            Rule::Puct { c: 1., fpu: 0. },
        ] {
            for transform in [Transform::Gumbel, Transform::Standardized] {
                let cfg = Config {
                    budget: 48,
                    root,
                    rule,
                    reconsider,
                    transform,
                    gumbel_scale: if root == Some(RootPolicy::Interior) {
                        0.
                    } else {
                        0.25
                    },
                    ..Default::default()
                };
                let plain = table.search(&roots, cfg).unwrap();
                let limited = Config {
                    root_scale_limit: std::num::NonZeroU32::new(1),
                    ..cfg
                };
                let result = table.search(&roots, limited).unwrap();
                for (a, b) in plain.iter().zip(&result) {
                    assert_eq!(a.visits, b.visits);
                    assert_eq!(a.qvalues, b.qvalues);
                    assert_eq!(a.value, b.value);
                    if transform == Transform::Gumbel || a.action.is_none() {
                        assert_eq!(a, b);
                    } else {
                        changes += usize::from(a.improved != b.improved);
                        if root == Some(RootPolicy::Interior) && rule != Rule::Tracking {
                            assert_eq!(a.action, b.action);
                        }
                    }
                }
            }
        }
    }
    assert!(changes > 0);
}

#[test]
fn batch_boundaries() {
    let mut roots = (0..12).map(Root::new).collect::<Vec<_>>();
    roots[3].budget = Some(0);
    roots[4].exclude = vec![0, 2, 3];
    roots[5].exclude = vec![0, 1, 2, 3];
    roots[6].budget = Some(11);
    for chance in [false, true] {
        let table = model(chance);
        let mut config = Config {
            budget: 37,
            ..Default::default()
        };
        for rule in [
            Rule::Tracking,
            Rule::Uct { c: 2.0 },
            Rule::Puct { c: 1.25, fpu: 0.2 },
        ] {
            config.rule = rule;
            for root in [
                None,
                Some(RootPolicy::Halving { candidates: 3 }),
                Some(RootPolicy::Interior),
            ] {
                config.root = root;
                for tr in [Transform::Standardized, Transform::Gumbel] {
                    config.transform = tr;
                    let out = table.search(&roots, config).unwrap();
                    assert_eq!(out[0].action, None);
                    assert_eq!(out[2].action, Some(1));
                    assert_eq!(out[3].visits, [0; 4]);
                    assert_eq!(out[4].visits[1], if chance { 37 } else { 0 });
                    assert_eq!(out[5].action, None);
                    assert_eq!(out[6].visits.iter().sum::<u32>(), 11);
                    for (root, row) in roots.iter().zip(out) {
                        assert_eq!(
                            table.search(std::slice::from_ref(root), config).unwrap(),
                            [row]
                        );
                    }
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_matches_host_with_partial_blocks_and_reuse() {
    for chance in [true, false] {
        let table = model(chance);
        let device = table.cuda(0);
        let roots = (0..131)
            .map(|i| Root {
                seed: None,
                state: i % 12,
                budget: Some((i * 7 % 53) as u32),
                exclude: if i % 2 == 0 { vec![0] } else { vec![] },
            })
            .collect::<Vec<_>>();
        let cfg = Config {
            budget: 37,
            max_depth: Some(4),
            ..Default::default()
        };
        let cpu = table.search(&roots, cfg).unwrap();
        let mut plan = device.prepare(&roots, cfg).unwrap();
        let gpu = plan.run().unwrap();
        assert_eq!(gpu, plan.run().unwrap());
        let actions = table.search_actions(&roots, cfg, 2).unwrap();
        assert_eq!(plan.run_actions().unwrap(), actions);
        assert_eq!(plan.run_columns().unwrap().action, actions);
        assert_eq!(plan.run_actions().unwrap(), actions);
        for (i, (left, right)) in cpu.iter().zip(&gpu).enumerate() {
            assert_eq!(left.action, right.action, "row {i}");
            assert_eq!(left.visits, right.visits, "row {i}");
            let pairs = left
                .value
                .iter()
                .zip(&right.value)
                .chain(left.improved.iter().zip(&right.improved))
                .chain(left.policy_value.iter().zip(&right.policy_value))
                .chain(
                    left.qvalues
                        .iter()
                        .flatten()
                        .zip(right.qvalues.iter().flatten()),
                );
            for (a, b) in pairs {
                assert!((a - b).abs() < 1e-7, "row {i}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn chance_deficit_ties_prefer_the_larger_prior() {
    // At visit five a fused multiply-subtract ranks the first slot above the third.
    let table = model(true);
    let roots = [Root::new(1)];
    let cfg = Config {
        budget: 5,
        max_depth: Some(1),
        ..Default::default()
    };
    let check = |rows: Vec<arbolearn_device::Outcome>| {
        assert_eq!(rows[0].visits, [0, 1, 2, 2]);
    };
    check(table.search(&roots, cfg).unwrap());
    #[cfg(feature = "cuda")]
    check(table.cuda(0).search(&roots, cfg).unwrap());
}

#[test]
fn one_transition_shortcut_matches_every_elimination_and_final_partial_round() {
    let table = tables::bandit(11);
    let roots = (0..140)
        .map(|n| Root {
            state: 0,
            seed: Some(n as u64),
            budget: Some(n),
            exclude: if n % 2 == 0 { vec![2, 5, 7] } else { vec![] },
        })
        .collect::<Vec<_>>();
    for reconsider in [false, true] {
        for candidates in [1, 2, 3, 5, 8, 11] {
            for transform in [Transform::Standardized, Transform::Gumbel] {
                let mut config = Config {
                    budget: 140,
                    reconsider,
                    root: Some(RootPolicy::Halving { candidates }),
                    transform,
                    gumbel_scale: 0.5,
                    ..Default::default()
                };
                let slow = table.search(&roots, config).unwrap();
                config.max_depth = Some(1);
                let fast = table.search(&roots, config).unwrap();
                assert_eq!(slow, fast);
                #[cfg(feature = "cuda")]
                {
                    let device = table.cuda(0);
                    let actual = device.search(&roots, config).unwrap();
                    for (a, b) in actual.iter().zip(fast) {
                        assert_eq!(a.action, b.action);
                        assert_eq!(a.visits, b.visits);
                    }
                }
            }
        }
    }
    let big = Config {
        budget: 1_000_003,
        max_depth: Some(1),
        ..Default::default()
    };
    let roots = [Root::new(0)];
    let fast = table.search(&roots, big).unwrap();
    assert_eq!(fast[0].visits.iter().sum::<u32>(), big.budget);
    #[cfg(feature = "cuda")]
    {
        let resident = table.cuda(0);
        let mut kernel = resident.prepare(&roots, big).unwrap();
        assert!(kernel.tree_bytes() < 4096);
        assert_eq!(kernel.run().unwrap()[0].visits, fast[0].visits);
    }
}

#[test]
fn shape_root_and_action_errors_are_checked_before_execution() {
    use arbolearn_device::Error;
    let table = model(false);
    assert_eq!(table.search(&[], Config::default()), Err(Error::Dimensions));
    assert_eq!(
        table.search(&[Root::new(12)], Config::default()),
        Err(Error::Root { row: 0 })
    );
    let mut root = Root::new(1);
    root.exclude.push(4);
    assert_eq!(
        table.search(&[root], Config::default()),
        Err(Error::Root { row: 0 })
    );
    for c in [
        Config {
            budget: u32::MAX,
            ..Default::default()
        },
        Config {
            max_depth: Some(0),
            ..Default::default()
        },
        Config {
            root: Some(RootPolicy::Halving { candidates: 0 }),
            ..Default::default()
        },
        Config {
            rule: Rule::Puct {
                c: 1.0,
                fpu: f64::INFINITY,
            },
            ..Default::default()
        },
        Config {
            rule: Rule::Uct { c: -1.0 },
            ..Default::default()
        },
        Config {
            gumbel_scale: f64::NAN,
            ..Default::default()
        },
        Config {
            gumbel_scale: 1.0,
            root: Some(RootPolicy::Interior),
            ..Default::default()
        },
    ] {
        assert_eq!(table.search(&[Root::new(1)], c), Err(Error::Config));
    }
}

#[test]
fn worker_count_preserves_seeds_masks_budgets_and_order() {
    use arbolearn_device::Error;
    let config = Config {
        budget: 47,
        seed: 917,
        gumbel_scale: 0.9,
        ..Default::default()
    };
    let mut roots = (0..43)
        .map(|i| Root {
            state: i % 12,
            seed: (i % 5 == 0).then_some(i as u64),
            budget: Some((i * 13 % 51) as u32),
            exclude: if i % 3 == 0 { vec![i % 4] } else { vec![] },
        })
        .collect::<Vec<_>>();
    for chance in [false, true] {
        let table = model(chance);
        let expected = table.search(&roots, config).unwrap();
        let plays = expected
            .iter()
            .map(|r| r.action.map_or(-1, |a| a as i64))
            .collect::<Vec<_>>();
        assert_eq!(table.search_actions(&roots, config, 0), Err(Error::Config));
        for workers in [2, 3, 4, 7, usize::MAX] {
            assert_eq!(
                table.search_actions(&roots, config, workers).unwrap(),
                plays
            );
            assert_eq!(
                table.search_parallel(&roots, config, workers).unwrap(),
                expected
            );
        }
        assert_eq!(table.search_parallel(&roots, config, 0), Err(Error::Config));
    }
    roots[21].state = 12;
    roots[34].exclude = vec![9];
    assert_eq!(
        model(false).search_parallel(&roots, config, 4),
        Err(Error::Root { row: 21 })
    );
}

#[test]
fn delayed_elimination_uses_the_new_range_to_break_the_next_tie() {
    let table = tables::tied();
    let mut cfg = Config {
        budget: 5,
        transform: Transform::Gumbel,
        ..Default::default()
    };
    let roots = (0..=5)
        .map(|n| {
            let mut root = Root::new(0);
            root.budget = Some(n);
            root
        })
        .collect::<Vec<_>>();
    let fixed = table.search(&roots, cfg).unwrap();
    assert_eq!(fixed[5].visits, [2, 1, 2]);
    cfg.reconsider = true;
    let dynamic = table.search(&roots, cfg).unwrap();
    assert_eq!(dynamic[..5], fixed[..5]);
    assert_eq!(dynamic[5].visits, [2, 2, 1]);
    #[cfg(feature = "cuda")]
    {
        let gpu = table.cuda(0).search(&roots, cfg).unwrap();
        for (host, device) in dynamic.iter().zip(gpu) {
            assert_eq!(host.action, device.action);
            assert_eq!(host.visits, device.visits);
        }
    }
    cfg.root = Some(RootPolicy::Interior);
    assert_eq!(
        table.search(&roots, cfg),
        Err(arbolearn_device::Error::Config)
    );
}

#[test]
fn action_estimates_keep_coordinates_in_dense_and_nested_results() {
    let table = model(true);
    let mut roots = (0..12).map(Root::new).collect::<Vec<_>>();
    roots[3].budget = Some(0);
    roots[6].exclude = vec![1];
    let cfg = Config {
        budget: 8,
        ..Default::default()
    };
    let rows = table.search(&roots, cfg).unwrap();
    let dense = table.search_columns(&roots, cfg, 3).unwrap();
    for (i, row) in rows.iter().enumerate() {
        for p in 0..2 {
            let mut value = 0.;
            for a in 0..4 {
                let e = row.action_estimate(a, p);
                assert_eq!(e, dense.action_estimate(i, a, p));
                assert_eq!(e.is_some(), row.action.is_some());
                if let Some(e) = e {
                    assert_eq!(e.value, row.policy_value[p]);
                    let sample = arbolearn::root::Selection::Sample;
                    assert_eq!(
                        Some(e.probability),
                        sample.probability(row.improved.iter().copied(), a)
                    );
                    value += row.improved[a] * e.q;
                }
            }
            if row.action.is_some() {
                assert!((row.policy_value[p] - value).abs() < 1e-12);
            }
        }
    }
    assert_eq!(dense.action_estimate(6, 1, 0).unwrap().probability, 0.);
    assert_eq!(dense.action_estimate(6, 1, 2), None);
    assert_eq!(dense.action_estimate(6, 4, 0), None);
    assert_eq!(dense.action_estimate(12, 0, 0), None);
}

#[test]
fn actions_still_check_every_players_return_including_a_forced_move() {
    let mut live = State {
        player: 0,
        chance: false,
        value: vec![0., 0.],
        actions: vec![Some(Edge {
            child: 1,
            prior: 1.,
            reward: vec![1., f64::MAX],
            discount: 1.,
        })],
    };
    let terminal = State {
        value: vec![0., f64::MAX],
        actions: vec![None],
        ..live.clone()
    };
    let roots = [Root::new(1), Root::new(0), Root::new(0)];
    let cfg = Config {
        budget: 1,
        search_single_action: true,
        ..Default::default()
    };
    for valid in [true, false] {
        live.actions[0].as_mut().unwrap().reward[1] = if valid { 0. } else { f64::MAX };
        let table = Table::new(&[live.clone(), terminal.clone()]).unwrap();
        let expected = if valid {
            Ok(vec![-1, 0, 0])
        } else {
            Err(arbolearn_device::Error::Numerical { row: 1 })
        };
        assert_eq!(
            table.search_columns(&roots, cfg, 1).map(|r| r.action),
            expected
        );
        assert_eq!(table.search_actions(&roots, cfg, 3), expected);
        #[cfg(feature = "cuda")]
        assert_eq!(table.cuda(0).search_actions(&roots, cfg), expected);
    }
}

#[test]
fn a_failed_backup_never_supplies_the_next_action() {
    let mut roots = vec![Root::new(1); 51];
    roots.extend(vec![Root::new(0); 3]);
    let wide = tables::cycle(f64::MAX);
    let small = tables::cycle(f64::from(f32::MAX)).to_f32().unwrap();
    for (rule, root, max_depth, trace_decay) in [
        (
            Rule::Uct { c: 1.2 },
            Some(RootPolicy::Interior),
            Some(3),
            1.,
        ),
        (Rule::Puct { c: 1.25, fpu: 0.2 }, None, Some(1), 1.),
        (Rule::Tracking, None, None, 0.25),
    ] {
        let config = Config {
            budget: 64,
            rule,
            root,
            max_depth,
            trace_decay,
            ..Default::default()
        };
        let expected = Err(arbolearn_device::Error::Numerical { row: 51 });
        assert_eq!(wide.search_actions(&roots, config, 1), expected);
        assert_eq!(small.search_actions(&roots, config, 4), expected);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(wide.cuda(0).search_actions(&roots, config), expected);
            assert_eq!(small.cuda(0).search_actions(&roots, config), expected);
        }
    }
}
