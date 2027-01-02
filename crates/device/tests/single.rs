//! Single-precision trees must make their own decisions, including the first shortlist.

use arbolearn_device::{Config, Edge, Error, F32Table, Root, RootPolicy, Rule, State, Table};

#[path = "single/planner.rs"]
mod planner;
#[path = "search/predictions.rs"]
mod predictions;
#[path = "single/recurrent.rs"]
mod recurrent;

fn payoff(value: f64, prior: f64) -> Option<Edge> {
    Some(Edge {
        child: 0,
        prior,
        reward: vec![value],
        discount: 0.,
    })
}

fn state(actions: Vec<Option<Edge>>) -> State {
    State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions,
    }
}

#[test]
fn a_tiny_prior_keeps_the_normalized_policy_tail_and_its_return() -> Result<(), Error> {
    // Include the smallest positive prior. The selected action alone cannot reveal a device that flushed the prior to zero.
    for prior in [1e-35_f32, f32::from_bits(1)] {
        let p = f64::from(prior);
        let model = Table::new(&[state(vec![payoff(0., p), payoff(-1., 1.)])])?;
        let roots = [Root::new(0)];
        let cfg = Config {
            budget: 2000,
            root: Some(RootPolicy::Halving { candidates: 2 }),
            max_depth: Some(1),
            transform: arbolearn_device::Transform::Gumbel,
            gumbel_scale: 0.,
            ..Config::default()
        };
        // Both candidates have 1000 visits. The score gap is -105, whose exponential alone rounds to zero in single precision.
        let tail = (-105_f64).exp();
        let expected = tail / (p + tail);
        let check = |row: &arbolearn_device::Outcome| {
            assert_eq!(row.visits, [1000, 1000]);
            assert_eq!(row.action, Some(0));
            assert!((row.improved[1] / expected - 1.).abs() < 2e-6);
            assert!((row.policy_value[0] / expected + 1.).abs() < 2e-6);
        };
        check(&model.search(&roots, cfg)?[0]);
        let single = model.to_f32()?;
        check(&single.search(&roots, cfg)?[0]);
        #[cfg(feature = "cuda")]
        check(&single.cuda(0).search(&roots, cfg)?[0]);
    }
    Ok(())
}

#[test]
fn single_child_decisions_and_chance_nodes_keep_the_same_root_tie() -> Result<(), Error> {
    // Both branches predict 2, then deliver the next f32 above -1 on
    // every visit. After two payoffs the numerator is still positive.
    let q = f64::from((-1.0_f32).next_up());
    let (model, cfg, pair) = predictions::pair(2., q, 6)?;
    let mut roots = Vec::from(pair);
    let counts = [0, 1, 2, 5];
    for n in counts {
        for node in [2, 3] {
            let mut root = Root::new(node);
            root.budget = Some(n);
            roots.push(root);
        }
    }
    let check = |rows: &[arbolearn_device::Outcome], single: bool| {
        let mean = |count| {
            let n = f64::from(count);
            let value = (2. + n * q) / (1. + n);
            if single {
                f64::from(value as f32)
            } else {
                value
            }
        };
        let root = &rows[0];
        let tied = mean(2);
        assert!(tied > 0.);
        assert_eq!(root.visits, [3, 3]);
        assert_eq!(root.qvalues, [vec![tied], vec![tied]]);
        assert_eq!(root.action, Some(0));
        assert_eq!(rows[1].qvalues, [vec![tied], vec![0.]]);
        assert_eq!(rows[1].action, Some(0));
        for (i, count) in counts.into_iter().enumerate() {
            let decision = &rows[2 + 2 * i];
            let chance = &rows[3 + 2 * i];
            assert_eq!(decision.visits, [count, 0]);
            assert_eq!(chance.visits, decision.visits);
            assert_eq!(decision.value, [mean(count)]);
            assert_eq!(chance.value, decision.value);
            assert_eq!(decision.policy_value, [if count == 0 { 2. } else { q }]);
            assert_eq!(chance.policy_value, decision.policy_value);
        }
    };
    let compact = model.to_f32()?;
    check(&model.search(&roots, cfg)?, false);
    check(&compact.search(&roots, cfg)?, true);
    #[cfg(feature = "cuda")]
    {
        check(&model.cuda(0).search(&roots, cfg)?, false);
        check(&compact.cuda(0).search(&roots, cfg)?, true);
    }
    Ok(())
}

#[test]
fn rounding_can_change_a_cached_shortlist_without_changing_the_source() {
    let mut actions = vec![None; 25];
    actions[2] = payoff(1., 1.);
    actions[3] = payoff(1., 1. + 1e-10);
    actions[4] = payoff(10., 0.);
    let table = Table::new(&[state(actions)]).unwrap();
    let roots = vec![Root::new(0); 19];
    let config = Config {
        budget: 1,
        root: Some(RootPolicy::Halving { candidates: 1 }),
        ..Default::default()
    };
    let wide = table.search_columns(&roots, config, 1).unwrap();
    assert_eq!(wide.action, [3; 19]);
    let compact = table.to_f32().unwrap();
    assert_eq!(
        (compact.states(), compact.actions(), compact.players()),
        (1, 25, 1)
    );
    let narrow = compact.search_columns(&roots, config, 3).unwrap();
    assert_eq!(narrow.action, [2; 19]);
    assert_eq!(
        compact.search_actions(&roots, config, 1).unwrap(),
        narrow.action
    );
    assert_eq!(table.search_columns(&roots, config, 3).unwrap(), wide);

    let mut masked = roots;
    masked[7].exclude = vec![2];
    masked[10].exclude = vec![3, 2];
    let batch = compact.search(&masked, config).unwrap();
    assert_eq!(batch[7].action, Some(3));
    assert_eq!(batch[10].action, Some(4));
    assert_eq!(batch, compact.search_parallel(&masked, config, 4).unwrap());
}

fn positions(chance: bool) -> Vec<State> {
    let mut rows = Vec::new();
    for stones in 0..16 {
        for player in 0..2 {
            let black = if stones == 0 {
                2. * player as f64 - 1.
            } else {
                0.
            };
            let actions = (1..=2)
                .map(|take| {
                    (stones >= take).then(|| Edge {
                        child: 2 * (stones - take) + (1 - player),
                        prior: 1.,
                        reward: vec![0., 0.],
                        discount: 1.,
                    })
                })
                .collect();
            rows.push(State {
                player,
                chance: chance && stones == 3,
                value: vec![black, -black],
                actions,
            });
        }
    }
    rows
}

fn takeaway(chance: bool) -> Table {
    Table::new(&positions(chance)).unwrap()
}

#[test]
fn direct_model_preparation_keeps_all_decisions_and_predictions() {
    for chance in [false, true] {
        let rows = positions(chance);
        let direct = F32Table::new(&rows).unwrap().with_compensated_backups();
        let expected = Table::new(&rows)
            .unwrap()
            .to_f32()
            .unwrap()
            .with_compensated_backups();
        let roots = (0..rows.len()).map(Root::new).collect::<Vec<_>>();
        let cfg = Config {
            budget: 63,
            ..Config::default()
        };
        let columns = expected.search_columns(&roots, cfg, 1).unwrap();
        assert_eq!(direct.search_columns(&roots, cfg, 3).unwrap(), columns);
        #[cfg(feature = "cuda")]
        assert_eq!(
            direct.cuda(0).search_columns(&roots, cfg).unwrap(),
            expected.cuda(0).search_columns(&roots, cfg).unwrap()
        );
    }
}

#[test]
fn equal_rational_returns_preserve_a_true_tie_after_62_visits() {
    let table = takeaway(false);
    let roots = [Root::new(18)];
    let config = Config {
        budget: 62,
        ..Default::default()
    };
    let single = table.to_f32().unwrap();
    let online = single.search(&roots, config).unwrap();
    let careful = single.with_compensated_backups();
    let tied = careful.search(&roots, config).unwrap();
    assert_eq!(online[0].visits, [31, 31]);
    assert_ne!(online[0].qvalues[0], online[0].qvalues[1]);
    assert_eq!(tied[0].visits, [31, 31]);
    let q = f64::from(1.0_f32 / 31.);
    assert_eq!(tied[0].qvalues, [vec![q, -q], vec![q, -q]]);
    let next = Config {
        budget: 63,
        ..config
    };
    assert_eq!(careful.search(&roots, next).unwrap()[0].visits, [32, 31]);
    assert_eq!(table.search(&roots, next).unwrap()[0].visits, [32, 31]);
}

#[test]
fn precision_change_checks_support_and_range_before_use() {
    for edge in [payoff(f64::MAX, 1.), payoff(0., 1e-100)] {
        let rows = [state(vec![None; 2]), state(vec![edge, payoff(0., 1.)])];
        let table = Table::new(&rows).unwrap();
        assert_eq!(F32Table::new(&rows).unwrap_err(), Error::Model { state: 1 });
        assert_eq!(table.to_f32().unwrap_err(), Error::Model { state: 1 });
    }
    let limit = f64::from(f32::MAX);
    let positive = Some(Edge {
        child: 0,
        prior: 1.,
        reward: vec![limit],
        discount: 1.,
    });
    let model = Table::new(&[state(vec![positive; 2]), state(vec![None; 2])]).unwrap();
    let compact = model.to_f32().unwrap();
    let mut roots = vec![Root::new(1); 26];
    roots.push(Root::new(0));
    let config = Config {
        budget: 12,
        ..Default::default()
    };
    for workers in [1, 4] {
        assert_eq!(
            compact.search_columns(&roots, config, workers).err(),
            Some(Error::Numerical { row: 26 })
        );
    }
    assert_eq!(
        compact
            .search(
                &roots,
                Config {
                    rule: Rule::Uct { c: f64::MAX },
                    ..config
                }
            )
            .err(),
        Some(Error::Config)
    );
}

#[test]
fn both_modes_reproduce_mixed_budgets_masks_and_noise_across_workers() {
    let mut roots = (0..39).map(|i| Root::new(2 * (i % 16))).collect::<Vec<_>>();
    for (i, row) in roots.iter_mut().enumerate() {
        row.budget = Some(i as u32);
        if i % 4 == 3 {
            row.exclude = vec![1];
        }
        if i % 3 == 0 {
            row.seed = Some(i as u64);
        }
    }
    for chance in [false, true] {
        let single = takeaway(chance).to_f32().unwrap();
        for model in [single.clone(), single.with_compensated_backups()] {
            for rule in [
                Rule::Tracking,
                Rule::Uct { c: 1.2 },
                Rule::Puct { c: 1.1, fpu: 0.5 },
            ] {
                let cfg = Config {
                    budget: 40,
                    rule,
                    gumbel_scale: 0.5,
                    seed: 13,
                    trace_decay: 0.7,
                    ..Default::default()
                };
                let one = model.search_columns(&roots, cfg, 1).unwrap();
                assert_eq!(model.search_columns(&roots, cfg, 3).unwrap(), one);
                assert_eq!(model.search_actions(&roots, cfg, 4).unwrap(), one.action);
                assert!(
                    one.qvalues
                        .iter()
                        .chain(&one.value)
                        .all(|&x| x.is_finite() && x == f64::from(x as f32))
                );
            }
        }
    }
}

#[test]
fn every_integer_payoff_prefix_recovers_the_double_precision_decisions() {
    let table = takeaway(false);
    let single = table.to_f32().unwrap();
    let stable = single.clone().with_compensated_backups();
    let roots = (8..16)
        .flat_map(|stones| {
            (0..=128).map(move |budget| {
                let mut r = Root::new(2 * stones);
                r.budget = Some(budget);
                r
            })
        })
        .collect::<Vec<_>>();
    let cfg = Config {
        budget: 128,
        ..Default::default()
    };
    let expected = table.search_columns(&roots, cfg, 2).unwrap();
    let raw = single.search_columns(&roots, cfg, 2).unwrap();
    let fixed = stable.search_columns(&roots, cfg, 2).unwrap();
    assert_ne!(raw.action, expected.action);
    assert_ne!(raw.visits, expected.visits);
    assert_eq!(expected.action, fixed.action);
    assert_eq!(expected.visits, fixed.visits);
    for (x, y) in expected.value.iter().zip(&fixed.value) {
        assert!((x - y).abs() < 1e-6);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_f32_reuses_the_graph_and_refreshes_residuals_in_a_reused_workspace() {
    let roots = (0..17)
        .map(|i| Root::new(16 + 2 * (i % 8)))
        .collect::<Vec<_>>();
    let cfg = Config {
        budget: 63,
        ..Default::default()
    };
    let table = takeaway(false);
    let single = table.to_f32().unwrap();
    let fixed = single.clone().with_compensated_backups();
    let expected = fixed.search_columns(&roots, cfg, 1).unwrap();
    let resident = table.cuda(0).to_f32().unwrap().with_compensated_backups();
    let mut search = resident.prepare(&roots, cfg).unwrap();
    let compact = single.cuda(0).prepare(&roots, cfg).unwrap().tree_bytes();
    assert!(search.tree_bytes() > compact);
    assert!(search.tree_bytes() < table.cuda(0).prepare(&roots, cfg).unwrap().tree_bytes());
    for _ in 0..2 {
        let got = search.run_columns().unwrap();
        assert_eq!(got.action, expected.action);
        assert_eq!(search.run_actions().unwrap(), got.action);
        assert_eq!(got.visits, expected.visits);
        for (x, y) in got.qvalues.iter().zip(&expected.qvalues) {
            assert!((x - y).abs() < 1e-6);
        }
        assert_eq!(
            got,
            resident.search_columns_bounded(&roots, cfg, 5).unwrap()
        );
        assert_eq!(
            got.action,
            resident.search_actions_bounded(&roots, cfg, 3).unwrap()
        );
    }
    let one = Config {
        max_depth: Some(1),
        ..cfg
    };
    assert_eq!(
        resident.prepare(&roots, one).unwrap().tree_bytes(),
        single.cuda(0).prepare(&roots, one).unwrap().tree_bytes()
    );
    let chance = takeaway(true).to_f32().unwrap();
    let light = chance.cuda(0).prepare(&roots, cfg).unwrap().tree_bytes();
    let heavy = chance.with_compensated_backups().into_cuda(0);
    assert_eq!(light, heavy.prepare(&roots, cfg).unwrap().tree_bytes());
}
