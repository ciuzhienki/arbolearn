use arbolearn::rl::{
    Discrete, Policy, RunnerPool,
    mdp::{Branch, Mdp},
};
use arbolearn::rng::Rng;
use arbolearn_device::{Config, Error, Root, Table};
use arbolearn_envs::{FrozenLake, Task};

#[test]
fn noisy_search_is_independent_of_lane_order_and_batch_width() {
    let env = FrozenLake::default();
    let model = env.model().unwrap();
    let table = Table::from_mdp(&model, 0.97, None).unwrap();
    assert!(table.states() > model.states());
    let config = Config {
        budget: 29,
        gumbel_scale: 0.7,
        max_depth: Some(6),
        ..Default::default()
    };
    let mut pool = RunnerPool::new((12..16).map(|i| env.clone().runner(i))).unwrap();
    let mut lanes = Vec::new();
    pool.collect(&mut table.planner_parallel(config, 3), 32, &mut lanes)
        .unwrap();
    for (i, (rows, runner)) in lanes.iter().zip(pool.into_runners()).enumerate() {
        let mut scalar = env.clone().runner(12 + i as u64);
        let mut policy = table.planner(config);
        for record in rows {
            assert_eq!(record, &scalar.step(&mut policy).unwrap());
            assert_eq!(record.action, record.info.action.unwrap());
        }
        assert_eq!(scalar.state(), runner.unwrap().state());
    }
}

#[test]
fn a_mask_can_remove_slots_but_never_add_them_or_advance_rng_on_failure() {
    let model = FrozenLake::dry().model().unwrap();
    let table = Table::from_mdp(&model, 1.0, None).unwrap();
    let mut rng = Rng::new(11);
    let saved = rng.clone();
    let mut policy = table.planner(Config::default());
    let call = policy.act(&Discrete::new(0, [2]), &mut rng).unwrap();
    assert_eq!(call.action, 2);
    assert_eq!(call.info.visits, [0; 4]);
    assert_eq!(call.info.improved, [0.0, 0.0, 1.0, 0.0]);
    let mut noisy = table.planner(Config {
        gumbel_scale: 1.0,
        ..Default::default()
    });
    for view in [
        Discrete::new(0, []),
        Discrete::new(1, [0, 0]),
        Discrete::new(0, [4]),
        Discrete::new(5, [2]),
        Discrete::new(16, [3]),
    ] {
        assert_eq!(noisy.act(&view, &mut rng), Err(Error::Root { row: 0 }));
    }
    assert_eq!(rng, saved);
}

#[test]
fn chance_nodes_apply_reward_and_discount_once_and_ignore_terminal_estimates() {
    let mut keep = Branch::new(0.25, 0, 1.0);
    keep.discount = 0.5;
    let mdp = Mdp::new(
        0,
        vec![
            vec![
                vec![keep, Branch::new(0.75, 1, 2.0)],
                vec![Branch::new(1.0, 1, -1.0)],
            ],
            vec![vec![]; 2],
        ],
    )
    .unwrap();
    let table = Table::from_mdp(&mdp, 0.5, Some(&[4.0, 1024.0])).unwrap();
    let roots = [Root::new(0)];
    for depth in [1, 2] {
        let cfg = Config {
            budget: 32,
            max_depth: Some(depth),
            ..Default::default()
        };
        let one = table.search(&roots, cfg).unwrap();
        assert_eq!(one[0].action, Some(0));
        assert_eq!(one[0].qvalues, [vec![2.0], vec![-1.0]]);
        #[cfg(feature = "cuda")]
        {
            let gpu = table.cuda(0);
            let call = gpu
                .planner(cfg)
                .act(&Discrete::new(0, [0, 1]), &mut Rng::new(17))
                .unwrap();
            assert_eq!(call.action, 0);
            assert_eq!(call.info.qvalues, one[0].qvalues);
        }
    }
    assert_eq!(
        Table::from_mdp(&mdp, 0.5, Some(&[4.0])).unwrap_err(),
        Error::Dimensions
    );
    assert_eq!(
        Table::from_mdp(&mdp, f64::NAN, None).unwrap_err(),
        Error::Config
    );
}

#[test]
fn learned_priors_apply_only_to_legal_decisions_and_preserve_chance() {
    let mdp = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1.0, 1, 1.0)],
                vec![],
                vec![Branch::new(0.3, 1, -1.0), Branch::new(0.7, 1, 1.0)],
            ],
            vec![vec![]; 3],
        ],
    )
    .unwrap();
    let estimates = [0.4, 0.0];
    let build = |rows: &[Vec<f64>]| Table::from_mdp_with_policy(&mdp, 0.98, &estimates, rows);
    assert_eq!(build(&[]).err(), Some(Error::Dimensions));
    for row in [
        vec![0.0, 1.0],
        vec![0.0, 0.1, 0.9],
        vec![f64::NAN, 0.0, 0.0],
        vec![-0.1, 0.0, 0.0],
    ] {
        assert_eq!(
            build(&[row, vec![0.0; 3]]).err(),
            Some(Error::Model { state: 0 })
        );
    }
    let table = build(&[vec![1.0, 0.0, 3.0], vec![0.0; 3]]).unwrap();
    let config = Config {
        budget: 0,
        ..Default::default()
    };
    let batch = table.search(&[Root::new(0), Root::new(2)], config).unwrap();
    assert_eq!(batch[0].action, Some(2));
    assert_eq!(batch[0].improved, [0.25, 0.0, 0.75]);
    assert_eq!(batch[1].action, None);
    let cfg = Config {
        budget: 32,
        max_depth: Some(1),
        ..Default::default()
    };
    let after = table.search(&[Root::new(0)], cfg).unwrap();
    assert!((after[0].qvalues[2][0] - 0.4).abs() < 1e-10);
}

#[test]
fn reanalysis_uses_the_same_finite_model_and_target_slots() {
    use arbolearn::rl::planning::{FiniteModel, Planner};
    use arbolearn::rl::reanalyze;
    use arbolearn::search::Noise;

    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.25, 1, -1.0), Branch::new(0.75, 1, 2.0)],
                vec![],
                vec![Branch::new(1.0, 1, 0.5)],
            ],
            vec![vec![]; 3],
        ],
    )
    .unwrap();
    let learned = FiniteModel::with_policy(
        &model,
        0.95,
        &[0.25, 12.0],
        &[vec![1.0, 0.0, 0.5], vec![0.0; 3]],
    )
    .unwrap();
    let table = Table::from_finite(&learned).unwrap();
    let mut host = Planner::new(learned, 37);
    host.spec.noise = Noise::Zero;

    let views = [
        Discrete::new(0, [2, 0]),
        Discrete::new(0, [2]),
        Discrete::new(0, [0]),
    ];
    for search_single_action in [false, true] {
        host.config.search_single_action = search_single_action;
        let config = Config {
            budget: 37,
            search_single_action,
            ..Default::default()
        };
        let roots = (0..21).map(|i| (i as u64, &views[i % 3]));
        let expected = reanalyze(&mut host.recurrent(), roots.clone()).unwrap();
        let actual = reanalyze(&mut table.planner_parallel(config, 3), roots.clone()).unwrap();
        let compare = |results: &[arbolearn::rl::Decision<usize, arbolearn_device::Outcome>]| {
            assert_eq!(expected.len(), results.len());
            for (target, row) in expected.iter().zip(results) {
                assert_eq!(target.action, row.action);
                let mut slots = [0.0; 3];
                for &(a, p) in &target.info.policy {
                    slots[a] = p;
                }
                for (a, b) in slots.iter().zip(&row.info.improved) {
                    assert!((a - b).abs() < 2e-6);
                }
                assert!((target.info.value.unwrap() - row.info.policy_value[0]).abs() < 2e-6);
            }
        };
        compare(&actual);
        assert_eq!(
            actual[1].info.visits,
            [0, 0, if search_single_action { 37 } else { 0 }]
        );
        assert_eq!(
            actual[1].info.policy_value,
            [if search_single_action { 0.5 } else { 0.25 }]
        );
        #[cfg(feature = "cuda")]
        compare(&reanalyze(&mut table.cuda(0).planner(config), roots).unwrap());
    }
}

#[test]
fn refresh_the_taken_action_across_cuts_on_each_backend() {
    use arbolearn::rl::{
        ActionEvaluator, ActionQuery, End, Step, Transition,
        planning::{FiniteModel, Planner},
        returns::{TraceConfig, reanalyze_returns},
    };
    use arbolearn::search::Noise;
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 2.)], vec![Branch::new(1., 1, 1.)]],
            vec![vec![Branch::new(1., 2, 5.)], vec![Branch::new(1., 2, 3.)]],
            vec![vec![]; 2],
        ],
    )
    .unwrap();
    let obs = |state| Discrete::new(state, [0, 1]);
    let mut cut = Step::new(obs(1), 1.);
    cut.end = End::Truncated;
    let rows = [
        Transition {
            observation: obs(0),
            action: 1,
            info: 0.25,
            next: cut,
        },
        Transition {
            observation: obs(0),
            action: 0,
            info: 1.,
            next: Step::new(obs(1), 2.),
        },
        // A real reward need not match the predictor.
        Transition {
            observation: obs(1),
            action: 1,
            info: 0.75,
            next: Step::terminal(Discrete::new(2, []), -8.),
        },
    ];
    let model = FiniteModel::new(&mdp, 0.9, None).unwrap();
    let table = Table::from_finite(&model).unwrap();
    let mut host = Planner::new(model, 12);
    host.spec.noise = Noise::Zero;
    let config = Config {
        budget: 12,
        ..Default::default()
    };
    let cfg = TraceConfig {
        gamma: 0.9,
        lambda: 0.85,
        ..Default::default()
    };
    let check = |planner: arbolearn_device::Planner<'_>| {
        let queries = [ActionQuery {
            seed: 1,
            observation: &rows[2].observation,
            action: Some(&1),
        }];
        let mut teacher = planner.for_player(0);
        let estimate = teacher.evaluate_actions(&queries).unwrap()[0];
        assert_eq!(estimate.q, 3.);
        assert_eq!(
            planner.for_player(1).evaluate_actions(&queries),
            Err(Error::Config)
        );
        let masked = Discrete::new(1, [0]);
        assert_eq!(
            teacher.evaluate_actions(&[ActionQuery {
                seed: 1,
                observation: &masked,
                action: Some(&1)
            }]),
            Err(Error::Root { row: 0 })
        );
        let mut fresh = host.clone();
        for retrace in [false, true] {
            let behavior = |&p: &f64| retrace.then_some(p);
            let expected = reanalyze_returns(&rows, &mut fresh.recurrent(), cfg, behavior).unwrap();
            let actual = reanalyze_returns(&rows, &mut teacher, cfg, behavior).unwrap();
            assert_eq!(actual[2], -8.);
            assert!((actual[0] - (1. + cfg.gamma * estimate.value)).abs() < 1e-12);
            let p = estimate.probability;
            let c = cfg.lambda * if retrace { (p / 0.75).min(1.) } else { p };
            assert!(
                (actual[1] - (2. + cfg.gamma * (estimate.value + c * (-8. - estimate.q)))).abs()
                    < 1e-12
            );
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 2e-6, "{a} and {b}");
            }
        }
    };
    check(table.planner_parallel(config, 2));
    #[cfg(feature = "cuda")]
    check(table.cuda(0).planner(config));
}

#[test]
fn reanalysis_cancels_a_shared_potential_on_real_and_simulated_steps() {
    use arbolearn::rl::{
        End, Step, Transition,
        planning::{FiniteModel, LambdaModel, Planner, PotentialModel},
        returns::{TraceConfig, reanalyze_advantages},
    };
    use arbolearn::search::Noise;

    let mdp = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.25, 1, 2.), Branch::new(0.75, 2, -2.)],
                vec![Branch::new(1., 1, 1.)],
            ],
            vec![vec![Branch::new(1., 2, 5.)], vec![Branch::new(1., 2, 3.)]],
            vec![vec![]; 2],
        ],
    )
    .unwrap();
    let gamma = 0.75;
    let model = FiniteModel::new(&mdp, gamma, Some(&[1., 4., 0.])).unwrap();
    // The afterstate is never seen by the real agent. Its baseline must cancel too.
    let phi = [[2.], [-3.], [0.], [8.]];
    let potential = |&s: &usize| phi[s][0];
    let table = Table::from_finite(&model).unwrap();
    let centered = table.clone().with_potential(&phi).unwrap();
    let config = Config {
        budget: 12,
        trace_decay: 0.5,
        ..Default::default()
    };
    let mut host = Planner::new(
        LambdaModel::new(PotentialModel::new(model, potential), config.trace_decay).unwrap(),
        config.budget,
    );
    host.spec.noise = Noise::Zero;

    let row = |s, action, next| Transition {
        observation: Discrete::new(s, [0, 1]),
        action,
        info: 0.5,
        next,
    };
    let arrive = Step::new(Discrete::new(1, [0, 1]), 2.);
    let mut cut = arrive.clone();
    cut.end = End::Truncated;
    let rows = [
        row(0, 0, cut),
        row(0, 0, arrive),
        row(1, 1, Step::terminal(Discrete::new(2, []), -8.)),
    ];
    let shaped = rows.clone().map(|mut r| {
        r.next.reward = r
            .next
            .backup(gamma)
            .shaped(
                potential(&r.observation.state),
                potential(&r.next.observation.state),
            )
            .reward;
        r
    });
    let original = table.planner(config);
    let shifted = centered.planner(config);
    let mut original = original.for_player(0);
    let mut shifted = shifted.for_player(0);
    for lambda in [0., 0.85, 1.] {
        let cfg = TraceConfig {
            gamma,
            lambda,
            ..Default::default()
        };
        for retrace in [false, true] {
            let behavior = |&p: &f64| retrace.then_some(p);
            let a = reanalyze_advantages(&rows, &mut original, cfg, behavior).unwrap();
            let b = reanalyze_advantages(&shaped, &mut shifted, cfg, behavior).unwrap();
            let c = reanalyze_advantages(&shaped, &mut host.recurrent(), cfg, behavior).unwrap();
            for (i, input) in rows.iter().enumerate() {
                let expected = a[i].target - potential(&input.observation.state);
                for actual in [b[i], c[i]] {
                    assert!((actual.target - expected).abs() < 1e-10);
                    assert!((actual.advantage - a[i].advantage).abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn known_chance_means_survive_partial_coverage_on_both_backends() {
    use arbolearn::rl::planning::FiniteModel;
    let mdp = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.75, 1, -1.), Branch::new(0.25, 1, 11.)],
                vec![Branch::new(1., 1, 1.)],
            ],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let raw = Table::from_mdp(&mdp, 1., None).unwrap();
    let centered = raw.clone().center_chance().unwrap();
    let finite = FiniteModel::new(&mdp, 1., None)
        .unwrap()
        .center_chance()
        .unwrap();
    let compiled = Table::from_finite(&finite).unwrap();
    let roots = [Root::new(0)];
    for budget in [2, 4, 6, 8] {
        let cfg = Config {
            budget,
            ..Default::default()
        };
        let unchanged = raw.search(&roots, cfg).unwrap();
        let result = centered.search(&roots, cfg).unwrap();
        assert_eq!(result, compiled.search(&roots, cfg).unwrap());
        assert_eq!(result[0].action, Some(0));
        assert_eq!(result[0].qvalues, [vec![2.], vec![1.]]);
        assert_eq!(
            unchanged[0].action,
            Some(usize::from(matches!(budget, 4 | 6)))
        );
        #[cfg(feature = "cuda")]
        assert_eq!(centered.cuda(0).search(&roots, cfg).unwrap(), result);
    }
}
