//! The acting coordinate chooses the distribution. All reward coordinates use it.

use arbolearn::rl::{ActionEvaluator, ActionQuery, Discrete, Policy, planning::Play, reanalyze};
use arbolearn::rng::Rng;
use arbolearn::root::Rule;
use arbolearn::utility::{ActionEstimate, GeneralSum, ZeroSum};
use arbolearn_device::{Config, Edge, Error, Planner, State, Table};

fn model() -> Table {
    let edge = |a, b| {
        Some(Edge {
            prior: 1.,
            reward: vec![a, b],
            child: 2,
            discount: 0.,
        })
    };
    let root = |player| State {
        player,
        chance: false,
        value: vec![0., 0.],
        actions: vec![edge(3., 2.), edge(-1., 6.), edge(100., 100.)],
    };
    Table::new(&[
        root(0),
        root(1),
        State {
            player: 0,
            chance: false,
            value: vec![0., 0.],
            actions: vec![None; 3],
        },
    ])
    .unwrap()
}

fn check(mut policy: Planner<'_>) {
    let a = Discrete::new(0, [0, 1]);
    let b = Discrete::new(1, [1, 0]);
    let queries = [
        ActionQuery {
            seed: 77,
            observation: &a,
            action: Some(&1),
        },
        ActionQuery {
            seed: 91,
            observation: &b,
            action: Some(&1),
        },
    ];
    let original = reanalyze(&mut policy, [(77, &a), (91, &b)]).unwrap();
    let mut policy = policy.with_rule(Rule::EpsilonGreedy(0.5));
    let changed = reanalyze(&mut policy, [(77, &a), (91, &b)]).unwrap();
    assert_eq!(changed[0].info.improved, [0.75, 0.25, 0.]);
    assert_eq!(changed[1].info.improved, [0.25, 0.75, 0.]);
    assert_eq!(changed[0].info.policy_value, [2., 3.]);
    assert_eq!(changed[1].info.policy_value, [0., 5.]);
    for (x, y) in original.iter().zip(&changed) {
        assert_eq!(x.action, y.action);
        assert_eq!(x.info.action, y.info.action);
        assert_eq!(x.info.visits, y.info.visits);
        assert_eq!(x.info.value, y.info.value);
        assert_eq!(x.info.qvalues, y.info.qvalues);
    }
    let joint: Vec<ActionEstimate<GeneralSum<2>>> = policy.evaluate_actions(&queries).unwrap();
    assert_eq!(joint[0].value, GeneralSum([2., 3.]));
    assert_eq!(joint[1].value, GeneralSum([0., 5.]));
    assert_eq!(joint[0].q, GeneralSum([-1., 6.]));
    assert_eq!(joint[1].q, joint[0].q);
    assert_eq!([joint[0].probability, joint[1].probability], [0.25, 0.75]);
    let scalar: Result<Vec<ActionEstimate>, _> = policy.evaluate_actions(&queries);
    assert_eq!(scalar, Err(Error::Dimensions));
    let fixed_sum: Result<Vec<ActionEstimate<ZeroSum>>, _> = policy.evaluate_actions(&queries);
    assert_eq!(fixed_sum, Err(Error::Root { row: 0 }));
    for player in 0..2 {
        let estimates = policy
            .for_player(player)
            .evaluate_actions(&queries)
            .unwrap();
        for (estimate, decision) in estimates.iter().zip(&changed) {
            assert_eq!(*estimate, decision.info.action_estimate(1, player).unwrap());
        }
    }
    policy.play = Play::Mode;
    let mut mode_rng = Rng::new(91);
    let mut expected_rng = mode_rng.clone();
    expected_rng.next_u64(); // Only the tree noise seed.
    let mode = policy.act(&b, &mut mode_rng).unwrap();
    assert_eq!(mode.action, 1);
    assert_eq!(mode.info, changed[1].info);
    assert_eq!(mode_rng, expected_rng);
    policy.play = Play::Improved;
    let draws = reanalyze(&mut policy, [(77, &a), (91, &b)]).unwrap();
    for ((seed, obs), decision) in [(77, &a), (91, &b)].into_iter().zip(draws) {
        let mut rng = Rng::new(seed);
        let mut expected = rng.clone();
        expected.next_u64(); // Gumbel noise.
        let slot = expected.weighted_index(decision.info.improved.iter().copied());
        let scalar = policy.act(obs, &mut rng).unwrap();
        assert_eq!(slot, Some(decision.action));
        assert_eq!(scalar, decision);
        assert_eq!(rng, expected);
    }
    let mut rng = Rng::new(55);
    let saved = rng.clone();
    let single = Discrete::new(0, [1]);
    assert_eq!(policy.act(&single, &mut rng), Err(Error::Root { row: 0 }));
    assert_eq!(rng, saved);
    let query = ActionQuery {
        seed: 0,
        observation: &single,
        action: Some(&1),
    };
    assert_eq!(
        policy.for_player(1).evaluate_actions(&[query]),
        Err(Error::Root { row: 0 })
    );
    let mut imitation = policy.with_target(arbolearn::rl::planning::Target::Recommended);
    let forced = imitation.act(&single, &mut rng).unwrap();
    assert_eq!(forced.info.improved, [0., 1., 0.]);
    assert_eq!(forced.info.policy_value, forced.info.qvalues[1]);
    let q = imitation.for_player(1).evaluate_actions(&[query]).unwrap();
    assert_eq!(q[0].probability, 1.);
    assert_eq!(q[0].q, q[0].value);
    let replay = reanalyze(&mut imitation, [(77, &a), (91, &b)]).unwrap();
    for (old, new) in original.iter().zip(replay) {
        assert_eq!(old.action, new.action);
        assert_eq!(old.info.visits, new.info.visits);
        assert_eq!(new.info.improved[new.action], 1.);
        assert_eq!(new.info.policy_value, new.info.qvalues[new.action]);
    }
}

#[test]
fn allocation_and_play_are_independent_of_the_training_rule() {
    let table = model();
    let cfg = Config {
        budget: 12,
        gumbel_scale: 0.5,
        ..Default::default()
    };
    check(table.planner(cfg));
    check(table.planner_parallel(cfg, 2));
    #[cfg(feature = "cuda")]
    check(table.cuda(0).planner(cfg));
}

#[test]
fn reject_unvisited_queries_even_when_other_actions_have_scores() {
    let table = model();
    let cfg = Config {
        budget: 1,
        ..Default::default()
    };
    let obs = Discrete::new(0, [0, 1]);
    let mut policy = table.planner(cfg).with_rule(Rule::GREEDY);
    let out = policy.act(&obs, &mut Rng::new(55)).unwrap().info;
    let other = out.visits.iter().position(|&n| n == 0).unwrap();
    assert!(other < 2);
    let query = ActionQuery {
        seed: 55,
        observation: &obs,
        action: Some(&other),
    };
    assert_eq!(
        policy.for_player(0).evaluate_actions(&[query]),
        Err(Error::Root { row: 0 })
    );
    let mut policy = table
        .planner(Config {
            search_single_action: true,
            ..cfg
        })
        .with_rule(Rule::Visits);
    let obs = Discrete::new(1, [1]);
    let out = policy.act(&obs, &mut Rng::new(55)).unwrap();
    assert_eq!(out.info.policy_value, [-1., 6.]);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_snapshots_survive_tree_reuse_and_store_one_player() {
    let instance = model().into_cuda(0);
    let mut roots = (0..131)
        .map(|row| arbolearn_device::Root::new(row % 2))
        .collect::<Vec<_>>();
    for (i, root) in roots.iter_mut().enumerate() {
        if i % 3 == 0 {
            root.exclude.push(2);
        }
        root.budget = Some(2 + (i % 9) as u32);
    }
    let cfg = Config {
        budget: 10,
        ..Config::default()
    };
    let mut batch = instance.prepare(&roots, cfg).unwrap();
    assert!(matches!(batch.run_roots(2), Err(Error::Dimensions)));
    let mut first = batch.run_roots(0).unwrap();
    let mut second = batch.run_roots(1).unwrap();
    let host = batch.run_columns().unwrap();
    drop(batch);
    drop(instance);
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Boltzmann(0.75),
        Rule::EpsilonGreedy(0.2),
        Rule::Elite(1),
    ] {
        for (player, device) in [(0, &mut first), (1, &mut second)] {
            let expected = host.targets_with(player, rule).unwrap();
            let actual = device.run(rule).unwrap();
            assert_eq!(expected.actions, actual.actions);
            assert_eq!(actual.value, device.values(rule).unwrap());
            for (x, y) in actual
                .policy
                .iter()
                .chain(&actual.value)
                .zip(expected.policy.iter().chain(&expected.value))
            {
                assert!((x - y).abs() < 1e-12);
            }
        }
    }
    roots[5].budget = Some(0);
    let instance = model().into_cuda(0);
    let mut batch = instance.prepare(&roots, cfg).unwrap();
    assert!(matches!(batch.run_roots(0), Err(Error::Root { row: 5 })));
}

#[test]
fn exactly_equal_supported_scores_give_that_score_without_rounding_a_tie_away() {
    use arbolearn_device::RootScores;
    let inputs = [0.1, 1., 1f64.next_up(), -0.125, f64::MAX, f64::from_bits(1)];
    for n in [6, 11, 151] {
        let q = RootScores {
            actions: n + 1,
            scores: inputs
                .into_iter()
                .flat_map(|v| std::iter::repeat_n(v, n).chain([0.]))
                .collect(),
            visits: vec![1; inputs.len() * (n + 1)],
            eligible: (0..inputs.len() * (n + 1))
                .map(|i| i % (n + 1) != n)
                .collect(),
        };
        #[cfg(feature = "cuda")]
        let mut gpu = arbolearn_device::cuda::CudaRootBatch::from_scores(
            q.actions,
            &q.scores,
            Some(&q.visits),
            Some(&q.eligible),
            0,
        )
        .unwrap();
        for rule in [
            Rule::Visits,
            Rule::EpsilonGreedy(0.37),
            Rule::Elite(n / 2),
            Rule::Boltzmann(1.),
        ] {
            assert_eq!(q.values(rule, 2).unwrap(), inputs, "{n} {rule:?}");
            assert_eq!(q.targets(rule, 2).unwrap().value, inputs);
            #[cfg(feature = "cuda")]
            {
                assert_eq!(gpu.values(rule).unwrap(), inputs, "GPU {n} {rule:?}");
                assert_eq!(gpu.run(rule).unwrap().value, inputs);
            }
        }
    }
}

#[test]
fn a_single_planner_refreshes_returns_in_every_coordinate() {
    use arbolearn::rl::{
        Step, Transition,
        returns::{TraceConfig, bootstrap_returns, reanalyze_returns, reanalyze_vtrace},
    };
    let table = model();
    let cfg = Config {
        budget: 12,
        ..Config::default()
    };
    let first = Discrete::new(0, [0, 1]);
    let second = Discrete::new(1, [1, 0]);
    let rows = [
        Transition {
            observation: first,
            action: 1,
            info: 0.5,
            next: Step::new(second.clone(), GeneralSum([2., -3.])),
        },
        Transition {
            observation: second,
            action: 1,
            info: 0.5,
            next: Step::terminal(Discrete::new(2, []), GeneralSum([-2., 12.])),
        },
    ];
    let check = |planner: Planner<'_>| {
        let mut policy = planner.with_rule(Rule::EpsilonGreedy(0.5));
        let td =
            bootstrap_returns(rows.iter().map(|r| &r.next), &mut policy, 1., 77, None).unwrap();
        assert_eq!(td, [GeneralSum([2., 2.]), GeneralSum([-2., 12.])]);
        for batch_limit in [None, std::num::NonZeroUsize::new(1)] {
            let trace = TraceConfig {
                batch_limit,
                ..TraceConfig::default()
            };
            let tree = reanalyze_returns(&rows, &mut policy, trace, |_| None).unwrap();
            assert_eq!(tree, [GeneralSum([1.25, 6.5]), GeneralSum([-2., 12.])]);
            let off = reanalyze_vtrace(&rows, &mut policy, trace, |p| *p).unwrap();
            assert_eq!(off[0].target, GeneralSum([1., 6.]));
            assert_eq!(off[0].advantage, GeneralSum([-1., 3.]));
            assert_eq!(off[1].target, GeneralSum([-2., 12.]));
            assert_eq!(off[1].advantage, GeneralSum([-2., 7.]));
        }
    };
    check(table.planner_parallel(cfg, 2));
    #[cfg(feature = "cuda")]
    check(table.cuda(0).planner(cfg));

    let roots = [0, 1].map(|i| {
        let mut r = arbolearn_device::Root::new(i);
        r.exclude = vec![2];
        r
    });
    let root = Rule::EpsilonGreedy(0.5);
    let trace = TraceConfig::default();
    let check_snapshot = |columns: &arbolearn_device::Columns| {
        let mut snapshot = columns
            .freeze_visited::<GeneralSum<2>>(&[0, 1], root)
            .unwrap();
        for retrace in [false, true] {
            let correction = |p: &f64| retrace.then_some(*p);
            let actual = reanalyze_returns(&rows, &mut snapshot, trace, correction).unwrap();
            let expected = reanalyze_returns(
                &rows,
                &mut table.planner(cfg).with_rule(root),
                trace,
                correction,
            )
            .unwrap();
            assert_eq!(actual, expected);
        }
        assert!(columns.freeze_visited::<GeneralSum<2>>(&[0], root).is_err());
        assert!(columns.freeze_visited::<ZeroSum>(&[0, 1], root).is_err());
        assert!(columns.freeze_visited::<f64>(&[0, 1], root).is_err());
    };
    let live = reanalyze_vtrace(&rows, &mut table.planner(cfg).with_rule(root), trace, |p| {
        *p
    })
    .unwrap();
    for depth in [None, Some(1)] {
        let cfg = Config {
            max_depth: depth,
            ..cfg
        };
        let mut forest = table.search_forest(&roots, cfg, 2).unwrap();
        check_snapshot(forest.columns());
        let labels = forest.targets(Rule::Visits, root).unwrap();
        drop(forest);
        let mut policy = labels.freeze::<GeneralSum<2>>().unwrap();
        assert_eq!(
            reanalyze_vtrace(&rows, &mut policy, trace, |p| *p).unwrap(),
            live
        );
        assert!(labels.freeze::<ZeroSum>().is_err());
        assert!(labels.freeze::<f64>().is_err());
        #[cfg(feature = "cuda")]
        {
            let mut gpu = table.cuda(0).search_forest(&roots, cfg).unwrap();
            check_snapshot(&gpu.columns().unwrap());
            let held = gpu.read_targets(Rule::Visits, root).unwrap();
            drop(gpu);
            let mut frozen = held.freeze::<GeneralSum<2>>().unwrap();
            assert_eq!(
                reanalyze_vtrace(&rows, &mut frozen, trace, |p| *p).unwrap(),
                live
            );
        }
    }
}

#[test]
fn scalar_labels_can_be_sampled_after_dropping_the_search() {
    let obs = Discrete::new(1, [0, 1]);
    let labels = arbolearn_device::TargetColumns::from_scores(
        2,
        &[1., 2., 3., 1.],
        None,
        None,
        Rule::GREEDY,
    )
    .unwrap();
    let mut policy = labels.freeze().unwrap();
    let decision = policy.act(&obs, &mut Rng::new(42)).unwrap();
    assert_eq!(decision.action, 0);
    assert_eq!(decision.info.value, 3.);
    assert_eq!(decision.info.probability, 1.);
}

#[path = "target_policy/tiny.rs"]
mod tiny;

#[cfg(feature = "cuda")]
#[path = "target_policy/recorded.rs"]
mod recorded;

#[path = "target_policy/actions.rs"]
mod actions;
#[path = "target_policy/boundaries.rs"]
mod boundaries;
#[path = "target_policy/compact.rs"]
mod compact;
#[path = "target_policy/critic.rs"]
mod critic;
#[path = "target_policy/direct.rs"]
mod direct;
#[path = "target_policy/trajectories.rs"]
mod trajectories;
#[path = "target_policy/typed.rs"]
mod typed;
