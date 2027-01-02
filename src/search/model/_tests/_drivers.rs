//! Recurrent inference, batching, and pauses compared with a rules tree.

use super::*;

#[test]
fn all_drivers_route_predictions_to_their_own_search() {
    let start = |seed| {
        let config = Config {
            seed,
            ..Config::default()
        };
        let mut s = ModelSearch::new(&dice_prediction(Dice::new(3)), config).unwrap();
        s.begin(Spec::halving(512)).unwrap();
        s
    };
    let mut group = [start(0), start(1), start(2)];
    let mut evaluator = DiceModel::default();
    lockstep(&mut group, &mut evaluator, 1, || false).unwrap();
    assert_eq!(evaluator.widest, 3);
    for (seed, search) in group.iter().enumerate() {
        let mut individual = start(seed as u64);
        single(&mut individual, &mut evaluator, 1, || false).unwrap();
        assert_eq!(search.outcome().actions(), individual.outcome().actions());
    }
    let mut limited = [start(0), start(1), start(2)];
    let mut small = DiceModel::default();
    lockstep_bounded(&mut limited, &mut small, 1, 2, || false).unwrap();
    assert_eq!(small.widest, 2);
    for (a, b) in limited.iter().zip(&group) {
        assert_eq!(a.outcome().actions(), b.outcome().actions());
        assert!(a.drained());
    }
    let mut together = start(5);
    let mut individual = start(5);
    threaded(&mut together, &mut [DiceModel::default()], 4, || false).unwrap();
    single(&mut individual, &mut evaluator, 4, || false).unwrap();
    assert_eq!(together.outcome().actions(), individual.outcome().actions());
    let mut stopped = start(5);
    let mut rounds = 0;
    threaded(
        &mut stopped,
        &mut [DiceModel::default(), DiceModel::default()],
        3,
        || {
            rounds += 1;
            rounds > 4
        },
    )
    .unwrap();
    assert!(stopped.drained());
    assert_eq!(stopped.outcome().stop_reason(), None);
    single(&mut stopped, &mut evaluator, 4, || false).unwrap();
    assert_eq!(stopped.outcome().stop_reason(), Some(StopReason::Budget));
}

#[test]
fn recurrent_inference_matches_the_rules_tree_one_visit_at_a_time() {
    for transform in [Transform::Gumbel, Transform::Standardized] {
        for progressive_widening in [false, true] {
            check_recurrent_inference(transform, progressive_widening);
        }
    }
}

fn check_recurrent_inference(transform: Transform, progressive_widening: bool) {
    for interior in [
        Interior::Tracking,
        Interior::Uct { c: 1.4 },
        Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: None,
        },
    ] {
        for policy in [RootPolicy::Interior, RootPolicy::Halving { candidates: 4 }] {
            let config = Config {
                seed: 23,
                afterstates: true,
                variance: true,
                transform,
                interior,
                progressive_widening,
                ..Config::default()
            };
            let initial = Dice::new(2);
            let mut rules = Search::new(Tree(initial), config);
            let mut learned = ModelSearch::new(&dice_prediction(initial), config).unwrap();
            for statistics in [Statistics::Reset, Statistics::Keep, Statistics::Extend] {
                let spec = Spec {
                    root: policy,
                    statistics,
                    ..Spec::halving(240)
                };
                rules.begin(spec.clone()).unwrap();
                learned.begin(spec).unwrap();
                crate::search::_tests::run(&mut rules, 1, &mut Uniform);
                single(&mut learned, &mut DiceModel::default(), 1, || false).unwrap();
                let a = rules.outcome();
                let b = learned.outcome();
                assert_eq!(b.stop_reason(), Some(StopReason::Budget));
                assert_eq!(a.visits(), b.visits());
                assert!(a.visit_counts().eq(b.visit_counts()));
                assert_eq!(a.node_count(), b.node_count());
                let shortlist = |view: crate::search::HalvingView<'_, u8, ZeroSum>| {
                    let mut moves: Vec<_> = view.survivors().collect();
                    moves.sort_unstable();
                    (
                        view.candidates().collect::<Vec<_>>(),
                        view.phase_index(),
                        view.quota(),
                        moves,
                    )
                };
                assert_eq!(a.halving().map(shortlist), b.halving().map(shortlist));
                assert_eq!(
                    a.actions(),
                    b.actions(),
                    "{transform:?} {interior:?} {policy:?} {statistics:?}"
                );
                assert_eq!(a.policy_value(), b.policy_value());
                assert_eq!(a.evaluation(), b.evaluation());
                assert_eq!(a.played_action(), b.played_action());
                assert_eq!(a.spread(1), b.spread(1));
                assert_eq!(a.value(), b.value());
                assert_eq!(a.principal_variation(), b.principal_variation());
                let action = a.played_action().unwrap_or_else(|| a.actions()[0].action);
                rules.advance(action).unwrap();
                learned.advance(action).unwrap();
                assert_eq!(learned.root_handle(), Some(&rules.root_state().0));
            }
        }
    }
}

#[test]
fn a_recurrent_search_can_pause_after_the_first_elimination() {
    let start = || {
        let mut s = ModelSearch::new(&dice_prediction(Dice::new(2)), Config::default()).unwrap();
        s.begin(Spec::halving(64)).unwrap();
        s
    };
    let mut baseline = start();
    let mut observed = start();
    let mut evaluator = DiceModel::default();
    single(&mut baseline, &mut evaluator, 1, || false).unwrap();
    single_until(&mut observed, &mut evaluator, 1, |out| {
        out.halving().is_some_and(|h| h.survivor_count() == 2)
    })
    .unwrap();
    assert!(observed.drained());
    assert_eq!(observed.outcome().stop_reason(), None);
    assert_eq!(observed.outcome().visits(), (33, 33));
    single_until(&mut observed, &mut evaluator, 1, |_| false).unwrap();
    assert_eq!(baseline.outcome().actions(), observed.outcome().actions());
    assert_eq!(
        baseline.outcome().node_count(),
        observed.outcome().node_count()
    );
}

#[test]
fn recurrent_searches_pause_at_different_phases_in_a_shared_batch() {
    let start = |seed| {
        let mut tree = ModelSearch::new(
            &dice_prediction(Dice::new(2)),
            Config {
                seed,
                ..Config::default()
            },
        )
        .unwrap();
        tree.begin(Spec::halving(64)).unwrap();
        tree
    };
    let mut group = [1, 2, 3, 4].map(start);
    let mut evaluator = DiceModel::default();
    lockstep_until(&mut group, &mut evaluator, 1, 2, |index, out| match index {
        0 => true,
        1 => out.halving().is_some_and(|h| h.survivor_count() == 2),
        2 => out.visits().1 == 20,
        _ => false,
    })
    .unwrap();
    assert_eq!(evaluator.widest, 2);
    for (tree, visits) in group.iter().zip([0, 33, 20, 64]) {
        assert!(tree.drained());
        assert_eq!(tree.outcome().visits(), (visits, visits));
    }
    lockstep_until(&mut group, &mut evaluator, 1, usize::MAX, |_, _| false).unwrap();
    for (i, tree) in group.into_iter().enumerate() {
        let mut reference = start(i as u64 + 1);
        single(&mut reference, &mut evaluator, 1, || false).unwrap();
        assert_eq!(tree.outcome().actions(), reference.outcome().actions());
        assert_eq!(tree.into_handles(), reference.into_handles());
    }
}

#[test]
fn standardization_is_invariant_to_large_units() {
    for unit in [1., 1e50, 1e165, f64::MAX] {
        let mut s = ModelSearch::new(&root(), Config::default()).unwrap();
        s.begin(deterministic(2)).unwrap();
        for _ in 0..2 {
            let mut requests = vec![];
            s.step(1, &mut requests);
            let request = &requests[0];
            let sign = if request.state.action == 0 { -1. } else { 1. };
            let transition = Transition {
                reward: score(0.),
                discount: 1.,
                child: Prediction::Decision {
                    handle: 101 + u32::from(request.state.action),
                    player: 0,
                    value: score(unit * sign),
                    actions: vec![0, 1],
                    priors: vec![1., 1.],
                },
            };
            s.resolve(request.token, &transition).unwrap();
        }
        let reply = s.outcome();
        let stats = reply.actions();
        let predicted = 1. / (1. + (-2. * 2_f64.sqrt()).exp());
        assert!(
            (stats[1].improved - predicted).abs() < 1e-12,
            "{unit:e}: {stats:?}"
        );
        assert_eq!(reply.played_action(), Some(1));
        assert_eq!(reply.value(), score(0.));
    }
}

#[test]
fn seeded_ties_match_between_rules_and_dynamics_with_masks_and_no_root_noise() {
    let mut orders = std::collections::HashSet::new();
    let initial = Dice::new(2);
    for seed in 0..32 {
        let config = Config {
            seed,
            shuffle_equal_priors: true,
            afterstates: true,
            ..Config::default()
        };
        let spec = Spec {
            exclude: vec![1],
            ..deterministic(96)
        };
        let mut rules = Search::new_ordered(Tree(initial), config);
        let mut learned = ModelSearch::new(&dice_prediction(initial), config).unwrap();
        rules.begin(spec.clone()).unwrap();
        learned.begin(spec).unwrap();
        crate::search::_tests::run(&mut rules, 1, &mut Uniform);
        single(&mut learned, &mut DiceModel::default(), 1, || false).unwrap();
        let a = rules.outcome();
        let b = learned.outcome();
        let rows = a.actions();
        assert_eq!(rows, b.actions());
        assert_eq!(a.played_action(), b.played_action());
        assert_ne!(a.played_action(), Some(1));
        assert_eq!(rows.iter().find(|row| row.action == 1).unwrap().visits, 0);
        assert_eq!(rows.iter().map(|row| row.visits).sum::<u32>(), 96);
        orders.insert(rows.iter().map(|row| row.action).collect::<Vec<_>>());
    }
    assert!(orders.len() > 1);
}
