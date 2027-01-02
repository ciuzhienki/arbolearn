use super::*;
use crate::utility::GeneralSum;

#[test]
fn visits_and_scores_preserve_individual_slots_and_all_coordinates() {
    let branches = [
        Branch {
            action: 1.,
            value: GeneralSum([6., 3.]),
            visits: 1,
        },
        Branch {
            action: 1.,
            value: GeneralSum([2., 7.]),
            visits: 3,
        },
        Branch {
            action: 7.,
            value: GeneralSum([4., 7.]),
            visits: 0,
        },
    ];
    let empirical = Rule::Visits.targets(1, branches).unwrap();
    assert_eq!(empirical.policy, [(1., 0.25), (1., 0.75), (7., 0.)]);
    assert_eq!(empirical.value, Some(GeneralSum([3., 6.])));
    let greedy = Rule::GREEDY.targets(1, branches).unwrap();
    assert_eq!(greedy.policy, [(1., 0.), (1., 0.5), (7., 0.5)]);
    assert_eq!(greedy.value, Some(GeneralSum([3., 7.])));
    assert_eq!(greedy, Rule::Elite(1).targets(1, branches).unwrap());
    let elite = Rule::Elite(2)
        .targets(1, branches)
        .unwrap()
        .map_actions(|x| x as u8);
    assert_eq!(elite.policy, [(1, 0.), (1, 0.5), (7, 0.5)]);
    assert_eq!(elite.value, greedy.value);
    assert_eq!(empirical.sample(&mut Rng::new(1)), Some(&1.));
    assert_eq!(
        Rule::GREEDY.targets(0, branches).unwrap().value,
        Some(branches[0].value)
    );
}

#[test]
fn tied_cutoff_and_temperature_match_direct_calculations() {
    let scores = [0., 4., 0., -2., 0.].map(|q| Branch::new(q, q));
    let target = Rule::Elite(2).targets(0, scores).unwrap();
    assert_eq!(
        target.policy,
        [
            (0., 1. / 6.),
            (4., 0.5),
            (0., 1. / 6.),
            (-2., 0.),
            (0., 1. / 6.)
        ]
    );
    assert_eq!(target.value, Some(2.));
    for scale in [0.5, 8., 100.] {
        let z = scores.iter().map(|b| (b.value / scale).exp()).sum::<f64>();
        let soft = Rule::Boltzmann(scale).targets(0, scores).unwrap();
        for (q, p) in soft.policy {
            assert!((p - (q / scale).exp() / z).abs() < 1e-14);
        }
    }
    let extremes = [f64::MAX, -f64::MAX].map(|q| Branch::new((), q));
    let row = Rule::Boltzmann(f64::MAX).targets(0, extremes).unwrap();
    assert!((row.policy[0].1 - 1. / (1. + (-2.0_f64).exp())).abs() < 1e-14);
    assert_eq!(
        Rule::Visits.targets(0, [extremes[0]; 20]).unwrap().value,
        Some(f64::MAX)
    );
}

#[test]
fn malformed_rules_and_missing_data_are_explicit_errors() {
    let one = Branch::new('a', 4.);
    for rule in [
        Rule::Elite(0),
        Rule::Elite(2),
        Rule::EpsilonGreedy(-0.1),
        Rule::EpsilonGreedy(f64::NAN),
        Rule::Boltzmann(0.),
        Rule::Boltzmann(f64::INFINITY),
    ] {
        assert_eq!(rule.targets(0, [one]), Err(Error::InvalidRule));
    }
    assert_eq!(Rule::GREEDY.targets(1, [one]), Err(Error::NoDecision));
    assert_eq!(
        Rule::Visits.targets(0, [Branch { visits: 0, ..one }]),
        Err(Error::NoVisits)
    );
    assert_eq!(
        Rule::Visits.targets(0, [Branch::new('x', GeneralSum([1., f64::NAN]))]),
        Err(Error::NonFinite)
    );
    assert_eq!(
        Rule::Visits.targets::<(), f64>(0, []),
        Err(Error::NoDecision)
    );
}

#[cfg(feature = "rl")]
#[test]
fn legal_table_targets_match_analytic_action_estimates() {
    use crate::rl::{
        Discrete,
        control::{EpsilonGreedy, QTable},
    };
    let mut table = QTable::default();
    table.set(0, 7, 500.).unwrap();
    table.set(0, 4, -4.).unwrap();
    let obs = Discrete::new(0, [0, 4, 9, 2]);
    for eps in [0., 0.1, 0.9, 1.] {
        let target = table.targets_with(&obs, Rule::EpsilonGreedy(eps)).unwrap();
        for (a, p) in target.policy {
            let estimate = table
                .action_estimate(&obs, &a, EpsilonGreedy::new(eps).unwrap())
                .unwrap();
            assert_eq!(p, estimate.probability);
            assert!((estimate.value - target.value.unwrap()).abs() < 1e-14);
        }
    }
    assert_eq!(
        table.targets_with(&Discrete::new(0, [0, 0]), Rule::Visits),
        Err(Error::NoDecision)
    );
}

#[test]
fn a_sweep_can_read_just_one_recorded_slot() {
    let mut rng = Rng::new(845);
    for n in [1_usize, 2, 7, 64, 65, 177] {
        let q: Vec<_> = (0..n).map(|_| (rng.open01() * 17.).round() - 9.).collect();
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.28),
            Rule::Elite(n.div_ceil(3)),
            Rule::Boltzmann(0.16),
        ] {
            let t = rule
                .targets(0, q.iter().enumerate().map(|(i, &v)| Branch::new(i, v)))
                .unwrap();
            let mut weights = q.clone();
            rule.normalize_scores(&mut weights).unwrap();
            assert!(weights.into_iter().eq(t.policy.iter().map(|x| x.1)));
            let expected = rule.expected(&q).unwrap();
            assert!((expected - t.value.unwrap()).abs() < 1e-12);
            for &(i, p) in &t.policy {
                let e = rule.action_estimate(&q, i).unwrap();
                let probability = if matches!(rule, Rule::EpsilonGreedy(_)) {
                    p
                } else {
                    t.probability_of(Selection::Sample, |&a| a == i).unwrap()
                };
                assert_eq!(e.probability, probability);
                assert_eq!(e.value, expected);
                assert_eq!(e.q, q[i]);
            }
            assert_eq!(rule.action_estimate(&q, n), Err(Error::Dimensions));
        }
    }
    for rule in [Rule::GREEDY, Rule::Visits, Rule::Elite(1)] {
        assert_eq!(rule.expected(&[]), Err(Error::NoDecision));
        assert_eq!(rule.expected(&[1., f64::INFINITY]), Err(Error::NonFinite));
    }
    assert_eq!(Rule::Elite(0).check_parameters(), Err(Error::InvalidRule));
    assert_eq!(Rule::Elite(17).expected(&[0.; 16]), Err(Error::InvalidRule));
}

#[test]
fn draws_and_replay_agree_and_validation_precedes_consuming_rng() {
    let mut random = Rng::new(71);
    for (rule, scores, error) in [
        (Rule::Visits, &[][..], Error::NoDecision),
        (Rule::Elite(2), &[1.][..], Error::InvalidRule),
        (Rule::Elite(2), &[f64::NAN][..], Error::NonFinite),
        (Rule::Boltzmann(0.), &[f64::NAN][..], Error::NonFinite),
        (Rule::EpsilonGreedy(-1.), &[1.][..], Error::InvalidRule),
        (Rule::GREEDY, &[f64::NAN][..], Error::NonFinite),
        (Rule::Boltzmann(1.), &[f64::INFINITY][..], Error::NonFinite),
    ] {
        assert_eq!(rule.sample_scores(scores, &mut random), Err(error));
    }
    assert_eq!(random.next_u64(), Rng::new(71).next_u64());
    for n in [5, 8, 16, 64, 65, 128] {
        let scores = (0..n).map(|i| (i % 3) as f64).collect::<Vec<_>>();
        for rule in [
            Rule::GREEDY,
            Rule::Visits,
            Rule::EpsilonGreedy(0.37),
            Rule::Elite(1),
            Rule::Elite(3),
            Rule::Boltzmann(2.),
        ] {
            let mut policy = vec![0.; n];
            rule.write_targets(&scores, None, None, &mut policy)
                .unwrap();
            let mut replay = random.clone();
            for _ in 0..256 {
                let (slot, p) = rule.sample_scores(&scores, &mut random).unwrap();
                assert!(p > 0.);
                assert_eq!(p, rule.action_estimate(&scores, slot).unwrap().probability);
                if matches!(rule, Rule::EpsilonGreedy(_)) {
                    assert_eq!(p, policy[slot]);
                } else {
                    let draw = Selection::Sample.draw(policy.iter().copied(), &mut replay);
                    assert_eq!(draw, Some((slot, p)));
                    assert_eq!(random, replay);
                    assert_eq!(
                        Some(p),
                        Selection::Sample.probability(policy.iter().copied(), slot)
                    );
                }
            }
        }
    }
}

#[test]
fn logits_use_the_same_distribution_with_a_separate_critic() {
    let rule = Rule::Boltzmann(1.);
    for mut logits in [vec![0.], vec![2., -2., 2.], vec![f32::MAX, -f32::MAX, 0.]] {
        let mut reference = logits.iter().copied().map(f64::from).collect::<Vec<_>>();
        rule.normalize_scores(&mut reference).unwrap();
        softmax_priors(&mut logits).unwrap();
        for (x, expected) in logits.into_iter().zip(reference) {
            assert!((f64::from(x) - expected).abs() < 1e-7);
        }
    }
    let mut scores = [7., f64::INFINITY];
    assert_eq!(
        Rule::Visits.normalize_scores(&mut scores),
        Err(Error::NonFinite)
    );
    assert_eq!(scores, [7., f64::INFINITY]);
    assert_eq!(
        Rule::Elite(3).normalize_scores(&mut [1.]),
        Err(Error::InvalidRule)
    );
    assert_eq!(rule.normalize_scores(&mut []), Err(Error::NoDecision));
    let mut prior = [7., f32::NEG_INFINITY];
    assert_eq!(softmax_priors(&mut prior), Err(Error::NonFinite));
    assert_eq!(prior, [7., f32::NEG_INFINITY]);
    assert_eq!(softmax_priors(&mut []), Err(Error::NoDecision));
}

#[test]
fn a_labeled_sweep_matches_one_completed_visit_per_branch() {
    let inputs = [
        ('x', GeneralSum([1., 3.])),
        ('x', GeneralSum([-2., 3.])),
        ('y', GeneralSum([1., -1.])),
    ];
    for rule in [
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.2),
        Rule::Elite(2),
        Rule::Visits,
        Rule::Boltzmann(2.),
    ] {
        for actor in [0, 1] {
            let target = rule
                .targets(actor, inputs.map(|(a, q)| Branch::new(a, q)))
                .unwrap();
            let mut policy = [f64::NAN; 3];
            let value = rule.write_sweep(actor, &inputs, &mut policy).unwrap();
            assert_eq!(Some(value), target.value);
            assert_eq!(
                policy.as_slice(),
                target.policy.iter().map(|x| x.1).collect::<Vec<_>>()
            );
        }
    }
    let mut buffer = [7.; 3];
    assert_eq!(
        Rule::Visits.write_sweep(2, &inputs, &mut buffer),
        Err(Error::NoDecision)
    );
    assert_eq!(
        Rule::GREEDY.write_sweep(0, &inputs[1..], &mut buffer),
        Err(Error::Dimensions)
    );
    assert_eq!(
        Rule::Elite(4).write_sweep(0, &inputs, &mut buffer),
        Err(Error::InvalidRule)
    );
    let mut invalid = inputs;
    invalid[1].1 = GeneralSum([2., f64::NAN]);
    assert_eq!(
        Rule::GREEDY.write_sweep(0, &invalid, &mut buffer),
        Err(Error::NonFinite)
    );
    assert_eq!(buffer, [7.; 3]);
}

#[test]
fn a_held_out_evaluation_keeps_duplicate_slots_and_skips_zero_mass() {
    let mut target = TrainingTargets {
        policy: vec![('b', 0.25), ('a', 0.), ('b', 0.25), ('c', 0.5)],
        value: Some(91.),
    };
    let mut calls = String::new();
    let v = target
        .evaluate(|&a| {
            calls.push(a);
            GeneralSum([calls.len() as f64, if a == 'b' { 4. } else { -2. }])
        })
        .unwrap();
    assert_eq!(calls, "bbc");
    assert_eq!(v, GeneralSum([2.25, 1.]));
    assert_eq!(target.value, Some(91.));
    assert_eq!(target.evaluate(|_| f64::MAX), Ok(f64::MAX));
    assert_eq!(target.evaluate(|_| f64::INFINITY), Err(Error::NonFinite));
    target.policy = vec![('a', 1.), ('b', 1e-200)];
    assert_eq!(
        target.evaluate(|&a| if a == 'a' { 0. } else { 1e200 }),
        Ok(1.)
    );
    target.policy.reverse();
    assert_eq!(
        target.evaluate(|&a| if a == 'a' { 0. } else { 1e200 }),
        Ok(1.)
    );
    for weights in [vec![], vec![0.], vec![1.1, -0.1], vec![f64::NAN], vec![0.7]] {
        target.policy = weights.into_iter().map(|p| ('x', p)).collect();
        assert_eq!(target.evaluate::<f64>(|_| panic!()), Err(Error::NoDecision));
    }
}

#[test]
fn evaluate_a_tied_elite_set_without_deduplicating_physical_actions() {
    let branches = [('a', 5.), ('b', 3.), ('a', 3.), ('c', 1.)].map(|(a, q)| Branch::new(a, q));
    let payoff = |&a: &char| match a {
        'a' => 1.,
        'b' => 9.,
        _ => f64::NEG_INFINITY,
    };
    let target = Rule::Elite(2).targets(0, branches).unwrap();
    assert_eq!(
        target.policy,
        [('a', 0.5), ('b', 0.25), ('a', 0.25), ('c', 0.)]
    );
    assert_eq!(target.evaluate(payoff), Ok(3.));
    let all = Rule::Visits.targets(0, branches).unwrap();
    assert_eq!(all.evaluate(payoff), Err(Error::NonFinite));
}

#[test]
fn a_rejected_branch_batch_preserves_the_policy_buffer() {
    let mut weights = [2.];
    let mut branches = [Branch {
        action: (),
        value: 0.,
        visits: 0,
    }];
    for (player, rule, error) in [
        (0, Rule::Visits, Error::NoVisits),
        (1, Rule::GREEDY, Error::NoDecision),
        (0, Rule::Elite(2), Error::InvalidRule),
    ] {
        assert_eq!(
            rule.write_branches(player, &branches, &mut weights),
            Err(error)
        );
        assert_eq!(weights, [2.]);
    }
    assert_eq!(
        Rule::GREEDY.write_branches(0, &branches, &mut []),
        Err(Error::Dimensions)
    );
    branches[0].value = f64::INFINITY;
    assert_eq!(
        Rule::GREEDY.write_branches(0, &branches, &mut weights),
        Err(Error::NonFinite)
    );
    assert_eq!(weights, [2.]);
}

#[test]
fn a_constant_player_coordinate_survives_a_nonuniform_other_player() {
    for n in [6, 9, 31, 151] {
        for fixed in [1., 1f64.next_up(), f64::from_bits(1), -0.1, f64::MAX] {
            let q = (0..n)
                .map(|i| (i, GeneralSum([fixed, i as f64])))
                .collect::<Vec<_>>();
            let copy = || q.iter().map(|&(a, v)| Branch::new(a, v));
            for rule in [
                Rule::Visits,
                Rule::GREEDY,
                Rule::Elite(n),
                Rule::EpsilonGreedy(0.9),
                Rule::Boltzmann(2.),
            ] {
                let a = rule.targets(0, copy()).unwrap().value.unwrap();
                assert_eq!(a.0[0], fixed, "{n} {rule:?}");
                assert!((a.0[1] - (n - 1) as f64 / 2.).abs() < 1e-11);
                let b = rule.write_sweep(1, &q, &mut vec![0.; n]).unwrap();
                assert_eq!(b.0[0], fixed);
            }
        }
    }
    let tied = Rule::GREEDY
        .targets(0, [Branch::new(0, 1.), Branch::new(1, 1f64.next_up())])
        .unwrap();
    assert_eq!(tied.policy, [(0, 0.), (1, 1.)]);
    assert_eq!(tied.value, Some(1f64.next_up()));
}

#[test]
fn the_other_players_scale_cannot_change_an_actors_return() {
    // The normalized probability is 1/20. Only the second coordinate needs to recover from a sum that rounds to infinity.
    for actor in [0, 1] {
        let q: Vec<_> = (0..20)
            .map(|i| {
                let mut row = [f64::MAX; 2];
                row[actor] = f64::from(i == 19);
                row
            })
            .collect();
        let branches = || {
            q.iter()
                .enumerate()
                .map(|(i, &u)| Branch::new(i, GeneralSum(u)))
        };
        for rule in [Rule::Visits, Rule::EpsilonGreedy(1.), Rule::Elite(20)] {
            let mut policy = [0.; 20];
            let mut value = [0.; 2];
            rule.write_vector_targets(actor, &q, None, None, &mut policy, &mut value)
                .unwrap();
            assert_eq!(value[actor], 1. / 20.);
            let sparse = rule.targets(actor as u8, branches()).unwrap();
            assert_eq!(sparse.value.unwrap().0, value, "{actor} {rule:?}");
        }
    }
}

#[test]
fn a_small_coordinate_is_rounded_once_after_weighting() {
    let u = f64::from_bits(1);
    for (a, b) in [(3., 7.), (-1., -5.), (0., 3.), (2., -1.)] {
        let q = [[a * u, 1.], [b * u, 1.], [f64::MAX, -2.]];
        let expected = [((a + b) * 0.5).round_ties_even() * u, 1.];
        let mut value = [0.; 2];
        let mut policy = [0.; 3];
        Rule::GREEDY
            .write_vector_targets(1, &q, None, None, &mut policy, &mut value)
            .unwrap();
        assert_eq!(policy, [0.5, 0.5, 0.]);
        assert_eq!(value, expected);
        let branches = q
            .into_iter()
            .enumerate()
            .map(|(i, v)| Branch::new(i, GeneralSum(v)));
        assert_eq!(
            Rule::GREEDY.targets(1, branches).unwrap().value.unwrap().0,
            expected
        );
    }
}

#[test]
fn normalized_overlap_checks_both_distributions_and_keeps_slot_identity() {
    let target = |p, q| TrainingTargets {
        policy: vec![(7, p), (7, q)],
        value: Some(GeneralSum([1., -1.])),
    };
    let (mass, clipped) = target(0.25, 0.75)
        .normalized_overlap(&[0.75, 0.25])
        .unwrap();
    assert_eq!(mass, 0.5);
    assert_eq!(clipped.policy, [(7, 0.5), (7, 0.5)]);
    assert_eq!(clipped.value, None);
    assert_eq!(
        target(1., 0.).normalized_overlap(&[1.]),
        Err(Error::Dimensions)
    );
    assert_eq!(
        target(1., 0.).normalized_overlap(&[0., 1.]),
        Err(Error::NoDecision)
    );
    assert_eq!(
        target(f64::NAN, 1.).normalized_overlap(&[1., 0.]),
        Err(Error::NoDecision)
    );
    assert_eq!(
        target(0., 1.).normalized_overlap(&[0., 0.]),
        Err(Error::NoDecision)
    );
    let tiny = f64::from_bits(1);
    let (mass, one) = target(tiny, 1.).normalized_overlap(&[1., 0.]).unwrap();
    assert_eq!(mass, tiny);
    assert_eq!(one.policy, [(7, 1.), (7, 0.)]);
    let (mass, same) = target(0.5, 0.5)
        .normalized_overlap(&[0.5 + 1e-12; 2])
        .unwrap();
    assert_eq!((mass, same.policy), (1., vec![(7, 0.5), (7, 0.5)]));
}
