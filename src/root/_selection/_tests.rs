use super::*;

#[test]
fn a_probability_query_checks_all_weights_before_calling_the_predicate() {
    for (selection, expected) in [(Selection::Sample, "abc"), (Selection::Mode, "b")] {
        let mut t: TrainingTargets<_> = TrainingTargets {
            policy: vec![('a', 0.), ('b', 7.), ('c', 2.)],
            value: None,
        };
        let mut seen = String::new();
        let p = t.probability_of(selection, |&a| {
            seen.push(a);
            true
        });
        assert_eq!((p, seen.as_str()), (Some(1.), expected));
        t.policy.push(('d', f64::NAN));
        let p = t.probability_of(selection, |&a| {
            seen.push(a);
            true
        });
        assert_eq!((p, seen.as_str()), (None, expected));
    }
}

#[test]
fn draws_and_queries_share_scaling_and_streams() {
    let mut a = Rng::new(12);
    let mut b = a.clone();
    for weights in [
        [0., f64::MAX, f64::MAX, f64::MAX / 2.],
        [0., f64::from_bits(2), f64::from_bits(2), f64::from_bits(1)],
        [0., 1., 1., 0.5],
    ] {
        for (i, p) in [0., 0.4, 0.4, 0.2].into_iter().enumerate() {
            assert_eq!(
                Selection::Sample.probability(weights.into_iter(), i),
                Some(p)
            );
            assert_eq!(
                Selection::Mode.probability(weights.into_iter(), i),
                Some(f64::from(i == 1))
            );
        }
        assert_eq!(
            Selection::Mode.draw(weights.into_iter(), &mut a),
            Some((1, 1.))
        );
        assert_eq!(a, b);
        for _ in 0..48 {
            let (i, p) = Selection::Sample.draw(weights.into_iter(), &mut a).unwrap();
            assert_eq!(Some(i), b.weighted_index([0., 2., 2., 1.].into_iter()));
            assert_eq!(
                Selection::Sample.probability(weights.into_iter(), i),
                Some(p)
            );
            assert!(p > 0.);
        }
        assert_eq!(a, b);
    }
}

#[test]
fn malformed_rows_never_choose_or_consume_randomness() {
    let mut rng = Rng::new(1);
    for p in [
        &[][..],
        &[0.],
        &[5., -1.],
        &[1., f64::NAN],
        &[f64::INFINITY],
    ] {
        for selection in [Selection::Mode, Selection::Sample] {
            assert_eq!(selection.draw(p.iter().copied(), &mut rng), None);
            assert_eq!(selection.probability(p.iter().copied(), 0), None);
            assert_eq!(selection.probability([1.].into_iter(), 1), None);
        }
    }
    assert_eq!(rng, Rng::new(1));
}

#[test]
fn slots_are_distinct_even_when_actions_repeat() {
    let t = TrainingTargets {
        policy: vec![(('a', 0), 0.25), (('b', 1), 0.5), (('a', 2), 0.25)],
        value: Some(4.),
    };
    let mut rng = Rng::new(2);
    assert_eq!(t.select(Selection::Mode, &mut rng), Some(&('b', 1)));
    assert_eq!(
        t.probability_of(Selection::Sample, |a| a.0 == 'a'),
        Some(0.5)
    );
    assert_eq!(t.probability_of(Selection::Mode, |a| a.0 == 'b'), Some(1.));
    assert_eq!(t.probability_of(Selection::Sample, |a| a.1 == 6), Some(0.));
    assert_eq!(
        t.sample(&mut rng),
        t.select(Selection::Sample, &mut Rng::new(2))
    );
}

#[test]
fn sampling_rejects_zero_exploration_likelihood_before_drawing() {
    let mut rng = Rng::new(123);
    let rule = crate::root::Rule::EpsilonGreedy(f64::from_bits(1));
    assert_eq!(
        rule.sample_scores(&[1., 2.], &mut rng),
        Err(crate::root::Error::InvalidRule)
    );
    assert_eq!(rng, Rng::new(123));
    assert_eq!(rule.sample_scores(&[1.], &mut rng), Ok((0, 1.)));
}

#[test]
fn projected_masses_match_single_queries_for_all_sizes_and_scales() {
    for len in [1, 2, 7, 16, 17, 4096] {
        let t: TrainingTargets<_> = TrainingTargets {
            policy: (0..len)
                .map(|i| ((i * 31) % 19, f64::MAX / (1 + i % 7) as f64))
                .collect(),
            value: None,
        };
        let queries = [
            18, 0, 18, 1, 90, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        ];
        for actions in [
            &queries[..0],
            &queries[..1],
            &queries[..2],
            &queries[..3],
            &queries[..16],
            &queries[..17],
            &queries[..],
        ] {
            for selection in [Selection::Mode, Selection::Sample] {
                let expected = actions
                    .iter()
                    .map(|a| t.probability_of(selection, |b| a == b))
                    .collect::<Option<Vec<_>>>();
                assert_eq!(t.probabilities_for(selection, actions), expected);
            }
        }
    }
    for weight in [f64::NAN, -1., 0., f64::INFINITY] {
        let t: TrainingTargets<_> = TrainingTargets {
            policy: vec![(1, weight)],
            value: None,
        };
        for selection in [Selection::Mode, Selection::Sample] {
            assert_eq!(t.probabilities_for(selection, &[0, 1]), None);
        }
    }
}
