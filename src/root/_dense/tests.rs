//! Dense labels match sparse decisions, including padding and fixed player coordinates.
use super::*;
use crate::rng::Rng;
use crate::root::Branch;

#[test]
fn dynamic_player_count_matches_fixed_coordinates_and_ignores_padding() {
    use crate::utility::GeneralSum;
    let m = f64::MAX;
    let scores = [[3., 1., m], [f64::NAN; 3], [-1., 5., m], [2., 5., m]];
    let mask = [true, false, true, true];
    let visits = [8, 255, 3, 2];
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Argmax,
        Rule::EpsilonGreedy(0.4),
        Rule::Boltzmann(1.),
        Rule::Elite(2),
    ] {
        for ns in [Some(visits.as_slice()), None] {
            let mut p = [f64::NAN; 4];
            let mut v = [f64::NAN; 3];
            rule.write_vector_targets(1, &scores, ns, Some(&mask), &mut p, &mut v)
                .unwrap();
            let t = rule
                .targets(
                    1,
                    [0, 2, 3].map(|i| Branch {
                        action: i,
                        visits: ns.map_or(1, |n| u64::from(n[i])),
                        value: GeneralSum(scores[i]),
                    }),
                )
                .unwrap();
            assert_eq!(p[1], 0.);
            for (i, x) in t.policy {
                assert_eq!(p[i], x);
            }
            assert_eq!(Some(GeneralSum(v)), t.value);
        }
    }
    assert_eq!(
        Rule::GREEDY.write_vector_targets(0, &scores, None, None, &mut [0.; 4], &mut [0.; 3]),
        Err(Error::NonFinite)
    );
    assert_eq!(
        Rule::GREEDY.write_vector_targets(
            3,
            &scores,
            None,
            Some(&mask),
            &mut [0.; 4],
            &mut [0.; 3]
        ),
        Err(Error::Dimensions)
    );
    assert_eq!(
        Rule::Visits.write_vector_targets(
            0,
            &[vec![0.], vec![]],
            None,
            None,
            &mut [0.; 2],
            &mut [0.]
        ),
        Err(Error::Dimensions)
    );
    assert_eq!(
        Rule::Visits.write_vector_targets(0, &[[0.]], Some(&[0]), None, &mut [0.], &mut [0.]),
        Err(Error::NoVisits)
    );
}

#[test]
fn masks_ties_extremes_and_large_batches_agree_with_sparse_targets() {
    let mut rng = Rng::new(121);
    for width in [1, 2, 5, 24, 64, 65, 257, 1024] {
        for _ in 0..32 {
            let values = (0..width)
                .map(|_| f64::from((rng.next_u64() % 9) as u32) - 5.)
                .collect::<Vec<_>>();
            let mask = (0..width)
                .map(|i| i == width / 2 || rng.open01() > 0.52)
                .collect::<Vec<_>>();
            let counts = (0..width)
                .map(|_| rng.next_u64() as u32)
                .collect::<Vec<_>>();
            let mut policy = vec![f64::NAN; width];
            for legal in [None, Some(mask.as_slice())] {
                let eligible = |&i: &usize| legal.is_none_or(|m| m[i]);
                let k = (0..width).filter(eligible).count().div_ceil(3);
                for rule in [
                    Rule::GREEDY,
                    Rule::Argmax,
                    Rule::EpsilonGreedy(0.5),
                    Rule::Elite(k),
                    Rule::Visits,
                    Rule::Boltzmann(1.3),
                ] {
                    let expected = rule
                        .targets(
                            0,
                            (0..width).filter(eligible).map(|i| Branch {
                                action: i,
                                value: values[i],
                                visits: u64::from(counts[i]),
                            }),
                        )
                        .unwrap();
                    let value = rule
                        .write_targets(&values, Some(&counts), legal, &mut policy)
                        .unwrap();
                    assert_eq!(Some(value), expected.value);
                    let mut dense = vec![0.; width];
                    for (i, p) in expected.policy {
                        dense[i] = p;
                    }
                    assert_eq!(dense, policy);
                }
            }
        }
    }
    for rule in [
        Rule::GREEDY,
        Rule::Argmax,
        Rule::Elite(1),
        Rule::EpsilonGreedy(0.6),
        Rule::Boltzmann(f64::MIN_POSITIVE),
    ] {
        let mut p = [0.; 3];
        let x = rule
            .write_targets(
                &[f64::NAN, -f64::MAX, f64::INFINITY],
                None,
                Some(&[false, true, false]),
                &mut p,
            )
            .unwrap();
        assert_eq!(p, [0., 1., 0.]);
        assert_eq!(x, -f64::MAX);
    }
    let x = Rule::Visits
        .write_targets(&[f64::MAX; 20], None, None, &mut [0.; 20])
        .unwrap();
    assert_eq!(x, f64::MAX);
}

#[test]
fn rejects_invalid_inputs_and_ignores_unavailable_padding() {
    let rule = Rule::Visits;
    let mut out = [0.; 2];
    for (q, visits, legal, cause) in [
        (&[0.][..], None, None, Error::Dimensions),
        (&[0.; 2], Some(&[1][..]), None, Error::Dimensions),
        (&[0.; 2], None, Some(&[true][..]), Error::Dimensions),
        (&[0.; 2], None, Some(&[false; 2]), Error::NoDecision),
        (
            &[0.; 2],
            Some(&[0, 5]),
            Some(&[true, false]),
            Error::NoVisits,
        ),
        (&[0., f64::NAN], None, None, Error::NonFinite),
    ] {
        assert_eq!(rule.write_targets(q, visits, legal, &mut out), Err(cause));
    }
    assert_eq!(
        rule.write_targets(&[1., f64::NAN], None, Some(&[true, false]), &mut out),
        Ok(1.)
    );
    assert_eq!(out, [1., 0.]);
}

#[test]
fn visited_matrices_use_one_actors_policy_and_skip_every_padding_coordinate() {
    let mut q = [[1., 0.], [3., -1.], [f64::NAN, f64::INFINITY], [0., -1.]];
    let visits = [1, 2, 0, 4];
    let mask = visits.map(|n| n > 0);
    let mut p = [0.; 4];
    let mut v = [0.; 2];
    for actor in 0..2 {
        for rule in [
            Rule::GREEDY,
            Rule::Argmax,
            Rule::Visits,
            Rule::EpsilonGreedy(0.5),
            Rule::Boltzmann(1.),
            Rule::Elite(2),
        ] {
            let mut expected = ([0.; 4], [0.; 2]);
            rule.write_vector_targets(
                actor,
                &q,
                Some(&visits),
                Some(&mask),
                &mut expected.0,
                &mut expected.1,
            )
            .unwrap();
            rule.write_visited_targets(actor, q.as_flattened(), &visits, &mut p, &mut v)
                .unwrap();
            assert_eq!((p, v), expected);
        }
    }
    let mut check = |player, q: &[f64], counts: &[u32]| {
        Rule::GREEDY.write_visited_targets(player, q, counts, &mut p, &mut v)
    };
    assert_eq!(check(2, q.as_flattened(), &visits), Err(Error::Dimensions));
    assert_eq!(
        check(0, q.as_flattened(), &visits[..3]),
        Err(Error::Dimensions)
    );
    assert_eq!(
        check(0, &q.as_flattened()[..7], &visits),
        Err(Error::Dimensions)
    );
    assert_eq!(check(0, q.as_flattened(), &[0; 4]), Err(Error::NoDecision));
    q[0][1] = f64::NAN;
    assert_eq!(check(0, q.as_flattened(), &visits), Err(Error::NonFinite));
}

#[test]
fn compact_and_general_visited_rows_agree_with_the_explicit_mask() {
    let mut rng = Rng::new(123);
    for n in [1, 2, 17, 63, 64, 65, 127] {
        let visits = (0..n)
            .map(|i| {
                if i == n - 1 {
                    1
                } else {
                    (rng.next_u64() % 4) as u32
                }
            })
            .collect::<Vec<_>>();
        let mask = visits.iter().map(|&n| n > 0).collect::<Vec<_>>();
        for players in 1..=4 {
            let q = mask
                .iter()
                .map(|&live| {
                    (0..players)
                        .map(|_| {
                            if live {
                                (rng.next_u64() % 5) as f64
                            } else {
                                f64::NAN
                            }
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let flat = q.concat();
            for rule in [
                Rule::Visits,
                Rule::GREEDY,
                Rule::Argmax,
                Rule::EpsilonGreedy(0.125),
                Rule::Elite(1),
                Rule::Boltzmann(0.75),
            ] {
                let mut expected = (vec![1.; n], vec![1.; players]);
                let mut actual = (vec![f64::NAN; n], vec![f64::NAN; players]);
                let actor = players - 1;
                rule.write_vector_targets(
                    actor,
                    &q,
                    Some(&visits),
                    Some(&mask),
                    &mut expected.0,
                    &mut expected.1,
                )
                .unwrap();
                rule.write_visited_targets(actor, &flat, &visits, &mut actual.0, &mut actual.1)
                    .unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn packed_ties_and_compact_visits_keep_the_full_cancellation_bound() {
    use crate::root::BranchRule;

    // The rounded dot lies above the error bound for three terms but
    // below that for eight slots. The exact result depends on whether
    // we retain integer counts or the greedy policy's rounded thirds.
    let residual = 46. * f64::EPSILON;
    for n in [8, 16, 33, 64, 65, 71, 127, 1024, 1025] {
        let mut scores = vec![-1.; n];
        let mut critic = vec![0.; n];
        let mut counts = vec![0; n];
        for (i, q) in [(0, 1.), (n / 2, 1.), (n - 1, -2. + residual)] {
            scores[i] = 0.;
            critic[i] = q;
            counts[i] = 1;
        }
        let mask = counts.iter().map(|&c| c > 0).collect::<Vec<_>>();
        let mut policy = vec![f64::NAN; n];
        for rule in [Rule::GREEDY, Rule::Elite(1)] {
            let (expected, _) = BranchRule::from(rule)
                .write_values(0, &scores, Some(&critic), None, &mut policy)
                .unwrap();
            assert_eq!(expected, residual * (1. / 3.));
            for legal in [None, Some(mask.as_slice())] {
                assert_eq!(
                    rule.expected_masked(&scores, Some(&critic), None, legal),
                    Ok(expected)
                );
                assert_eq!(
                    rule.write_targets_with(&scores, &critic, None, legal, &mut policy),
                    Ok(expected)
                );
            }
        }
        let rows = (0..n)
            .map(|i| {
                if mask[i] {
                    [scores[i], critic[i]]
                } else {
                    [f64::NAN; 2]
                }
            })
            .collect::<Vec<_>>();
        for (rule, expected) in [
            (Rule::GREEDY, residual * (1. / 3.)),
            (Rule::Visits, residual / 3.),
        ] {
            let mut value = [f64::NAN; 2];
            rule.write_visited_targets(0, rows.as_flattened(), &counts, &mut policy, &mut value)
                .unwrap();
            assert_eq!(value, [0., expected]);
            rule.write_vector_targets(
                0,
                &rows,
                Some(&counts),
                Some(&mask),
                &mut policy,
                &mut value,
            )
            .unwrap();
            assert_eq!(value, [0., expected]);
        }
    }
}

#[test]
fn first_max_follows_input_order_even_for_zero_ties_or_extreme_scores() {
    use crate::utility::GeneralSum;
    let policy = Rule::Argmax;
    let mut rng = Rng::new(7);
    let old = rng.state();
    for score in [f64::MIN, -0., f64::MAX] {
        let pair = [score, if score == 0. { 0. } else { score }];
        assert_eq!(policy.sample_scores(&pair, &mut rng), Ok((0, 1.)));
        assert_eq!(policy.action_estimate(&pair, 0).unwrap().probability, 1.);
        assert_eq!(policy.action_estimate(&pair, 1).unwrap().probability, 0.);
        let edges = [
            Branch::new(9, GeneralSum([12., pair[0]])),
            Branch::new(3, GeneralSum([-4., pair[1]])),
        ];
        let t = policy.targets(1, edges).unwrap();
        assert_eq!(t.policy, [(9, 1.), (3, 0.)]);
        assert_eq!(t.value, Some(GeneralSum([12., score])));
        let mut out = [f64::NAN; 3];
        let value = policy.write_targets(
            &[f64::NAN, score, score],
            Some(&[9, 1, 6]),
            Some(&[false, true, true]),
            &mut out,
        );
        assert_eq!(out, [0., 1., 0.]);
        assert_eq!(value, Ok(score));
    }
    assert_eq!(policy.sample_scores(&[], &mut rng), Err(Error::NoDecision));
    assert_eq!(
        policy.sample_scores(&[1., f64::NAN], &mut rng),
        Err(Error::NonFinite)
    );
    assert_eq!(rng.state(), old);
}

#[test]
fn a_second_critic_reads_the_original_policy_including_ties_masks_and_counts() {
    let max = f64::MAX;
    for n in [3, 19, 64, 65, 257] {
        let mut scores: Vec<_> = (0..n).map(|i| (i % 2) as f64).collect();
        let mut critic: Vec<_> = (0..n)
            .map(|i| if i % 3 == 0 { -max } else { max })
            .collect();
        let visits: Vec<_> = (0..n).map(|i| (i % 7) as u32).collect();
        let mask: Vec<_> = (0..n).map(|i| i % 5 != 0).collect();
        let mut reference = vec![0.; n];
        let mut actual = vec![0.; n];
        let rules = [
            Rule::Visits,
            Rule::GREEDY,
            Rule::Argmax,
            Rule::EpsilonGreedy(0.25),
            Rule::Elite(2),
            Rule::Boltzmann(0.75),
        ];
        for rule in rules {
            let value = rule
                .write_targets_with(&scores, &critic, None, None, &mut actual)
                .unwrap();
            assert_eq!(rule.expected_with(&scores, &critic), Ok(value));
            rule.write_targets(&scores, None, None, &mut reference)
                .unwrap();
            assert_eq!(reference, actual);
        }
        for i in 0..n {
            if !mask[i] {
                scores[i] = f64::INFINITY;
                critic[i] = f64::NAN;
            }
        }
        for rule in rules {
            let value = rule
                .write_targets_with(&scores, &critic, Some(&visits), Some(&mask), &mut actual)
                .unwrap();
            rule.write_targets(&scores, Some(&visits), Some(&mask), &mut reference)
                .unwrap();
            assert_eq!(reference, actual);
            let expected = rule
                .targets(
                    0,
                    (0..n).filter(|&i| mask[i]).map(|i| Branch {
                        action: i,
                        value: scores[i],
                        visits: u64::from(visits[i]),
                    }),
                )
                .unwrap()
                .evaluate(|&i| critic[i])
                .unwrap();
            assert!(value.is_finite());
            assert!((value / max - expected / max).abs() < 1e-14);
        }
    }
}

#[test]
fn reject_a_bad_critic_even_if_the_selector_gives_it_zero_mass() {
    for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(1)] {
        let select = [0., 1.];
        assert_eq!(rule.expected_with(&select, &[1.]), Err(Error::Dimensions));
        assert_eq!(
            rule.expected_with(&select, &[f64::NAN, 1.]),
            Err(Error::NonFinite)
        );
        assert_eq!(
            rule.write_targets_with(&select, &[1.], None, None, &mut [0.; 2]),
            Err(Error::Dimensions)
        );
        assert_eq!(
            rule.write_targets_with(
                &select,
                &[f64::INFINITY, 1.],
                None,
                Some(&[true, true]),
                &mut [0.; 2],
            ),
            Err(Error::NonFinite)
        );
        assert_eq!(
            rule.expected_with(&[f64::NAN, 1.], &select),
            Err(Error::NonFinite)
        );
    }
}

#[test]
fn masked_argmax_respects_original_order_across_blocks_and_the_tail() {
    let mut scores = [-1.; 35];
    let mut critic = std::array::from_fn::<_, 35, _>(|i| 100. + i as f64);
    let mut legal = [false; 35];
    let pick = |x: &[f64], y: &[f64], mask: &[bool]| {
        Rule::Argmax.expected_masked(x, Some(y), None, Some(mask))
    };
    assert_eq!(pick(&scores, &critic, &legal), Err(Error::NoDecision));
    for i in [34, 33, 32, 30, 16, 15, 8, 7, 1] {
        legal[i] = true;
        scores[i] = if i % 2 == 0 { 0. } else { -0. };
        assert_eq!(pick(&scores, &critic, &legal), Ok(critic[i]));
    }
    for i in [0, 23, 34] {
        legal[i] = false;
        critic[i] = f64::NAN;
        assert_eq!(pick(&scores, &critic, &legal), Ok(101.));
        legal[i] = true;
        assert_eq!(pick(&scores, &critic, &legal), Err(Error::NonFinite));
        critic[i] = 0.;
        scores[i] = f64::INFINITY;
        assert_eq!(pick(&scores, &critic, &legal), Err(Error::NonFinite));
        legal[i] = false;
    }
}
