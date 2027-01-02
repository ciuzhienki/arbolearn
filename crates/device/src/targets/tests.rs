use super::*;

#[test]
fn flat_and_nested_search_labels_agree_including_zero_prior_padding() {
    let mut out = Outcome {
        action: Some(2),
        visits: vec![3, 0, 1],
        value: vec![0., 0.],
        improved: vec![0.5, 0., 0.5],
        policy_value: vec![0., 0.],
        qvalues: vec![vec![15., 1.], vec![33., 90.], vec![10., 5.]],
    };
    let mut flat = Columns {
        actions: 3,
        players: 2,
        action: vec![2, 2],
        visits: out.visits.repeat(2),
        value: out.value.repeat(2),
        improved: out.improved.repeat(2),
        policy_value: out.policy_value.repeat(2),
        qvalues: out
            .qvalues
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
            .repeat(2),
    };
    for rule in [
        Rule::GREEDY,
        Rule::Visits,
        Rule::Elite(2),
        Rule::Boltzmann(3.),
    ] {
        for player in [0, 1] {
            let sparse = out.targets_with(player, rule).unwrap();
            let dense = flat.targets_with(player, rule).unwrap();
            let snapshot = flat.clone().into_root_scores(player).unwrap();
            assert_eq!(snapshot.targets(rule, 2).unwrap(), dense);
            assert_eq!(snapshot.values(rule, 1).unwrap(), dense.value);
            let expected = [sparse.policy[0].1, 0., sparse.policy[1].1];
            assert_eq!(dense.policy, expected.repeat(2));
            assert_eq!(dense.value, [sparse.value.unwrap(); 2]);
        }
    }
    out.action = None;
    assert!(out.targets_with(0, Rule::GREEDY).is_err());
    flat.action[1] = -1;
    assert_eq!(
        flat.targets_with(0, Rule::GREEDY),
        Err(Error::Root { row: 1 })
    );
    assert_eq!(flat.targets_with(2, Rule::GREEDY), Err(Error::Dimensions));
}

#[test]
fn uneven_groups_match_serial_readout_and_report_the_first_invalid_row() {
    let mut q = (0..1201 * 69).map(|i| (i % 11) as f64).collect::<Vec<_>>();
    let mask = (0..q.len()).map(|i| i % 4 == 1).collect::<Vec<_>>();
    let counts = (1..=q.len() as u32).collect::<Vec<_>>();
    let run = |q: &[f64], workers, rule| {
        TargetColumns::from_scores_parallel(69, q, Some(&counts), Some(&mask), rule, workers)
    };
    for rule in [
        Rule::GREEDY,
        Rule::Visits,
        Rule::Elite(4),
        Rule::Boltzmann(0.1),
    ] {
        let expected = run(&q, 1, rule).unwrap();
        for n in [2, 4, 7, 100] {
            assert_eq!(run(&q, n, rule).unwrap(), expected);
            assert_eq!(
                TargetColumns::values(69, &q, Some(&counts), Some(&mask), rule, n).unwrap(),
                expected.value
            );
        }
    }
    assert_eq!(run(&q, 0, Rule::Visits), Err(Error::Config));
    q[69 * 13] = f64::NAN;
    q[69 * 1101] = f64::INFINITY;
    assert_eq!(run(&q, 4, Rule::Visits), Err(Error::Numerical { row: 13 }));
}

#[test]
fn row_errors_preserve_the_index_and_width_is_checked_before_chunking() {
    let calculate =
        |a, x: &[f64], counts| TargetColumns::from_scores(a, x, counts, None, Rule::Visits);
    assert_eq!(
        TargetColumns::write_policy(1, &[2.], None, None, Rule::GREEDY, 1, &mut []),
        Err(Error::Dimensions)
    );
    assert_eq!(calculate(0, &[2.], None), Err(Error::Dimensions));
    assert_eq!(calculate(2, &[0.; 3], None), Err(Error::Dimensions));
    assert_eq!(
        calculate(2, &[0.; 4], Some(&[1, 2])),
        Err(Error::Dimensions)
    );
    assert_eq!(
        calculate(2, &[0.; 4], Some(&[0, 1, 0, 0])),
        Err(Error::Root { row: 1 })
    );
    assert_eq!(
        calculate(2, &[0., 1., 2., f64::NAN], None),
        Err(Error::Numerical { row: 1 })
    );
}

#[test]
fn wide_visit_and_softmax_values_match_full_rows_for_paired_payoffs() {
    for n in [8, 15, 16, 23, 32, 33, 63, 64, 69, 512, 1027] {
        let scores = (0..n).map(|i| (i % 9) as f64).collect::<Vec<_>>();
        let critic = (0..n).map(|i| (i % 13) as f64 - 6.).collect::<Vec<_>>();
        let mask = (0..n).map(|i| i % 7 != 0).collect::<Vec<_>>();
        let counts = (0..n)
            .map(|i| if i % 3 == 0 { 0 } else { u32::MAX - i as u32 })
            .collect::<Vec<_>>();
        for rule in [Rule::Visits, Rule::Boltzmann(0.5)] {
            let run = |q: &[f64]| {
                let view = RootReadout {
                    rule,
                    actions: n,
                    scores: &scores,
                    critic: Some(q),
                    eligible: Some(&mask),
                    visits: Some(&counts),
                    workers: 1,
                };
                let values = view.values()?;
                let dense = view.targets()?;
                assert_eq!(dense.value, values);
                let mut expected = vec![0.; n];
                let v = rule
                    .write_targets_with(&scores, q, Some(&counts), Some(&mask), &mut expected)
                    .unwrap();
                assert!((v - values[0]).abs() < 1e-12 || values[0] == v);
                for (x, y) in dense.policy.iter().zip(expected) {
                    assert!((x - y).abs() < 1e-12);
                }
                Ok::<_, Error>(values[0])
            };
            run(&critic).unwrap();
            let mut padded = critic.clone();
            padded[0] = f64::INFINITY;
            run(&padded).unwrap();
            padded[3] = f64::NAN;
            assert_eq!(run(&padded), Err(Error::Numerical { row: 0 }));
            for c in [0.1, f64::from_bits(2), f64::MAX] {
                assert_eq!(run(&vec![c; n]), Ok(c));
            }
        }
    }
}

#[test]
fn masked_padding_cannot_change_the_reduction_order() {
    for n in [16, 17, 23, 33, 65, 512] {
        let mut q = vec![0.; n];
        q[0] = 1e16;
        q[1] = 1.;
        q[8] = -1e16;
        let mut mask = vec![true; n];
        mask[n - 1] = false;
        let visits = vec![1; n];
        let selector = vec![0.; n];
        for rule in [Rule::Visits, Rule::Boltzmann(1.), Rule::EpsilonGreedy(1.)] {
            let run = |a: &[f64], b: &[f64]| {
                RootReadout {
                    actions: n,
                    scores: a,
                    critic: Some(b),
                    visits: Some(&visits),
                    eligible: Some(&mask),
                    workers: 1,
                    rule,
                }
                .targets()
                .unwrap()
            };
            let reference = run(&selector, &q);
            for pad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
                let mut altered = q.clone();
                altered[n - 1] = pad;
                let mut other = selector.clone();
                other[n - 1] = pad;
                assert_eq!(run(&selector, &altered), reference, "{rule:?} n={n}");
                assert_eq!(run(&other, &q), reference, "{rule:?} n={n}");
            }
        }
    }
}

#[test]
fn extreme_weighted_payoffs_round_once_in_both_row_layouts() {
    for width in [8, 32, 127, 512] {
        let scores = vec![0.; width];
        let mut live = vec![false; width];
        live[..4].fill(true);
        let mut counts = vec![0; width];
        counts[0] = 3;
        counts[3] = 1;
        for a in [f64::MAX / 8., -f64::MAX / 8.] {
            let mut critic = vec![f64::NAN; width];
            critic[..4].copy_from_slice(&[a, a, a, -a]);
            for rule in [Rule::Visits, Rule::EpsilonGreedy(1.), Rule::Boltzmann(0.5)] {
                let view = RootReadout {
                    rule,
                    actions: width,
                    scores: &scores,
                    critic: Some(&critic),
                    eligible: Some(&live),
                    visits: Some(&counts),
                    workers: 1,
                };
                assert_eq!(view.values().unwrap(), [a / 2.], "{width} {rule:?}");
                assert_eq!(view.targets().unwrap().value, [a / 2.], "{width} {rule:?}");
            }
        }
    }
}

#[test]
fn short_exploration_matches_the_ordered_policy_for_masks_ties_and_near_cancellation() {
    let tiny = f64::from_bits(1);
    for n in [
        8, 9, 15, 16, 17, 24, 29, 31, 32, 33, 39, 40, 47, 48, 55, 56, 63, 64, 65, 96, 97, 127, 128,
        129, 192, 193, 255, 256, 257,
    ] {
        for shift in 0..n.min(64) {
            let mask = (0..n).map(|i| (i + shift) % 5 != 2).collect::<Vec<_>>();
            for samples in [
                [1., 1., -1., 0.],
                [-0., 0., 0., -0.],
                [f64::MAX, -f64::MAX, 1., -1.],
                [0.3, -0.91, 1.35, 0.001],
                [tiny, -tiny, 3. * tiny, -tiny],
                [-f64::MAX, -f64::MAX, -f64::MAX, -f64::MAX],
            ] {
                let q = mask
                    .iter()
                    .zip(samples.into_iter().cycle().skip(shift))
                    .map(|(&on, x)| if on { x } else { f64::NAN })
                    .collect::<Vec<_>>();
                for epsilon in [tiny, 0.1, 0.25, 1.] {
                    let rule = Rule::EpsilonGreedy(epsilon);
                    let mut weights = vec![0.; n];
                    let expected = rule
                        .write_targets(&q, None, Some(&mask), &mut weights)
                        .unwrap();
                    let full = TargetColumns::from_scores(n, &q, None, Some(&mask), rule).unwrap();
                    let value = TargetColumns::values(n, &q, None, Some(&mask), rule, 1).unwrap();
                    assert_eq!(full.policy, weights);
                    assert_eq!(full.value[0].to_bits(), expected.to_bits());
                    assert_eq!(value[0].to_bits(), expected.to_bits());
                    let critic = q
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| if mask[i] { samples[(i + 1) % 4] } else { x })
                        .collect::<Vec<_>>();
                    let view = RootReadout {
                        actions: n,
                        scores: &q,
                        critic: Some(&critic),
                        eligible: Some(&mask),
                        visits: None,
                        rule,
                        workers: 1,
                    };
                    let paired = rule
                        .write_targets_with(&q, &critic, None, Some(&mask), &mut weights)
                        .unwrap();
                    let full = view.targets().unwrap();
                    assert_eq!(full.policy, weights);
                    assert_eq!(full.value[0].to_bits(), paired.to_bits());
                    assert_eq!(view.values().unwrap()[0].to_bits(), paired.to_bits());
                }
            }
        }
    }
}

#[test]
fn visit_decoders_agree_on_padding_counts_and_exact_recovery() {
    use arbolearn::root::Error as Cause;
    for width in [3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24, 31, 64, 65, 512] {
        let mut scores = vec![f64::NAN; width];
        let mut critic = scores.clone();
        let mut mask = vec![0u8; width];
        let mut visits = vec![u32::MAX; width];
        for (i, x, n, m) in [
            (0, f64::MAX, u32::MAX, 128),
            (1, 1., 1, 255),
            (width - 1, -f64::MAX, u32::MAX, 4),
        ] {
            scores[i] = 0.;
            critic[i] = x;
            mask[i] = m;
            visits[i] = n;
        }
        let mut out = vec![-1.; width];
        let value = |q: &[f64], ys: &[f64], ns: &[u32], ps: Option<&mut [f64]>| {
            VisitRow {
                scores: q,
                critic: Some(ys),
                visits: ns,
                eligible: Some(&mask),
            }
            .read_by(|&x| x, |&n| n, |&b| b, ps)
        };
        assert_eq!(value(&scores, &critic, &visits, None), Ok(1. / 8589934591.));
        assert_eq!(
            value(&scores, &critic, &visits, Some(&mut out)),
            Ok(1. / 8589934591.)
        );
        assert_eq!(out[1], 1. / 8589934591.);
        assert_eq!(out[0], out[width - 1]);
        assert_eq!(out.iter().filter(|&&p| p > 0.).count(), 3);
        assert_eq!(
            value(&scores, &critic, &visits, Some(&mut out[1..])),
            Err(Cause::Dimensions)
        );
        assert_eq!(
            value(&scores, &critic, &visits[1..], None),
            Err(Cause::Dimensions)
        );
        assert_eq!(
            value(&scores, &critic[1..], &visits, None),
            Err(Cause::Dimensions)
        );
        assert_eq!(
            value(&scores[1..], &critic[1..], &visits[1..], None),
            Err(Cause::Dimensions)
        );
        visits[width - 1] = 0;
        scores[width - 1] = f64::INFINITY;
        assert_eq!(
            value(&scores, &critic, &visits, None),
            Err(Cause::NonFinite)
        );
        scores[width - 1] = 0.;
        critic[width - 1] = f64::NAN;
        assert_eq!(
            value(&scores, &critic, &visits, Some(&mut out)),
            Err(Cause::NonFinite)
        );
        critic.fill(-0.);
        assert_eq!(
            value(&scores, &critic, &visits, None).unwrap().to_bits(),
            (-0_f64).to_bits()
        );
        visits.fill(0);
        assert_eq!(value(&scores, &critic, &visits, None), Err(Cause::NoVisits));
    }
}

#[test]
fn vector_padding_keeps_the_callers_tie_reduction_width() {
    // The residual sits between the cancellation bounds for 9 and 16
    // slots. Padding a row for SIMD must not select another reduction.
    let mut q = [-1.; 9];
    let mut y = [0.; 9];
    q[0] = 0.;
    q[4] = 0.;
    q[8] = 0.;
    y[0] = 1.;
    y[4] = 1.;
    y[8] = -2. + 70. * f64::EPSILON;
    for rule in [Rule::GREEDY, Rule::Elite(1)] {
        let row = RootReadout::new(q.len(), &q, rule).with_critic(&y);
        let expected = rule.expected_with(&q, &y).unwrap();
        assert_eq!(row.values().unwrap(), [expected]);
        assert_eq!(row.targets().unwrap().value, [expected]);
    }
}

#[test]
fn masked_peaks_cover_every_bit_and_ignore_disabled_nonfinite_slots() {
    for n in [8, 9, 16, 24, 31, 32, 33, 47, 63, 64, 65] {
        for slot in 0..n {
            let mut scores = vec![-1.; n];
            let mut critic = scores.clone();
            let mut mask = vec![true; n];
            let other = (slot + 1) % n;
            let pad = (slot + 2) % n;
            mask[pad] = false;
            scores[pad] = f64::NAN;
            scores[slot] = -0.;
            critic[pad] = f64::INFINITY;
            critic[slot] = -0.;
            critic[other] = 1.;
            for tie in [false, true] {
                if tie {
                    scores[other] = 0.;
                }
                for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(1)] {
                    let mut policy = vec![0.; n];
                    let expected = rule
                        .write_targets_with(&scores, &critic, None, Some(&mask), &mut policy)
                        .unwrap();
                    let read = RootReadout {
                        actions: n,
                        scores: &scores,
                        critic: Some(&critic),
                        eligible: Some(&mask),
                        visits: None,
                        rule,
                        workers: 1,
                    };
                    let full = read.targets().unwrap();
                    assert_eq!(full.policy, policy);
                    assert_eq!(full.value[0].to_bits(), expected.to_bits());
                    assert_eq!(read.values().unwrap()[0].to_bits(), expected.to_bits());
                }
            }
        }
    }
}

mod groups;
mod selection;
