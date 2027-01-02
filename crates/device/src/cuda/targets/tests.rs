use super::*;
mod cancellation;
mod policies;

fn close(obtained: &[f64], expected: &[f64]) {
    assert_eq!(obtained.len(), expected.len());
    for (i, (&x, &y)) in obtained.iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() <= 2e-12 * y.abs().max(1.),
            "slot {i}: {x} vs {y}"
        );
    }
}

fn compare(width: usize, q: &[f64], mask: Option<&[bool]>, counts: Option<&[u32]>, rules: &[Rule]) {
    let mut device = CudaRootBatch::from_scores(width, q, counts, mask, 0).unwrap();
    let mut owned =
        CudaRootBatch::from_owned_scores(width, q.to_vec(), counts.map(<[u32]>::to_vec), mask, 0)
            .unwrap();
    let mut captured = mask.map(|flags| {
        RootUpload::masked(
            width,
            q,
            flags,
            counts.map(<[u32]>::to_vec),
            |&v| v,
            |&on| on,
        )
        .unwrap()
        .upload(0)
    });
    for &rule in rules {
        let serial = TargetColumns::from_scores(width, q, counts, mask, rule).unwrap();
        let values = device.values(rule).unwrap();
        let full = device.run(rule).unwrap();
        assert_eq!(full.value, values);
        assert_eq!(full.actions, width);
        close(&full.policy, &serial.policy);
        close(&full.value, &serial.value);
        assert_eq!(full, device.run(rule).unwrap());
        assert_eq!(full, owned.run(rule).unwrap());
        if let Some(third) = &mut captured {
            assert_eq!(full, third.run(rule).unwrap());
        }
    }
}

#[test]
fn odd_rows_partial_warps_fractional_elites_and_masked_padding() {
    for n in [1, 7, 31, 32, 33, 65, 511, 512, 513] {
        let len = 7 * n;
        let mask = (0..len)
            .map(|i| i % n == 0 || i % 4 != 2)
            .collect::<Vec<_>>();
        let q = mask
            .iter()
            .enumerate()
            .map(|(i, &on)| {
                if !on {
                    f64::NAN
                } else if i < n {
                    -0.
                } else {
                    (i * 19 % 37) as f64 / 3. - 6.
                }
            })
            .collect::<Vec<_>>();
        let ns = (0..len)
            .map(|i| u32::MAX - i as u32 * 98)
            .collect::<Vec<_>>();
        let available = mask
            .chunks_exact(n)
            .map(|row| row.iter().filter(|&&x| x).count())
            .min()
            .unwrap();
        compare(
            n,
            &q,
            Some(&mask),
            Some(&ns),
            &[
                Rule::GREEDY,
                Rule::Argmax,
                Rule::EpsilonGreedy(0.1),
                Rule::EpsilonGreedy(1.),
                Rule::Boltzmann(0.25),
                Rule::Visits,
                Rule::Elite(1),
                Rule::Elite(available.min(4)),
                Rule::Elite(available.div_ceil(2)),
                Rule::Elite(available),
            ],
        );
    }
}

#[test]
fn large_elite_ranks_preserve_order_across_zero_and_the_sign_bit() {
    let q = [
        0., -0., -1., -5., 6., 7., -12., 0., -0., -3., 4., 5., -8., 0.,
    ];
    let ranks = (1..=q.len()).map(Rule::Elite).collect::<Vec<_>>();
    compare(q.len(), &q, None, None, &ranks);
}

#[test]
fn scale_before_summing_and_rescale_a_difference_that_overflows() {
    let m = f64::MAX;
    compare(
        3,
        &[m, m, m, -m, -m, -m, m, -m, m],
        None,
        None,
        &[
            Rule::Visits,
            Rule::Boltzmann(m),
            Rule::GREEDY,
            Rule::Boltzmann(f64::MIN_POSITIVE),
        ],
    );
    compare(
        2,
        &[f64::NAN, -m],
        Some(&[false, true]),
        None,
        &[Rule::Boltzmann(f64::MIN_POSITIVE)],
    );
}

#[test]
fn a_failed_rule_leaves_the_resident_inputs_available() {
    let load = |q: &[f64], mask: Option<&[bool]>, counts: Option<&[u32]>| {
        CudaRootBatch::from_scores(2, q, counts, mask, 0)
    };
    assert!(matches!(
        load(&[f64::NAN, 0.], None, None),
        Err(Error::Numerical { row: 0 })
    ));
    assert!(matches!(
        load(&[0.; 2], Some(&[false; 2]), None),
        Err(Error::Root { row: 0 })
    ));
    let mut batch = load(
        &[5., 4., 3., 2.],
        Some(&[true, true, false, true]),
        Some(&[1, 2, 3, 0]),
    )
    .unwrap();
    assert_eq!(batch.run(Rule::Visits), Err(Error::Root { row: 1 }));
    for rule in [
        Rule::Elite(2),
        Rule::Boltzmann(0.),
        Rule::EpsilonGreedy(f64::NAN),
    ] {
        assert_eq!(batch.values(rule), Err(Error::Config));
    }
    assert_eq!(batch.values(Rule::GREEDY).unwrap(), [5., 2.]);
}

#[test]
fn host_columns_keep_each_completed_transfer_across_runs_and_drop() {
    let scores = [1., 3., 4., 1., -2., -1.5];
    let mut batch = CudaRootBatch::from_scores(3, &scores, None, None, 0).unwrap();
    let a = batch.read(Rule::GREEDY).unwrap();
    let b = batch.read_values(Rule::Elite(2)).unwrap();
    let c = batch.run(Rule::Visits).unwrap();
    drop(batch);
    assert_eq!(a.policy.as_slice(), &[0., 0., 1., 1., 0., 0.]);
    assert_eq!(a.value.as_ref(), &[4., 1.]);
    assert_eq!(b.into_vec(), [3.5, -0.25]);
    close(&c.value, &[8. / 3., -2.5 / 3.]);
}

#[test]
fn implicit_counts_are_uniform_over_eligible_actions_only() {
    let q = [2., f64::NAN, 2., 4., 0., 3.];
    let mask = [true, false, true, false, true, true];
    let rules = [Rule::Visits, Rule::GREEDY, Rule::Boltzmann(0.5)];
    compare(3, &q, Some(&mask), None, &rules);
    compare(3, &q, Some(&mask), Some(&[1, u32::MAX, 1, 7, 0, 2]), &rules);
}

#[test]
fn uploaded_masks_validate_live_scores_before_substitution() {
    let flags = [false, true, true, true, false, true];
    let counts = [1, 0, 0, 2, 0, 3];
    for bad in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        let scores = [bad, 7., 6., 2., bad, bad];
        for supplied in [None, Some(&counts[..])] {
            let cpu = TargetColumns::validate(3, &scores, Some(&flags)).unwrap_err();
            assert_eq!(cpu, Error::Numerical { row: 1 });
            let gpu = CudaRootBatch::from_scores(3, &scores, supplied, Some(&flags), 0);
            assert_eq!(gpu.err(), Some(cpu));
        }
    }
    for (n, mask) in [(0, &flags[..]), (6, &flags[..5]), (5, &flags[..5])] {
        assert!(matches!(
            CudaRootBatch::from_scores(3, &[1.; 6][..n], None, Some(mask), 0),
            Err(Error::Dimensions)
        ));
    }
}

#[test]
fn choose_the_first_bad_row_across_host_checks_and_device_lookups() {
    use crate::{TraceSteps, VTraceSteps};
    let q = [5., 0.];
    let mask = [true, false];
    let mut gpu = CudaRootBatch::from_scores(2, &q, None, Some(&mask), 0).unwrap();
    let n = 139;
    let d = vec![1.; n];
    let r = vec![0.; n];
    let ids = vec![0; n];
    for (unavailable, bad) in [(0, 1), (32, 31), (1, 123), (129, 135), (130, 129)] {
        let expected = Some(Error::Transition {
            row: unavailable.min(bad),
        });
        let mut current = vec![0; n];
        current[unavailable] = 1;
        let mut next = vec![0; n - 1];
        next[unavailable] = 1;
        let mut behavior = vec![1.; n];
        behavior[bad] = 0.;
        let states = VTraceSteps {
            bootstrap_roots: None,
            lanes: 1,
            rewards: &r,
            discounts: &d,
            roots: Some(&ids),
            actions: &current,
            behavior: &behavior,
            cuts: None,
            bootstrap: Some(&r),
        };
        let actions = TraceSteps {
            lanes: 1,
            rewards: &r,
            discounts: &d,
            successors: Some(&ids),
            next_actions: &next,
            behavior: Some(&behavior[..n - 1]),
        };
        assert_eq!(
            states
                .from_scores(2, &q, None, Some(&mask), Rule::Visits, 1)
                .err(),
            expected
        );
        assert_eq!(
            actions
                .from_scores(2, &q, None, Some(&mask), Rule::Visits, 1)
                .err(),
            expected
        );
        assert_eq!(gpu.vtrace(states, Rule::Visits).err(), expected);
        assert_eq!(gpu.traces(actions, Rule::Visits).err(), expected);
        assert_eq!(gpu.values(Rule::Visits).unwrap(), [5.]);
    }
}

#[test]
fn capture_reads_foreign_arrays_once_and_checks_every_row_before_upload() {
    use std::cell::Cell;
    let q = vec![1f32, -2., f32::NAN, 3.];
    let flags = vec![255u8, 1, 0, 2];
    let n = Cell::new(0);
    let m = Cell::new(0);
    let snap = RootUpload::masked(
        2,
        &q,
        &flags,
        Some(vec![1, 2, 9, 0]),
        |&v| {
            n.set(n.get() + 1);
            f64::from(v)
        },
        |&flag| {
            m.set(m.get() + 1);
            flag != 0
        },
    )
    .unwrap();
    drop((q, flags));
    assert_eq!((n.get(), m.get()), (4, 4));
    let mut uploaded = snap.upload(0);
    assert_eq!(uploaded.run(Rule::Visits), Err(Error::Root { row: 1 }));
    assert_eq!(uploaded.values(Rule::GREEDY).unwrap(), [1., 3.]);
    let capture =
        |q: &[f64], mask: &[bool], ns| RootUpload::masked(2, q, mask, ns, |&x| x, |&b| b).err();
    assert_eq!(capture(&[0., 1.], &[true], None), Some(Error::Dimensions));
    assert_eq!(
        capture(&[0., 1.], &[true; 2], Some(vec![1])),
        Some(Error::Dimensions)
    );
    assert_eq!(
        capture(&[0., 1., f64::NAN, 0.], &[false, false, true, true], None),
        Some(Error::Root { row: 0 })
    );
    assert_eq!(
        capture(&[0., 1., f64::NEG_INFINITY, 0.], &[true; 4], None),
        Some(Error::Numerical { row: 1 })
    );
}

#[test]
fn value_only_reductions_use_the_critic_including_tied_extremes() {
    let q = [3., f64::NAN, 3., 2., -f64::MAX, -f64::MAX, 0., -f64::MAX];
    let mask = [true, false, true, true, true, true, false, true];
    let payoffs = [7., f64::INFINITY, -1., 4., 1., 3., f64::NAN, 5.];
    let mut batch =
        CudaRootBatch::from_owned_pair(4, q.to_vec(), payoffs.to_vec(), None, Some(&mask), 0)
            .unwrap();
    for (rule, expected) in [
        (Rule::Argmax, [7., 1.]),
        (Rule::GREEDY, [3., 3.]),
        (Rule::Elite(1), [3., 3.]),
    ] {
        let values = batch.values(rule).unwrap();
        close(&values, &expected);
        assert_eq!(values, batch.run(rule).unwrap().value);
    }
    let soft = Rule::Boltzmann(0.25);
    assert_eq!(batch.values(soft).unwrap(), batch.run(soft).unwrap().value);
}

#[test]
fn first_maximum_reads_the_earliest_eligible_critic_across_warps() {
    for width in [33, 65, 137, 512, 891] {
        let mut q = vec![-f64::MAX; width * 3];
        let mut mask = vec![true; q.len()];
        mask[..31].fill(false);
        q[width + 30] = -0.;
        q[width + 32] = 0.;
        q[width * 2] = f64::INFINITY;
        mask[width * 2] = false;
        q[width * 3 - 1] = f64::MAX;
        let v = (0..q.len()).map(|i| i as f64).collect();
        let mut batch =
            CudaRootBatch::from_owned_pair(width, q, v, Some(vec![1; mask.len()]), Some(&mask), 0)
                .unwrap();
        let expected = [31., (width + 30) as f64, (width * 3 - 1) as f64];
        assert_eq!(batch.values(Rule::Argmax).unwrap(), expected);
        let got = batch.run(Rule::Argmax).unwrap();
        assert_eq!(got.value, expected);
        for (row, pi) in got.policy.chunks_exact(width).enumerate() {
            let first = expected[row] as usize % width;
            assert_eq!(pi[first], 1.);
            assert_eq!(pi.iter().filter(|&&p| p != 0.).count(), 1);
        }
        assert_eq!(
            batch.values(Rule::Visits).unwrap(),
            batch.run(Rule::Visits).unwrap().value
        );
    }
}

#[test]
fn ratios_guard_overflow_tiny_payoffs_cancellation_and_empty_lanes() {
    let unit = f64::from_bits(1);
    for width in [2, 33, 128, 513] {
        let max = u32::MAX;
        let q = vec![-f64::MAX; width];
        let mut v = vec![f64::NAN; width];
        let mut visits = vec![max; width];
        let mut flags = vec![false; width];
        flags[0] = true;
        flags[width - 1] = true;
        for (a, b, n, m) in [
            (1.0e300, 1.0e299, max, max),
            (f64::MAX, f64::MAX / 2., 1, 1),
            (f64::MAX, -f64::MAX, 1, 1),
            (unit, 3. * unit, 1, 1),
            (1., -1. + f64::EPSILON, 1, 1),
            (f64::MAX, unit, 0, max),
        ] {
            v[0] = a;
            v[width - 1] = b;
            visits[0] = n;
            visits[width - 1] = m;
            // All live scores can be the smallest finite number. Empty
            // lanes should contribute no ties, including for epsilon one.
            let mut batch = CudaRootBatch::from_owned_pair(
                width,
                q.clone(),
                v.clone(),
                Some(visits.clone()),
                Some(&flags),
                0,
            )
            .unwrap();
            for rule in [
                Rule::Visits,
                Rule::GREEDY,
                Rule::Elite(1),
                Rule::Boltzmann(0.25),
                Rule::Boltzmann(0.7),
                Rule::EpsilonGreedy(0.125),
                Rule::EpsilonGreedy(1.),
                Rule::EpsilonGreedy(unit),
            ] {
                let mut policy = vec![0.; width];
                let expected = rule
                    .write_targets_with(&q, &v, Some(&visits), Some(&flags), &mut policy)
                    .unwrap();
                let values = batch.values(rule).unwrap();
                let full = batch.run(rule).unwrap();
                assert_eq!(values, full.value);
                close(&full.policy, &policy);
                if expected.abs() < f64::MIN_POSITIVE {
                    assert_eq!(values, [expected]);
                } else {
                    close(&values, &[expected]);
                }
            }
        }
    }
}

#[test]
fn local_winners_that_lose_in_another_lane_drop_their_payoffs() {
    let mut scores = vec![1.; 134];
    let mut payoffs = vec![4.; 134];
    scores[0] = 2.;
    scores[5] = 3.;
    scores[32] = 3.;
    scores[64] = 3.;
    payoffs[0] = 11.;
    payoffs[5] = 2.;
    payoffs[32] = -2.;
    payoffs[64] = 6.;
    let mut batch = CudaRootBatch::from_owned_pair(67, scores, payoffs, None, None, 0).unwrap();
    let all = (4. * 63. + 11. + 2. - 2. + 6.) / 67.;
    let rule = Rule::EpsilonGreedy(0.25);
    let values = batch.values(rule).unwrap();
    close(&values, &[all * 0.25 + 1.5, 4.]);
    assert_eq!(values, batch.run(rule).unwrap().value);
}

#[test]
fn normalize_exact_integer_cancellation_only_once() {
    let mut batch = CudaRootBatch::from_scores(
        3,
        &[3., -1., 0., 0., 0., 0.],
        Some(&[1, 3, 6, 1, 3, 6]),
        None,
        0,
    )
    .unwrap();
    let values = batch.values(Rule::Visits).unwrap();
    assert_eq!(values, [0.; 2]);
    assert_eq!(values, batch.run(Rule::Visits).unwrap().value);
}

#[test]
fn a_weight_that_rounds_to_zero_cannot_change_the_payoff_range() {
    let mut one = CudaRootBatch::from_scores(4, &[0.7, 0.7, 0.7, -0.045], None, None, 0).unwrap();
    let rule = Rule::Boltzmann(0.001);
    let result = one.run(rule).unwrap();
    assert_eq!(result.policy[3], 0.);
    assert_eq!(result.value, [0.7]);
    assert_eq!(one.values(rule).unwrap(), result.value);

    let unit = f64::from_bits(1);
    let rule = Rule::Boltzmann(1.);
    for (q, y, exact) in [
        (vec![0., 0., 0., -745.], vec![0.1, 0.1, 0.1, 0.2], 0.1),
        (
            vec![0., 0., -745.],
            vec![3. * unit, 5. * unit, f64::MAX],
            4. * unit,
        ),
    ] {
        let mut policy = vec![0.; q.len()];
        assert_eq!(
            rule.write_targets_with(&q, &y, None, None, &mut policy),
            Ok(exact)
        );
        let mut batch = CudaRootBatch::from_owned_pair(q.len(), q, y, None, None, 0).unwrap();
        assert_eq!(batch.values(rule).unwrap(), [exact]);
        let full = batch.run(rule).unwrap();
        assert_eq!(full.policy.last(), Some(&0.));
        assert_eq!(full.value, [exact]);
    }
}

#[test]
fn weighted_opposites_in_the_same_lane_cancel() {
    let values = [0.1, 1e-224, 1e111, 1e263, 1e300];
    let mut q = vec![0.; values.len() * 33];
    let mut visits = vec![0; q.len()];
    for (i, &v) in values.iter().enumerate() {
        q[i * 33] = v;
        q[i * 33 + 32] = -v;
        visits[i * 33] = 3;
        visits[i * 33 + 32] = 3;
    }
    let mut roots = CudaRootBatch::from_scores(33, &q, Some(&visits), None, 0).unwrap();
    assert_eq!(roots.values(Rule::Visits).unwrap(), [0.; 5]);
    assert_eq!(roots.run(Rule::Visits).unwrap().value, [0.; 5]);
}
