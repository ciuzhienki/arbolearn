use super::*;

fn row(policy: Vec<(usize, f64)>) -> TrainingTargets<usize> {
    TrainingTargets {
        policy,
        value: None,
    }
}

#[test]
fn group_by_action_or_keep_slot_identity_without_changing_the_source() {
    let t = row(vec![(5, 0.25), (2, 0.25), (5, 0.5), (19, 0.)]);
    let mut by_slot = [0.; 4];
    t.write_policy(&mut by_slot, |i, _| Some(i)).unwrap();
    assert_eq!(by_slot, [0.25, 0.25, 0.5, 0.]);
    let mut by_action = [f64::NAN; 6];
    t.write_policy(&mut by_action, |_, &a| (a < 6).then_some(a))
        .unwrap();
    assert_eq!(by_action, [0., 0., 0.25, 0., 0., 0.75]);
    assert_eq!(t.value, None);
    assert_eq!(t.policy.len(), 4);
    // Here the two proposals have disjoint slot support but the same physical action.
    let t = row(vec![(1, 1.), (1, 0.)]);
    assert_eq!(
        t.clone().normalized_overlap(&[0., 1.]).unwrap_err(),
        Error::NoDecision
    );
    let mut first = [0.; 2];
    let mut second = [0.; 2];
    t.write_policy(&mut first, |_, &a| Some(a)).unwrap();
    row(vec![(1, 0.), (1, 1.)])
        .write_policy(&mut second, |_, &a| Some(a))
        .unwrap();
    assert_eq!((first, second), ([0., 1.], [0., 1.]));
}

#[test]
fn check_raw_inputs_before_merging_and_never_leave_a_partial_row() {
    for (t, error) in [
        (row(vec![]), Error::NoDecision),
        (row(vec![(0, 0.1)]), Error::NoDecision),
        (row(vec![(0, 1.2), (0, -0.2)]), Error::NoDecision),
        (row(vec![(0, f64::NAN)]), Error::NoDecision),
        (row(vec![(0, 0.5), (4, 0.5)]), Error::Dimensions),
        (row(vec![(0, 1.), (4, 0.)]), Error::Dimensions),
    ] {
        let mut output = [5.; 2];
        assert_eq!(t.write_policy(&mut output, |_, &a| Some(a)), Err(error));
        assert_eq!(output, [0.; 2]);
    }
    let t = row(vec![(0, 0.5), (1, 0.5)]);
    let mut output = [2.; 2];
    assert_eq!(
        t.write_policy(&mut output, |i, _| (i == 0).then_some(i)),
        Err(Error::Dimensions)
    );
    assert_eq!(output, [0.; 2]);
    assert_eq!(
        t.write_policy(&mut [], |i, _| Some(i)),
        Err(Error::Dimensions)
    );
}

#[test]
fn validate_precision_at_the_source_and_normalize_in_destination_order() {
    let p = f64::from(1_f32 / 3.);
    let t = row(vec![(0, p), (0, p), (1, p)]);
    let mut output = [0.; 2];
    assert_eq!(
        t.write_policy(&mut output, |_, &a| Some(a)),
        Err(Error::NoDecision)
    );
    t.write_policy_with_tolerance(&mut output, |_, &a| Some(a), 1e-6)
        .unwrap();
    assert_eq!(output, [2. / 3., 1. / 3.]);
    for t in [-1., f64::NAN, 1., f64::INFINITY] {
        assert_eq!(
            row(vec![(0, 1.)]).policy_mass_with_tolerance(t),
            Err(Error::NoDecision)
        );
    }
    let mut proposals = vec![(0, 1.)];
    proposals.extend([(1, 1e-17); 128]);
    let t = row(proposals);
    t.write_policy(&mut output, |_, &a| Some(a)).unwrap();
    assert!(output[0] < 1. && output[1] > 0.);
    assert_eq!(output.iter().sum::<f64>(), 1.);
}

#[test]
fn sparse_and_dense_critics_keep_the_same_residual_and_call_order() {
    use crate::utility::GeneralSum;
    let mut scores = [1e18, 3., -1e18, -2.];
    for _ in 0..4 {
        for blocks in [1, 2, 4, 32] {
            for total in [1., 1. - 1e-12] {
                let mut policy = Vec::new();
                let mut payoffs = Vec::new();
                let mut actions = Vec::new();
                for _ in 0..blocks {
                    for (i, q) in scores.into_iter().enumerate() {
                        policy.extend([0., 0.25 * total / f64::from(blocks)]);
                        payoffs.extend([GeneralSum([f64::NAN; 2]), GeneralSum([q, -q])]);
                        actions.extend([5, i % 2]);
                    }
                }
                let dense = evaluate_policy(&policy, &payoffs).unwrap();
                if total == 1. {
                    assert_eq!(dense, GeneralSum([0.25, -0.25]));
                }
                let mut calls = 0;
                let sparse = row(actions.into_iter().zip(policy).collect())
                    .evaluate(|&a| {
                        assert_eq!(a, calls % 2);
                        calls += 1;
                        payoffs[2 * calls - 1]
                    })
                    .unwrap();
                assert_eq!(calls * 2, payoffs.len());
                assert_eq!(dense.0.map(f64::to_bits), sparse.0.map(f64::to_bits));
            }
        }
        scores.rotate_left(1);
    }
}

#[test]
fn sparse_evaluation_keeps_tiny_probabilities_and_signed_zeros() {
    for (policy, values) in [
        ([1e-200, 1.], [1e200, -0.5]),
        ([0.25, 0.75], [-0., 0.]),
        ([0.5, 0.5], [f64::MAX, f64::MAX]),
    ] {
        let sparse = row(policy.into_iter().enumerate().collect());
        assert_eq!(
            sparse.evaluate(|&i| values[i]).unwrap().to_bits(),
            evaluate_policy(&policy, &values).unwrap().to_bits()
        );
    }
}

#[test]
fn slot_order_agrees_for_streams_and_dense_policies() {
    let e = 0.5 * f64::EPSILON;
    let mut p = [1., e, e, POLICY_TOLERANCE - e];
    for accepted in [true, false] {
        let mut slots = p.into_iter();
        let stream = std::iter::from_fn(|| slots.next());
        assert_eq!(crate::root::decision_mass(stream).is_ok(), accepted);
        let expected = if accepted {
            Error::NonFinite
        } else {
            Error::NoDecision
        };
        assert_eq!(evaluate_policy(&p, &[f64::NAN; 4]), Err(expected));
        p.reverse();
    }
}

#[test]
fn wide_uniform_mass_survives_slot_order_rounding() {
    // Equal u32::MAX visit counts have this probability. A single
    // serial sum would fall below 1 - POLICY_TOLERANCE.
    let n = 4_063_233;
    let p = 1. / n as f64;
    let stream = std::iter::repeat_n(p, n);
    let mass = crate::root::decision_mass(stream.clone()).unwrap();
    assert!((mass - 1.).abs() < POLICY_TOLERANCE);
    let mut unknown = stream;
    let iter = std::iter::from_fn(|| unknown.next());
    assert_eq!(crate::root::decision_mass(iter), Ok(mass));
}

#[test]
fn ordered_blocks_use_the_same_boundary_for_dense_and_streamed_labels() {
    let n = crate::root::MASS_BLOCK;
    let mut p = vec![0.; n + 4];
    p[0] = 1.;
    p[n..].fill(f64::EPSILON / 2.);
    p[n + 3] = POLICY_TOLERANCE - f64::EPSILON;
    // Each small term rounds away if accumulated directly into one.
    // Their block sum exceeds the tolerance even after rounding.
    let mut stream = p.iter().copied();
    assert_eq!(
        crate::root::decision_mass(std::iter::from_fn(|| stream.next())),
        Err(Error::NoDecision)
    );
    assert_eq!(
        evaluate_policy(&p, &vec![f64::NAN; p.len()]),
        Err(Error::NoDecision)
    );
    p[n..].fill(0.);
    p[0] = 0.5;
    p[n] = 0.5;
    assert_eq!(evaluate_policy(&p, &vec![2.; p.len()]), Ok(2.));
}

#[test]
fn projection_and_overlap_normalize_the_same_wide_distribution() {
    let n = crate::root::MASS_BLOCK;
    let mut weights = vec![0.; n + 16];
    weights[0] = 1.;
    weights[n..].fill(f64::EPSILON / 8.);
    let target = row(weights.iter().copied().enumerate().collect());
    let mut dense = vec![0.; weights.len()];
    target.write_policy(&mut dense, |i, _| Some(i)).unwrap();
    assert_eq!(dense[0], 1. / (1. + 2. * f64::EPSILON));
    let (overlap, shared) = target.normalized_overlap(&weights).unwrap();
    assert_eq!(overlap, 1.);
    assert!(shared.policy.iter().map(|&(_, p)| p).eq(dense));
}
