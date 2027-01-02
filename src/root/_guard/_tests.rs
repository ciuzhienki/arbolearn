use super::*;

#[test]
fn either_a_win_or_a_loss_can_have_an_uncertain_tail() {
    let baseline = [0.5, 0.5, 0., 0.];
    let candidate = [0., 0., 0.5, 0.5];
    let full = [(-1., 0.), (0., 2.), (3., 4.), (1., 1.)];
    assert_eq!(
        guard_policy(&baseline, &candidate, &full),
        Ok(candidate.to_vec())
    );
    let loss = [(0., 3.), (2., 4.), (2., 5.), (1., 10.)];
    assert_eq!(
        guard_policy(&baseline, &candidate, &loss),
        Ok(baseline.to_vec())
    );
    // Move half with gain 2. Spend the credit at cost 4 per unit.
    let partial = [(0., 4.), (0., 1.), (0., 5.), (3., 4.)];
    assert_eq!(
        guard_policy(&baseline, &candidate, &partial),
        Ok(vec![0.25, 0., 0.25, 0.5])
    );
}

#[test]
fn zero_bounds_break_ties_by_slot_in_both_directions() {
    let baseline = [1., 0., 0., 0.];
    let candidate = [0., 0.25, 0.375, 0.375];
    let bounds = [(1., 1.), (2., 2.), (-0., 0.), (0., 0.)];
    assert_eq!(
        guard_policy(&baseline, &candidate, &bounds),
        Ok(vec![0.5, 0.25, 0.25, 0.])
    );

    let donors = [(0., 0.), (-0., -0.), (-1., -1.), (1., 1.)];
    assert_eq!(
        guard_policy(&[0.5, 0.5, 0., 0.], &[0., 0., 0.75, 0.25], &donors),
        Ok(vec![0., 0.5, 0.25, 0.25])
    );
}

#[test]
fn tied_limits_follow_slot_order_and_preserve_repeated_draws() {
    let proposal = TrainingTargets {
        policy: vec![('a', 0.), ('a', 0.), ('b', 0.75), ('c', 0.25)],
        value: Some([9., 1.]),
    };
    let moved = proposal
        .guarded(
            &[0.5, 0.5, 0., 0.],
            &[(1., 1.), (1., 1.), (0., 0.), (2., 2.)],
        )
        .unwrap();
    assert_eq!(
        moved.policy,
        [('a', 0.), ('a', 0.5), ('b', 0.25), ('c', 0.25)]
    );
    assert_eq!(moved.value, None);
}

#[test]
fn all_weights_are_checked_before_reusing_a_policy() {
    let good = [(0., 1.)];
    assert_eq!(guard_policy(&[], &[], &[]), Err(Error::NoDecision));
    assert_eq!(guard_policy(&[1.], &[1.], &[]), Err(Error::Dimensions));
    assert_eq!(
        guard_policy(&[1.], &[1., 0.], &good),
        Err(Error::Dimensions)
    );
    for row in [[f64::NAN], [0.5], [1.01], [-1.]] {
        assert_eq!(guard_policy(&[1.], &row, &good), Err(Error::NoDecision));
        assert_eq!(guard_policy(&row, &[1.], &good), Err(Error::NoDecision));
    }
    assert_eq!(
        guard_policy(&[1.], &[1.], &[(1., 0.)]),
        Err(Error::InvalidRule)
    );
    for bad in [(0., f64::NAN), (-f64::INFINITY, 3.)] {
        assert_eq!(
            guard_policy(&[1., 0.], &[0., 1.], &[bad, good[0]]),
            Err(Error::NonFinite)
        );
        assert_eq!(
            guard_policy(&[1., 0.], &[0., 1.], &[good[0], bad]),
            Err(Error::NonFinite)
        );
        assert_eq!(
            guard_policy(&[1., 0.], &[1., 0.], &[good[0], bad]),
            Ok(vec![1., 0.])
        );
    }
}

#[test]
fn probabilities_are_relative_even_when_the_input_mass_is_close_to_one() {
    let b = [0.5, 0.5];
    let high = [0.5 + 1e-11, 0.5 + 2e-11];
    let bounds = [(8., 8.), (4., 4.)];
    // Without normalization both raw changes are positive.
    assert_eq!(guard_policy(&b, &high, &bounds), Ok(b.to_vec()));
    assert_eq!(guard_policy(&high, &b, &bounds), Ok(b.to_vec()));
    let acceptable = [0.5 + 1e-11, 0.5 - 2e-11];
    assert_eq!(
        guard_policy(&b, &acceptable, &bounds),
        Ok(acceptable.to_vec())
    );
}

#[test]
fn very_large_gaps_offsets_and_subnormals_keep_the_sign() {
    let (a, b) = ([1., 0.], [0., 1.]);
    let tiny = f64::from_bits(1);
    for (low, high) in [
        (-f64::MAX, f64::MAX),
        (f64::MAX.next_down(), f64::MAX),
        (-tiny, tiny),
        (tiny, tiny + tiny),
    ] {
        let bounds = [(low, low), (high, high)];
        assert_eq!(guard_policy(&a, &b, &bounds), Ok(b.to_vec()));
        assert_eq!(guard_policy(&b, &a, &bounds), Ok(b.to_vec()));
    }
    let m = f64::MAX;
    let result = guard_policy(
        &[0.5, 0.5, 0., 0.],
        &[0., 0., 0.75, 0.25],
        &[(m, m), (-m, -m), (-m, -m), (m, m)],
    )
    .unwrap();
    let value = result[0] - result[1] - result[2] + result[3];
    assert!((0. ..1e-12).contains(&value));
    assert_eq!(result[3], 0.25);
    // Scaling tiny terms away must not pass a harmful switch.
    let p = [0.5, 0.5, 0.];
    assert_eq!(
        guard_policy(&p, &[0.5, 0., 0.5], &[(m, m), (tiny, tiny), (0., 0.)]),
        Ok(p.to_vec())
    );
}

fn moved(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).map(|(a, b)| (a - b).abs()).sum::<f64>() * 0.5
}

// Check every corner of the uncertainty box without reproducing the optimizer.
fn worst(p: &[f64], q: &[f64], bounds: &[Bounds]) -> f64 {
    let pm = p.iter().sum::<f64>();
    let qm = q.iter().sum::<f64>();
    (0..1 << bounds.len())
        .map(|corner| {
            bounds
                .iter()
                .enumerate()
                .map(|(i, &(l, h))| {
                    let value = if corner & (1 << i) == 0 { l } else { h };
                    (q[i] / qm - p[i] / pm) * value
                })
                .sum::<f64>()
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn no_feasible_lattice_point_keeps_more_of_the_proposal() {
    let mut rows = Vec::new();
    for a in 0..=4 {
        for b in 0..=4 - a {
            for c in 0..=4 - a - b {
                rows.push([a, b, c, 4 - a - b - c].map(|n| f64::from(n) * 0.25));
            }
        }
    }
    for bounds in [
        [(-2., -1.), (0., 0.), (-1., 1.), (2., 2.)],
        [(0., 2.), (4., 5.), (0., 2.), (-7., -3.)],
        [(1., 1.); 4],
    ] {
        for p in &rows {
            for q in &rows {
                let applied = guard_policy(p, q, &bounds).unwrap();
                decision_mass(applied.iter().copied()).unwrap();
                let between =
                    |r: &[f64]| (0..4).all(|i| (p[i].min(q[i])..=p[i].max(q[i])).contains(&r[i]));
                assert!(between(&applied));
                assert!(worst(p, &applied, &bounds) >= -1e-14);
                for other in &rows {
                    if between(other) && worst(p, other, &bounds) >= 0. {
                        assert!(
                            moved(p, other) <= moved(p, &applied) + 1e-12,
                            "{p:?} {q:?} {bounds:?} {applied:?} {other:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn resolve_a_single_subnormal_loss_and_an_exact_decimal_tie() {
    let h = 2. * f64::MIN_POSITIVE;
    let l = h.next_down();
    assert_eq!(l / 2., f64::MIN_POSITIVE);
    let b = [1., 0.];
    let q = [0., 1.];
    assert_eq!(guard_policy(&b, &q, &[(-2., h), (l, 2.)]), Ok(b.to_vec()));
    assert_eq!(guard_policy(&b, &q, &[(-2., l), (h, 2.)]), Ok(q.to_vec()));

    let b = [0.1, 0.2, 0.7];
    let q = [0.2, 0.1, 0.7];
    assert_eq!(
        guard_policy(&b, &q, &[(1., 1.), (1., 1.), (0., 0.)]),
        Ok(q.to_vec())
    );
    assert_eq!(
        guard_policy(&b, &q, &[(1., 1.), (1., 1_f64.next_up()), (0., 0.)]),
        Ok(b.to_vec())
    );
}
