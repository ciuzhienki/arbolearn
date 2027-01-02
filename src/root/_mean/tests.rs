use super::policy_mean;
use crate::root::Branch;
use crate::{
    root::{Rule, evaluate_policy},
    utility::{GeneralSum, ZeroSum},
};

#[cfg(feature = "search")]
#[test]
fn mixed_values_and_afterstates_share_the_signed_numerator() {
    use crate::alloc::mixed_value;

    for scale in [1., 2f64.powi(53)] {
        let initial = GeneralSum([-scale, scale]);
        let mean = GeneralSum([scale / 2., -scale / 2.]);
        let expected = super::with_prediction(initial, mean, 2);
        assert_eq!(expected, GeneralSum([0., 0.]));
        for i in 0..2 {
            let value = mixed_value(initial.0[i], [(1., 2, mean.0[i])]);
            assert_eq!(value, expected.0[i]);
        }
    }
    // Three times the stored third falls short of one by 2^-54.
    let third = 1. / 3.;
    let residual = -2f64.powi(-56);
    assert_eq!(mixed_value(-1., [(1., 3, third)]), residual);
    assert_eq!(super::with_prediction(-1., third, 3), residual);
}

#[cfg(feature = "search")]
#[test]
fn zero_prior_counts_visits_but_adds_no_payoff() {
    use crate::alloc::mixed_value;

    let unsupported = [(0., 1, f64::NAN), (1., 0, f64::INFINITY)];
    assert_eq!(mixed_value(-0., unsupported).to_bits(), (-0f64).to_bits());
    let rows = unsupported.into_iter().chain([(1., 1, 0.5)]);
    assert_eq!(mixed_value(-1., rows), 0.);
    let mut mix = super::Mixture::default();
    mix.add(1., u64::MAX, 0.);
    mix.add(0., u64::MAX, f64::NAN);
    assert_eq!(mix.value(1.), 2f64.powi(-65));
    assert!(mixed_value(1., [(1., 1, f64::NAN)]).is_nan());
    assert!(mixed_value(f64::NAN, [(1., 1, 1.)]).is_nan());
    assert_eq!(super::with_prediction(7., f64::NAN, 0), 7.);
}

#[cfg(feature = "search")]
#[test]
fn mixing_predictions_respects_finite_endpoints() {
    use crate::alloc::mixed_value;

    let m = f64::MAX;
    for (initial, mean, n) in [
        (0.1f64.next_down(), 0.1, 105),
        (m / 2., m, 2),
        (-m, m, 3),
        (m, m, u32::MAX),
    ] {
        for sign in [-1., 1.] {
            let (a, b) = (sign * initial, sign * mean);
            let mixed = mixed_value(a, [(1., n, b)]);
            assert_eq!(mixed, super::with_prediction(a, b, u64::from(n)));
            assert!((a.min(b)..=a.max(b)).contains(&mixed));
        }
    }
}

#[test]
fn epsilon_readers_agree_even_when_the_uniform_part_cancels() {
    let mut row = [1e18, 3., -1e18, -2.];
    assert_eq!(Rule::EpsilonGreedy(1.).expected(&row), Ok(0.25));
    for _ in 0..row.len() {
        for scores in [
            row,
            [1., 1., -6., 0.],
            [f64::MAX, 1., -f64::MAX, 2.],
            [-0., 0., 0., -0.],
        ] {
            for epsilon in [0., 0.01, 0.5, 1.] {
                let rule = Rule::EpsilonGreedy(epsilon);
                let mut policy = [0.; 4];
                let value = rule
                    .write_targets(&scores, None, None, &mut policy)
                    .unwrap();
                assert_eq!(rule.expected(&scores).unwrap().to_bits(), value.to_bits());
                assert_eq!(
                    rule.expected_with(&scores, &scores).unwrap().to_bits(),
                    value.to_bits()
                );
                for (i, &p) in policy.iter().enumerate() {
                    let estimate = rule.action_estimate(&scores, i).unwrap();
                    assert_eq!(estimate.value.to_bits(), value.to_bits());
                    assert_eq!(estimate.probability, p);
                }
            }
        }
        row.rotate_left(1);
    }
}

#[test]
fn extreme_policy_means_round_once_even_with_a_large_residual() {
    // The exact result is representable. Rounding 3 * MAX / 4 before the subtraction loses one bit of the final half.
    for a in [f64::MAX, -f64::MAX] {
        let row = [a, -a];
        let half = a / 2.;
        assert_eq!(evaluate_policy(&[0.75, 0.25], &row), Ok(half));
        assert_eq!(
            Rule::Visits.expected_masked(&row, None, Some(&[1, 3]), None),
            Ok(-half)
        );
        let masked = [a, f64::NAN, -a];
        let live = [true, false, true];
        assert_eq!(
            Rule::EpsilonGreedy(0.5).expected_masked(&masked, None, None, Some(&live)),
            Ok(half.abs())
        );
    }

    // A large absolute sum can leave a result below the upper guard.
    // In units of 2^948 the exact residual is 3/4 + 3 * 64.
    let unit = 2f64.powi(1000);
    let row = [unit.next_up(), -3. * unit * (1. - 2f64.powi(-44))];
    assert_eq!(
        evaluate_policy(&[0.75, 0.25], &row),
        Ok(771. * 2f64.powi(946))
    );
}

#[test]
fn visit_counts_survive_cancellation_across_row_formats() {
    let mut p = [0.; 4];
    let mask = [true, false, true, true];
    let counts = [1, u32::MAX, 3, 6];
    let q = [3., f64::NAN, -1., 0.];
    let rule = Rule::Visits;
    assert_eq!(
        rule.write_targets(&q, Some(&counts), Some(&mask), &mut p),
        Ok(0.)
    );
    assert_eq!(p, [0.1, 0., 0.3, 0.6]);
    // If only the rounded distribution survives, it genuinely has a small positive expectation under these payoffs.
    assert_eq!(evaluate_policy(&p, &q), Ok(0.125 * f64::EPSILON));
    let vectors = q.map(|x| [x, -x]);
    let mut out = [1.; 2];
    assert_eq!(
        rule.write_vector_targets(1, &vectors, Some(&counts), Some(&mask), &mut p, &mut out),
        Ok(())
    );
    assert_eq!(out, [0., 0.]);
    assert_eq!(
        rule.write_visited_targets(0, vectors.as_flattened(), &[1, 0, 3, 6], &mut p, &mut out),
        Ok(())
    );
    assert_eq!(out, [0., 0.]);
    assert_eq!(p, [0.1, 0., 0.3, 0.6]);
}

#[test]
fn branches_accept_more_than_u64_total_visits() {
    let big = u64::MAX;
    for (x, exact) in [
        (1., 2.0_f64.powi(-65)),
        (f64::MAX, f64::MAX * 2.0_f64.powi(-65)),
        (f64::MIN_POSITIVE, 0.),
    ] {
        let mut branches =
            [(big, f64::MAX), (big, -f64::MAX), (1, x)].map(|(visits, value)| Branch {
                action: (),
                visits,
                value,
            });
        for _ in 0..3 {
            let mut p = [0.; 3];
            assert_eq!(Rule::Visits.write_branches(0, &branches, &mut p), Ok(exact));
            branches.rotate_left(1);
        }
    }
}

#[test]
fn cancellation_does_not_reverse_a_decision() {
    let mut payoff = [0.; 16];
    payoff[0] = 1e18;
    payoff[1] = 3.;
    payoff[8] = -1e18;
    payoff[9] = -2.;
    for shift in 0..16 {
        payoff.rotate_left(shift);
        assert_eq!(evaluate_policy(&[1. / 16.; 16], &payoff), Ok(1. / 16.));
        assert_eq!(
            Rule::Boltzmann(1.).expected_masked(&[0.; 16], Some(&payoff), None, None),
            Ok(1. / 16.)
        );
    }
}

#[cfg(feature = "search")]
#[test]
fn partial_chance_support_divides_after_cancellation() {
    // Other outcomes are still unknown. Rounding 5/6 and 1/6 first would leave a spurious -3 * 2^-55 times the payoff scale.
    for unit in [0.125, f64::MIN_POSITIVE, f64::from_bits(1)] {
        for x in [2f64.powi(-950), 1., 2f64.powi(100), 2f64.powi(1020)] {
            let mut rows = [(5. * unit, -x), (unit, 5. * x)];
            for _ in 0..2 {
                assert_eq!(super::conditional_mean(rows.into_iter()), Some(0.));
                let small = x * 2f64.powi(-70);
                let more = rows.into_iter().chain([(unit, small)]);
                assert_eq!(super::conditional_mean(more), Some(small / 7.));
                rows.reverse();
            }
        }
    }
}

#[test]
fn a_dot_overflow_recovers_the_actual_mass_of_both_laws() {
    let t = 2_f64.powi(-54);
    let policy = [1., 2. * t, t, t];
    // Each increment rounds away against one. The exact numerator overflows, but dividing by 1 + 4t first loses only 3/4 of an ulp.
    assert_eq!(crate::root::decision_mass(policy.into_iter()), Ok(1.));
    for sign in [-1., 1.] {
        let m = sign * f64::MAX;
        let q = [m, 0.75 * m, 0.5 * m, 0.5 * m];
        let expected = sign * f64::MAX.next_down();
        assert_eq!(evaluate_policy(&policy, &q), Ok(expected));
        #[cfg(feature = "rl")]
        {
            use crate::{root::joint_value, utility::Backup};
            let law = policy.into_iter().zip(q);
            let edge = |(p, x)| (p, Backup::identity(), x);
            let actions = law
                .clone()
                .map(|(p, x)| (p, std::iter::once(edge((1., x)))));
            let chance = std::iter::once((1., law.map(edge)));
            assert_eq!(joint_value::<_, false>(actions, (1., 1.)), Some(expected));
            assert_eq!(joint_value::<_, false>(chance, (1., 1.)), Some(expected));
        }
    }
}

#[test]
fn a_subnormal_share_can_reverse_the_policy_value() {
    let tiny = f64::from_bits(1);
    let offset = 2_f64.powi(-36);
    for sign in [-1., 1.] {
        let large = sign * 2_f64.powi(1022);
        let unit = sign * f64::EPSILON;
        // tiny * large = unit. Normalizing the tiny weight first would leave it unchanged and reverse the small remainder.
        let policy = [tiny, 0.5, 0.5 + offset];
        let q = [large, -2. * unit * (1. + offset / 2.), 0.];
        let expected = (-unit * (offset / 2.)) / (1. + offset);
        assert_eq!(evaluate_policy(&policy, &q), Ok(expected));
        assert_eq!(
            evaluate_policy(&[tiny, 1.], &[large, -1.25 * unit]),
            Ok(-unit / 4.)
        );
    }
}

#[cfg(feature = "search")]
#[test]
fn partial_chance_support_preserves_a_subnormal_outcome() {
    let tiny = f64::from_bits(1);
    for sign in [-1., 1.] {
        let unit = sign * f64::EPSILON;
        // Dividing tiny by 0.75 rounds back to tiny. That would give
        // -unit/4 instead of the positive multiple unit/12.
        let mut rows = [(tiny, sign * 2_f64.powi(1022)), (0.75, -1.25 * unit)];
        for _ in 0..2 {
            assert_eq!(super::conditional_mean(rows.into_iter()), Some(unit / 12.));
            rows.reverse();
        }
    }
}

#[test]
fn dense_and_sparse_critics_divide_after_cancellation() {
    for offset in [f64::EPSILON, -f64::EPSILON] {
        let last = 0.25 + offset;
        let policy = [0.625, 0., 0.125, last];
        let sparse = crate::root::TrainingTargets {
            policy: policy.into_iter().enumerate().collect(),
            value: None::<f64>,
        };
        for x in [2f64.powi(-950), 1., 2f64.powi(100), 2f64.powi(1020)] {
            let small = x * 2f64.powi(-70);
            let q = [
                GeneralSum([-x, -x, -0.]),
                GeneralSum([f64::NAN; 3]),
                GeneralSum([5. * x, 5. * x, 0.]),
                GeneralSum([0., small, 0.]),
            ];
            let expected = [0., last * small / (1. + offset), -0.].map(f64::to_bits);
            let dense = evaluate_policy(&policy, &q).unwrap();
            let read = sparse.evaluate(|&i| q[i]).unwrap();
            assert_eq!(dense.0.map(f64::to_bits), expected);
            assert_eq!(read.0.map(f64::to_bits), expected);
        }
    }
}

#[test]
fn exact_product_residual_survives_cancellation_on_each_coordinate() {
    let e = f64::EPSILON;
    let rows = [
        (0.25 * (1. + e), GeneralSum([1. - e, -0.])),
        (0.25, GeneralSum([-1., 0.])),
        (0.5, GeneralSum([0., 0.])),
        (0., GeneralSum([f64::NAN, f64::NAN])),
    ];
    let GeneralSum([v, z]) = policy_mean(rows.into_iter());
    assert_eq!(v, -0.25 * e * e);
    assert_eq!(z.to_bits(), (-0_f64).to_bits());
    let x = policy_mean(
        rows.into_iter()
            .map(|(w, GeneralSum([v, _]))| (w, ZeroSum(-v))),
    );
    assert_eq!(x.0, 0.25 * e * e);
}

#[cfg(feature = "search")]
#[test]
fn mixed_value_keeps_payoffs_even_when_the_prior_share_rounds_to_zero() {
    use crate::alloc::mixed_value;
    let big = f64::MAX;
    let p = 2_f64.powi(-120);
    assert_eq!(p / big, 0.);
    for sign in [-1., 1.] {
        let rare = (p, 1, sign * big);
        let main = (big, 1, 0.);
        for edges in [[main, rare], [rare, main]] {
            assert_eq!(mixed_value(0., edges), sign * (2. * p / 3.));
        }
        // Two main edges overflow the unscaled denominator. A late rare edge would lose its weight even before normalization.
        assert_eq!(p * f64::MIN_POSITIVE, 0.);
        let mut edges = [main, main, rare];
        for _ in 0..edges.len() {
            assert_eq!(mixed_value(0., edges), sign * (3. * p / 8.));
            edges.rotate_left(1);
        }
    }
}

#[test]
fn adjacent_floats_bracket_the_exact_weighted_sum() {
    use crate::root::{_binary::average::MeanBounds, Products};
    use std::cmp::Ordering;
    let mut rng = crate::rng::Rng::new(1_299_701);
    let mut scalar = || {
        let x = f64::from_bits(rng.next_u64());
        if x.is_finite() { x } else { 0. }
    };
    for _ in 0..4000 {
        let mut m = MeanBounds::new();
        let rows: [_; 6] = std::array::from_fn(|_| (scalar().abs(), scalar()));
        for &(w, x) in &rows {
            m.add(w, (x, x));
        }
        let (l, h) = m.finish().unwrap();
        assert!(l.is_finite() && h.is_finite());
        assert!(l == h || l.next_up() == h);
        #[cfg(feature = "search")]
        {
            // Compare with the exact midpoint, including the parity of the lower endpoint for halfway cases.
            let mut diff = Products::zero();
            for &(w, x) in &rows {
                diff.add(w, x);
                diff.add(w, x);
                diff.add(w, -l);
                diff.add(w, -h);
            }
            let reference = match diff.sign() {
                Ordering::Less => l,
                Ordering::Greater => h,
                Ordering::Equal if l.to_bits() & 1 == 0 => l,
                Ordering::Equal => h,
            };
            assert_eq!(
                crate::root::_binary::average::conditional_mean(rows.into_iter()),
                reference
            );
        }
        for (b, side) in [(l, Ordering::Greater), (h, Ordering::Less)] {
            // Cross multiply instead of using division as the oracle.
            let mut diff = Products::zero();
            for &(w, x) in &rows {
                diff.add(w, x);
                diff.add(w, -b);
            }
            assert_eq!(diff.sign(), if l == h { Ordering::Equal } else { side });
        }
    }
}
