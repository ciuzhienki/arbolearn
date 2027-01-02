use super::*;
use crate::{root::Rule, utility::GeneralSum};

#[test]
fn lifted_normalization_preserves_every_rounding_boundary() {
    let peak = prior_peak([0., -750.].into_iter(), 1.).unwrap();
    assert!(peak.lift);
    // Below 2^53 the cutoff itself could round up to a normal value. Fall back to the original quotient.
    let mut at_minimum = [f64::MIN_POSITIVE];
    peak.normalize(&mut at_minimum, (2. / f64::EPSILON).next_down());
    assert_eq!(at_minimum[0].to_bits(), 1);
    for exponent in [53, 363, 415, 512, 639, 703] {
        for fraction in [1., 1.25, 1.5, 2_f64.next_down()] {
            let sum = fraction * 2_f64.powi(exponent);
            let half = fraction * 2_f64.powi(exponent - 1075);
            let mut row = [
                -0.,
                0.,
                half.next_down(),
                half,
                half.next_up(),
                3. * half,
                sum * f64::MIN_POSITIVE,
                sum * f64::EPSILON,
                sum,
            ];
            let expected = row.map(|w| (w / sum).to_bits());
            peak.normalize(&mut row, sum);
            assert_eq!(row.map(f64::to_bits), expected);
            assert_eq!(row[3].to_bits(), 0);
            assert_eq!(row[4].to_bits(), 1);
        }
    }
}

#[test]
fn action_prior_and_actor_choose_one_policy_for_all_players() {
    let arms = [
        Branch::new('a', GeneralSum([102., -1.])),
        Branch::new('b', GeneralSum([2., 1.])),
        Branch::new('c', GeneralSum([0., 1000.])),
    ];
    let beta = 2.0_f64.ln();
    let t = prior_targets(1, arms, &[2., 1., 0.], beta).unwrap();
    // Action b has a 4:1 likelihood ratio and 1:2 prior odds.
    assert_eq!(t.policy, [('a', 1. / 3.), ('b', 2. / 3.), ('c', 0.)]);
    let value = t.value.unwrap().0;
    assert!((value[0] - 106. / 3.).abs() < 1e-12 && (value[1] - 1. / 3.).abs() < 1e-15);
    assert_eq!(
        prior_targets(0, arms, &[2., 1., 0.], 0.).unwrap().policy,
        [('a', 2. / 3.), ('b', 1. / 3.), ('c', 0.)]
    );
    for beta in [0.5, 2., 16.] {
        assert_eq!(
            prior_targets(0, arms, &[1.; 3], beta),
            Rule::Boltzmann(1. / beta).targets(0, arms)
        );
    }
}

#[test]
fn wide_prior_scaling_preserves_close_decisions_and_the_critic() {
    let c = 2_f64.powi(54);
    for update in [
        PriorUpdate::new(0.),
        PriorUpdate::new(2.),
        PriorUpdate::new(2.).with_max_kl(0.),
    ] {
        let project = |t: f64| {
            let mut weights = [0.; 2];
            let v = update
                .write_targets_with(&[0.; 2], &[-c, c], &[t.next_down(), t], &mut weights)
                .unwrap();
            (weights, v)
        };
        let (weights, v) = project(1.);
        assert!(weights[1] > weights[0] && v > 0.);
        for t in [2_f64.powi(-500), 2_f64.powi(500)] {
            assert_eq!(project(t), (weights, v));
        }
    }
    let mut out = Vec::new();
    // Neither the largest prior nor the largest score is competitive.
    for t in [2_f64.powi(-500), 2_f64.powi(500)] {
        improved_policy(
            &[t.next_down(), t, f64::MAX, f64::from_bits(1)],
            &[0., 0., -2000., 1.],
            1.,
            &mut out,
        );
        assert!(out[1] > out[0]);
    }
    for sign in [1., -1.] {
        for t in [1., 2_f64.powi(-500), 2_f64.powi(500)] {
            improved_policy(&[t, 0., t], &[0., f64::MAX, f64::EPSILON], sign, &mut out);
            assert_eq!(out[1], 0.);
            assert!(sign * (out[2] - out[0]) > 0.);
        }
    }
}

#[test]
fn a_negligible_branch_cannot_perturb_a_representable_tail() {
    let r = 2_f64.powi(-100);
    let tiny = f64::from_bits(1);
    let mut out = Vec::new();
    for x in [r.next_down(), r, r.next_up()] {
        for gap in [0., -1.] {
            let scores = [0., gap, -2000.];
            improved_policy(&[1., x, 0.], &scores, 1., &mut out);
            let expected = out.clone();
            for t in [1., 2_f64.powi(500), 2_f64.powi(-500)] {
                improved_policy(&[t, t * x, tiny], &scores, 1., &mut out);
                assert_eq!(out, expected);
            }
        }
    }
    for t in [2_f64.next_down(), 2.] {
        improved_policy(&[t, tiny], &[0.; 2], 1., &mut out);
        assert_eq!(out[1], tiny / t);
    }
}

#[test]
fn tiny_or_large_support_can_offset_a_large_value_gap() {
    let tiny = f64::from_bits(1);
    let mut out = Vec::new();
    // Both weights underflow or overflow in an unshifted product.
    for (p, q) in [([tiny, tiny], [1., 2.]), ([f64::MAX; 2], [1., 2.])] {
        improved_policy(&p, &q, 1., &mut out);
        assert!((out[1] - 1. / (1. + (-1f64).exp())).abs() < 1e-13);
    }
    improved_policy(&[1e-291, 1.], &[0., -746.], 1., &mut out);
    assert!(out[1] > 0.);
    improved_policy(&[1., f64::MAX], &[0., -760.], 1., &mut out);
    let expected = (f64::MAX.ln() - 760.).exp();
    assert!((out[1] / expected - 1.).abs() < 1e-13);
    improved_policy(&[1., 1.], &[-f64::MAX, f64::MAX], -1. / f64::MAX, &mut out);
    assert!((out[0] - 1. / (1. + (-2f64).exp())).abs() < 1e-15);
    improved_policy(&[0.; 2], &[1., -2.], 2., &mut out);
    assert_eq!(out, [0., 0.]);
}

#[test]
fn a_representable_tail_survives_before_the_critic_reads_it() {
    let q = [0., -750.];
    let prior = [1e-35, 1e35];
    let mut policy = [0.; 2];
    let update = PriorUpdate::new(1.);
    let value = update
        .write_targets_with(&q, &[0., 1e300], &prior, &mut policy)
        .unwrap();
    // The odds are exp(-750) * 1e70. Rounding the exponential alone gives zero.
    let expected = 1.9016849634750063e-256;
    assert!((policy[1] / expected - 1.).abs() < 1e-14);
    assert!((value / (expected * 1e300) - 1.).abs() < 1e-14);

    let mut report = Vec::new();
    for (p, gap, tail) in [
        (0.5, 745., f64::from_bits(1)),
        (1e-35, 675., 7.09945017032607e-294),
    ] {
        for sign in [1., -1.] {
            improved_policy(&[p, p, 0.], &[0., -sign * gap, sign], sign, &mut report);
            assert_eq!(report[0], 1.);
            assert!((report[1] / tail - 1.).abs() < 1e-14);
            assert_eq!(report[2], 0.);
        }
    }
}

#[test]
fn invalid_prior_or_payoff_never_produces_labels() {
    let arms = [Branch::new(1, 2.)];
    for bad in [-1., f64::INFINITY, f64::NAN] {
        assert_eq!(prior_targets(0, arms, &[bad], 1.), Err(Error::InvalidRule));
        assert_eq!(prior_targets(0, arms, &[1.], bad), Err(Error::InvalidRule));
    }
    assert_eq!(prior_targets(0, arms, &[], 1.), Err(Error::Dimensions));
    assert_eq!(prior_targets(0, arms, &[0.], 1.), Err(Error::NoDecision));
    assert_eq!(prior_targets(1, arms, &[1.], 1.), Err(Error::NoDecision));
    assert_eq!(
        prior_targets(0, [Branch::new(1, f64::NAN)], &[1.], 1.),
        Err(Error::NonFinite)
    );
}
