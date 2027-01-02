use arbolearn::{
    agreement::{Rule, alternative},
    utility::{GeneralSum, ZeroSum},
};

fn estimate(mode: Rule, values: &[(u64, f64)]) -> Option<f64> {
    let total = values.iter().map(|e| e.0).sum();
    alternative(
        mode,
        ZeroSum(0.),
        0,
        total,
        values.iter().map(|&(n, x)| (n, ZeroSum(x))),
    )
    .map(|u| u.0)
}

#[test]
fn ties_and_singletons_preserve_reference_rounding() {
    for mode in [Rule::Pair, Rule::Middle] {
        assert!(estimate(mode, &[]).is_none());
        assert!(estimate(mode, &[(5, 7.)]).is_none());
        assert!(estimate(mode, &[(4, 1.), (4, -3.)]).is_none());
    }
    assert!(estimate(Rule::Mean, &[(5, 1.), (3, -2.)]).is_none());
}

#[test]
fn conditioning_can_reverse_a_correct_ranking() {
    let a = [(5, 1.), (3, 0.4)];
    let b = [(6, 0.95), (2, 0.)];
    let mean = |row: &[(u64, f64)]| row.iter().map(|&(n, q)| n as f64 * q).sum::<f64>() / 9.;
    assert!(mean(&a) > mean(&b));
    let left = estimate(Rule::Pair, &a).unwrap();
    let right = estimate(Rule::Pair, &b).unwrap();
    assert!((left - 8. * 28.6 / (34. * 9.)).abs() < 2e-15);
    assert!((right - 0.76).abs() < 2e-15);
    assert!(left < right);
    let m = estimate(Rule::Middle, &a).unwrap();
    assert!(mean(&a) < m && m < left);
}

#[test]
fn same_vector_weights_and_one_prediction() {
    let rows = [
        (4, GeneralSum([9., -3.])),
        (1, GeneralSum([0., 1.])),
        (2, GeneralSum([2., 1.])),
    ];
    // Winner utility [1,1] for player one, independent of visit counts.
    let result = alternative(Rule::Mix, GeneralSum([1., -1.]), 1, 7, rows.into_iter()).unwrap();
    let expected = [(1. + (40. + 7.) / 2.) / 8., (-1. + (-9. + 7.) / 2.) / 8.];
    for (x, y) in result.0.into_iter().zip(expected) {
        assert!((x - y).abs() < 2e-15);
    }
}

#[test]
fn counts_are_converted_before_taking_powers() {
    let n = 1_u64 << 45;
    let actual = estimate(Rule::Pair, &[(n, 1.), (2 * n, -1.)]).unwrap();
    let expected = -0.6 * (3 * n) as f64 / (3 * n + 1) as f64;
    assert!((actual - expected).abs() < 2e-15);
    let extreme = estimate(Rule::Pair, &[(2, f64::MAX), (1, -f64::MAX)]).unwrap();
    assert!((extreme / f64::MAX - 0.45).abs() < 2e-15);
}
