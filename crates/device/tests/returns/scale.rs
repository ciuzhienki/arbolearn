//! The correction and the intercept can overflow at different times.

use super::TraceBatch;

#[test]
fn a_wide_correction_keeps_its_residual_on_both_sides_of_half_discount() {
    let m = f64::MAX;
    let ulp = 2f64.powi(971);
    let discounts = [0.125, 0.5, 0.75, 1., f64::from_bits(1)];
    let d = discounts.repeat(2);
    let n = d.len();
    let mut rewards = vec![0.; 2 * n];
    let mut values = vec![0.; 2 * n];
    let mut q = vec![0.; n];
    let mut expected = vec![0.; 2 * n];
    for i in 0..n {
        let sign = if i < discounts.len() { 1. } else { -1. };
        let v = sign * m;
        let reward = -(d[i] * v);
        values[i] = v;
        if d[i].is_subnormal() {
            q[i] = -v;
            expected[i] = (2. * d[i]) * v;
        } else {
            rewards[i] = reward;
            q[i] = -sign * 0.5 * ulp;
            expected[i] = d[i].mul_add(v, reward) - d[i] * q[i];
        }
    }
    let batch = TraceBatch::from_columns(
        n,
        &rewards,
        &[d, vec![0.; n]].concat(),
        &values,
        &q,
        &vec![1.; n],
        None,
    )
    .unwrap();
    assert_eq!(batch.run(1., 1.).unwrap(), expected);
    assert_eq!(batch.run_compensated(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    {
        let mut gpu = batch.cuda(0);
        assert_eq!(gpu.run(1., 1.).unwrap(), expected);
        assert_eq!(gpu.run_compensated(1., 1.).unwrap(), expected);
    }
}

#[test]
fn an_oversized_intercept_is_still_allowed_to_cancel_with_the_tail() {
    let m = f64::MAX;
    let k = 2f64.powi(1023);
    let ulp = 2f64.powi(971);
    let batch = TraceBatch::from_columns(
        2,
        &[k - ulp, ulp - k, -m, m],
        &[1., 1., 0., 0.],
        &[k, -k, 0., 0.],
        &[-0.5 * ulp, 0.5 * ulp],
        &[1., 1.],
        None,
    )
    .unwrap();
    let expected = [0.5 * ulp, -0.5 * ulp, -m, m];
    assert_eq!(batch.run_compensated(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    assert_eq!(batch.cuda(0).run_compensated(1., 1.).unwrap(), expected);
}

#[test]
fn opposite_predictions_keep_the_low_word_of_the_complementary_weight() {
    let unit = 2f64.powi(971);
    let v = 3. * 2f64.powi(1022) - unit;
    let w = 11. * 2f64.powi(-56);
    let r = 2. * unit - v;
    // The successor is -v, so subtracting v directly would overflow.
    // Expanding r + (1 - w)v - wv gives -2^967 + 22 * 2^915 exactly.
    // The preceding reward exposes the smaller term in both signs.
    let offset = 2f64.powi(967);
    let residual = 22. * 2f64.powi(915);
    let batch = TraceBatch::from_columns(
        2,
        &[offset, -offset, r, -r, -v, v],
        &[1., 1., 1., 1., 0., 0.],
        &[0., 0., v, -v, 0., 0.],
        &[0., 0., v, -v],
        &[1., 1., w, w],
        None,
    )
    .unwrap();
    let next = residual - offset;
    let expected = [residual, -residual, next, -next, -v, v];
    assert_eq!(batch.run_compensated(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    assert_eq!(batch.cuda(0).run_compensated(1., 1.).unwrap(), expected);
}

#[test]
fn the_rounded_product_is_used_once_when_interpolation_cancels() {
    // The correction is (2 + 2e) (1 - e) / 2. Its high word equals
    // one. Adding the residual twice would give -2e² instead of -e².
    let e = f64::EPSILON;
    let tail = 1. + 2. * e;
    let w = 0.5 * (1. - e);
    let batch = TraceBatch::from_columns(
        2,
        &[0., 0., tail, -tail],
        &[1., 1., 0., 0.],
        &[-1., 1., 0., 0.],
        &[-1., 1.],
        &[w, w],
        None,
    )
    .unwrap();
    let expected = [-e * e, e * e, tail, -tail];
    assert_eq!(batch.run(1., 1.).unwrap(), expected);
    assert_eq!(batch.run_compensated(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    {
        let mut gpu = batch.cuda(0);
        assert_eq!(gpu.run(1., 1.).unwrap(), expected);
        assert_eq!(gpu.run_compensated(1., 1.).unwrap(), expected);
    }
}

#[test]
fn the_low_product_keeps_the_bit_that_survives_cancellation() {
    // For the binary64 value of e/3, 3*(e/3) is just below e.
    // Rounding (e/3)*0.75 by itself would erase the last bit.
    let e = f64::EPSILON;
    let credit = e / 3.;
    let offset = 0.75 + e;
    let tail = 1. + e;
    let batch = TraceBatch::from_columns(
        2,
        &[-offset, offset, tail, -tail],
        &[0.75, 0.75, 1., 1.],
        &[0., 0., credit, -credit],
        &[0., 0.],
        &[1., 1.],
        None,
    )
    .unwrap();
    let residual = -2f64.powi(-108);
    let expected = [residual, -residual, tail, -tail];
    assert_eq!(batch.run_compensated(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    assert_eq!(batch.cuda(0).run_compensated(1., 1.).unwrap(), expected);
}

#[test]
fn the_ordinary_scan_uses_the_rounded_product_in_the_residual() {
    // r + (1 - c) v = -e + e(1 + e) = e². Contracting either
    // subtraction inside the compensated intercept changes that answer.
    let e = f64::EPSILON;
    let v = 1. + e;
    let batch = TraceBatch::from_columns(
        2,
        &[-e, e, 0., 0.],
        &[1., 1., 0., 0.],
        &[v, -v, 0., 0.],
        &[v, -v],
        &[1. - e; 2],
        None,
    )
    .unwrap();
    let expected = [e * e, -e * e, 0., 0.];
    assert_eq!(batch.run(1., 1.).unwrap(), expected);
    assert_eq!(batch.run_compensated(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    {
        let mut gpu = batch.cuda(0);
        assert_eq!(gpu.run(1., 1.).unwrap(), expected);
        assert_eq!(gpu.run_compensated(1., 1.).unwrap(), expected);
    }
}
