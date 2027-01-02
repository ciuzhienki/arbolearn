use super::*;

#[test]
fn single_child_preserves_the_residual_before_dividing() {
    assert_eq!(single_child(2., -1., 0), 2.);
    // At two visits the exact numerator is one epsilon. Rounding
    // the share 2/3 before applying the correction can change its sign.
    let q = (-one()).next_up();
    assert_eq!(single_child(2., q, 2), Real::EPSILON / 3.);
    assert_eq!(single_child(-6., -q, 6), -3. * Real::EPSILON / 7.);
    // This count exceeds the consecutive integer range of f32.
    assert_eq!(single_child(-16_777_216., 1., 16_777_217), 1. / 16_777_218.);
}

#[test]
fn single_child_handles_finite_extremes_and_subnormal_midpoints() {
    for sign in [one(), -one()] {
        let peak = sign * Real::MAX;
        assert_eq!(single_child(peak, peak, 1), peak);
        assert_eq!(single_child(peak, 0.5 * peak, 1), 0.75 * peak);
        assert_eq!(single_child(peak, -peak, 1), 0.);
        assert_eq!(single_child(peak, -peak, 2), -peak / 3.);
        let tiny = sign * Real::from_bits(1);
        assert_eq!(single_child(tiny, 2. * tiny, 1), 2. * tiny);
        assert_eq!(
            single_child(tiny, -2. * tiny, 1).to_bits(),
            (-sign * zero()).to_bits()
        );
    }
}
