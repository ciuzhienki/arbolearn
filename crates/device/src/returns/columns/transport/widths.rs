//! Cross-check the bit tests with the scalar encoder for every exponent.

use super::*;

fn available() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx2")
}

fn verify<W: Wire + std::fmt::Debug + PartialEq, const UNIT: bool, const POSITIVE: bool>() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut row = [1.; 19];
    let mut expected = [W::encode(0.); 19];
    let mut packed = expected;
    let mut check = |i: usize, x: f64| {
        row.fill(1.);
        if let Some(a) = row.get_mut(i) {
            *a = x;
        }
        let pass = copy::<_, W, UNIT, POSITIVE>(&row, &mut expected, &|&x| x);
        // SAFETY: AVX2 is available and both slices are the same length.
        let four = unsafe { simd::wide::<_, W, UNIT, POSITIVE>(&row, &mut packed, &|&x| x) };
        assert_eq!(pass, four, "AVX2 {x:?} slot {i}");
        if pass {
            assert_eq!(packed, expected);
        }
        if available() {
            // SAFETY: All required features are present, both slices have 19 elements.
            let eight = unsafe { simd::eight::<_, W, UNIT, POSITIVE>(&row, &mut packed, &|&x| x) };
            assert_eq!(pass, eight, "AVX512 {x:?} slot {i}");
            if pass {
                assert_eq!(packed, expected);
                assert!(
                    packed
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.wire_float().to_bits() == b.wire_float().to_bits())
                );
            }
        }
    };
    for exponent in 0..2048 {
        for mantissa in [0, 1, 1 << 28, 1 << 29, 1 << 44, 1 << 45, (1 << 52) - 1] {
            let x = f64::from_bits((exponent << 52) | mantissa);
            let i = (exponent % 16) as usize;
            check(i, x);
            check(i, -x);
        }
    }
    for i in 0..19 {
        for x in [
            0.,
            -0.,
            f64::from(f32::MIN_POSITIVE),
            1.,
            f64::from(f32::MAX),
        ] {
            check(i, x);
            check(i, x.next_up());
            check(i, x.next_down());
        }
    }
}

#[test]
fn range_and_fraction_masks_match_the_exact_scalar_conversion() {
    verify::<f32, false, false>();
    verify::<f32, true, false>();
    verify::<f32, true, true>();
    verify::<u16, false, false>();
    verify::<u16, true, false>();
    verify::<u16, true, true>();
}
