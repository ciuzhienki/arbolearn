//! Validate the fast rejection pass against time-ordered errors.
use super::*;

#[test]
fn every_nonfinite_lane_fails_and_the_first_index_wins() {
    for n in [1, 7, 255, 256, 263, 512, 521] {
        let mut values: Vec<_> = [-0., f64::MAX, f64::MIN, f64::from_bits(1)]
            .into_iter()
            .cycle()
            .take(n)
            .collect();
        assert!(all_finite(&values));
        assert_eq!(checked(&values), Ok(()));
        for bad in [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
        ] {
            for i in (0..n).rev() {
                *values.get_mut(i).unwrap() = bad;
                assert!(!all_finite(&values));
                assert_eq!(checked(&values), Err(Error::Numerical { row: i }));
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 is available.
                    assert!(!unsafe { crate::returns::avx2::all_finite(&values) });
                }
                *values.get_mut(i).unwrap() = 0.;
            }
        }
        values.fill(f64::NAN);
        assert_eq!(checked(&values), Err(Error::Numerical { row: 0 }));
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "compare host readback checks on the same buffers"]
#[allow(clippy::indexing_slicing)]
fn compare_readback_checks() {
    use crate::returns::{avx2, avx512};
    use std::{hint::black_box, time::Instant};
    if !std::is_x86_feature_detected!("avx2") || !avx512::available() {
        return;
    }
    for n in [2048, 16384, 65536, 131072, 262144, 1048576] {
        let data: Vec<_> = (0..n).map(|i| f64::from(i % 95) - 41.).collect();
        let mut timing: [Vec<_>; 3] = Default::default();
        for j in 0..123 {
            for k in 0..3 {
                let width = (j + k) % 3;
                let begin = Instant::now();
                let x = black_box(data.as_slice());
                let ok = match width {
                    0 => all(x, f64::is_finite),
                    // SAFETY: Both paths are feature-checked above.
                    1 => unsafe { avx2::all_finite(x) },
                    // SAFETY: AVX-512F and DQ were detected.
                    _ => unsafe { avx512::all_finite(x) },
                };
                assert!(black_box(ok));
                if j >= 3 {
                    timing[width].push(begin.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        for (variant, mut sample) in timing.into_iter().enumerate() {
            sample.sort_by(f64::total_cmp);
            println!(
                "readback n={n} variant={variant} median_us={:.3} p95_us={:.3}",
                sample[59], sample[113]
            );
        }
    }
}
