//! AVX2 visit mass, payoff and absolute sum. Accumulate eight lanes in
//! input order as in the portable reduction, including 0 × invalid payoffs.

use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn weighted(
    blocks: impl Iterator<Item = super::Block>,
) -> ([f64; 8], [f64; 8], [f64; 8]) {
    let zero = _mm256_setzero_pd();
    let mut mass = [zero; 2];
    let mut dot = [zero; 2];
    let mut norm = [zero; 2];
    let bias = _mm256_set1_pd(4_503_599_627_370_496.);
    for (xs, ns, flags) in blocks {
        let lanes = xs
            .as_chunks::<4>()
            .0
            .iter()
            .zip(ns.as_chunks::<4>().0)
            .zip(flags.as_chunks::<4>().0);
        let sums = mass.iter_mut().zip(dot.iter_mut().zip(&mut norm));
        for (((x, n), m), (total, (sum, magnitude))) in lanes.zip(sums) {
            let bytes = _mm_cvtsi32_si128(i32::from_le_bytes(*m));
            let off = _mm256_cmpeq_epi64(_mm256_cvtepu8_epi64(bytes), _mm256_setzero_si256());
            // SAFETY: Each x and n owns exactly four elements. The loads allow unaligned data.
            let (value, counts) = unsafe {
                (
                    _mm256_loadu_pd(x.as_ptr()),
                    _mm_loadu_si128(n.as_ptr().cast()),
                )
            };
            let raw = _mm256_andnot_si256(off, _mm256_cvtepu32_epi64(counts));
            // A u32 fits in the low 32 significand bits above 2^52. Subtraction
            // is exact and handles counts above i32::MAX without sign extension.
            let shifted = _mm256_or_pd(bias, _mm256_castsi256_pd(raw));
            let w = _mm256_sub_pd(shifted, bias);
            let y = _mm256_andnot_pd(_mm256_castsi256_pd(off), value);
            let term = _mm256_mul_pd(w, y);
            *total = _mm256_add_pd(*total, w);
            *sum = _mm256_add_pd(*sum, term);
            *magnitude = _mm256_add_pd(*magnitude, _mm256_andnot_pd(_mm256_set1_pd(-0.), term));
        }
    }
    let unpack = |cols: [__m256d; 2]| {
        let mut dst = [0.; 8];
        for (p, x) in dst.as_chunks_mut::<4>().0.iter_mut().zip(cols) {
            // SAFETY: The four slots are disjoint from every other store.
            unsafe { _mm256_storeu_pd(p.as_mut_ptr(), x) };
        }
        dst
    };
    (unpack(mass), unpack(dot), unpack(norm))
}

#[test]
fn unsigned_counts_and_byte_masks_keep_each_product_and_addition() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut blocks = Vec::new();
    let mut expected = ([0.; 8], [0.; 8], [0.; 8]);
    let mut rng = arbolearn::rng::Rng::new(610372);
    for i in 0..47 {
        let mask = std::array::from_fn(|j| [0, 0x80, 0, 0xff, 4, 1, 2, 0][(i + j) % 8]);
        let n = std::array::from_fn(|j| match (i + j * 3) % 5 {
            0 => 0,
            1 => u32::MAX,
            2 => 1 << 31,
            _ => (rng.open01() * f64::from(u32::MAX)) as u32,
        });
        let x = std::array::from_fn(|j| {
            if mask[j] == 0 {
                f64::NAN
            } else {
                rng.open01() - 0.5
            }
        });
        for j in 0..8 {
            if mask[j] != 0 {
                let weight = f64::from(n[j]);
                let term = weight * x[j];
                expected.0[j] += weight;
                expected.1[j] += term;
                expected.2[j] += term.abs();
            }
        }
        blocks.push((x, n, mask));
    }
    // SAFETY: The check at the top selects AVX2 hardware.
    let actual = unsafe { weighted(blocks.into_iter()) };
    assert_eq!(actual, expected);
    // A live zero visit still obliges the caller to check both values.
    // SAFETY: Same feature check. Nonzero bytes are all valid masks.
    let bad = unsafe { weighted(std::iter::once(([f64::NAN; 8], [0; 8], [0x80; 8]))) };
    assert!(bad.1.iter().all(|v| v.is_nan()));
}
