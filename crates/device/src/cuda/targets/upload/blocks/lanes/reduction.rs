//! Match CubeCL plane_sum on CUDA. The shuffle mask doubles from
//! 1 through 16, so adjacent lanes must combine first even on a host
//! that reduces a register by adding the upper half to the lower half.

use super::*;

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn sum([a, b, c, d]: [__m512d; 4]) -> f64 {
    // Fold neighbors while interleaving two groups of eight. The low
    // pair of ab is [a0+a1, b0+b1], followed by [a2+a3, b2+b3].
    let ab = _mm512_add_pd(_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b));
    let cd = _mm512_add_pd(_mm512_unpacklo_pd(c, d), _mm512_unpackhi_pd(c, d));
    // Next combine pairs at distance two in the original row. Store
    // the sums of four in bit-reversed order A C B D, low halves first.
    let left = _mm512_setr_epi64(0, 8, 1, 9, 4, 12, 5, 13);
    let right = _mm512_setr_epi64(2, 10, 3, 11, 6, 14, 7, 15);
    let groups = _mm512_add_pd(
        _mm512_permutex2var_pd(ab, left, cd),
        _mm512_permutex2var_pd(ab, right, cd),
    );
    // Explicit halves preserve the last three additions even if the
    // intrinsic reduction order changes in a later compiler.
    let blocks = _mm256_add_pd(
        _mm512_castpd512_pd256(groups),
        _mm512_extractf64x4_pd::<1>(groups),
    );
    let halves = _mm_add_pd(
        _mm256_castpd256_pd128(blocks),
        _mm256_extractf128_pd::<1>(blocks),
    );
    _mm_cvtsd_f64(_mm_add_sd(halves, _mm_unpackhi_pd(halves, halves)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[target_feature(enable = "avx512f")]
    fn packed(row: &[f64; 32]) -> f64 {
        let groups = std::array::from_fn(|block| {
            // SAFETY: Four complete groups of eight in the input array.
            unsafe { _mm512_loadu_pd(row.as_ptr().add(block * 8)) }
        });
        sum(groups)
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn host_and_cuda_use_the_same_order_for_all_five_stages() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        for width in 1..=32 {
            for seed in 0..128 {
                let row = std::array::from_fn(|i| {
                    if i >= width {
                        0.
                    } else {
                        let x = ((i * 41 + seed * 3) % 19) as f64 - 8.;
                        x * 1.1_f64.powi(((i * 13 + seed) % 64) as i32)
                    }
                });
                let mut expected = row;
                for distance in [1, 2, 4, 8, 16] {
                    for i in (0..32).step_by(2 * distance) {
                        expected[i] += expected[i + distance];
                    }
                }
                // SAFETY: The CPU feature was checked on entry.
                let actual = unsafe { packed(&row) };
                assert_eq!(
                    actual.to_bits(),
                    expected[0].to_bits(),
                    "width={width} seed={seed}"
                );
            }
        }
    }
}
