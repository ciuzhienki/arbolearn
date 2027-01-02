//! Compensated TD residual in the same order as `Backup::td_error`.

use crate::returns::avx2::finite;
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::returns) fn error(
    x: __m256d,
    base: __m256d,
    child: __m256d,
    factor: __m256d,
    bootstrap: __m256d,
    good: &mut __m256d,
) -> __m256d {
    let live = _mm256_cmp_pd::<_CMP_NEQ_OQ>(factor, _mm256_setzero_pd());
    let child = _mm256_and_pd(live, child);
    let normal = _mm256_cmp_pd::<_CMP_GE_OQ>(factor, _mm256_set1_pd(f64::MIN_POSITIVE));
    *good = _mm256_and_pd(*good, finite(child));
    *good = _mm256_andnot_pd(_mm256_andnot_pd(normal, live), *good);
    // If this difference overflows, the checked scalar replay
    // can still cancel the bootstrap against x first.
    let high = _mm256_sub_pd(x, base);
    let part = _mm256_sub_pd(high, x);
    let low = _mm256_sub_pd(
        _mm256_sub_pd(x, _mm256_sub_pd(high, part)),
        _mm256_add_pd(base, part),
    );
    *good = _mm256_and_pd(*good, finite(high));
    let value = _mm256_fmadd_pd(bootstrap, child, high);
    _mm256_blendv_pd(high, _mm256_add_pd(value, low), live)
}
