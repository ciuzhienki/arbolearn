//! Four independent checked scalar values per iteration. Loading
//! through a decoder keeps the same ownership rules for native slices
//! and read-only cells borrowed from Python.
//!
//! The loops are instantiated in downstream crates. Inline the small
//! operations there so each vector stays in registers across the checks.

use std::arch::x86_64::*;

#[inline]
pub(super) fn has_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load<N>([a, b, c, d]: &[N; 4], number: &impl Fn(&N) -> f64) -> __m256d {
    _mm256_setr_pd(number(a), number(b), number(c), number(d))
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store(out: &mut [f64; 4], x: __m256d) {
    // SAFETY: The unaligned store writes exactly four f64 values to
    // an exclusive four-element array.
    unsafe { _mm256_storeu_pd(out.as_mut_ptr(), x) }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn finite(x: __m256d) -> __m256d {
    let magnitude = _mm256_andnot_pd(_mm256_set1_pd(-0.), x);
    _mm256_cmp_pd::<_CMP_LE_OQ>(magnitude, _mm256_set1_pd(f64::MAX))
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn unit(v: __m256d) -> __m256d {
    _mm256_and_pd(
        _mm256_cmp_pd::<_CMP_GE_OQ>(v, _mm256_setzero_pd()),
        _mm256_cmp_pd::<_CMP_LE_OQ>(v, _mm256_set1_pd(1.)),
    )
}

// Dispatch before entering the loop. A subnormal denominator is legal,
// and clipping before the division avoids overflow at large ratios.
#[target_feature(enable = "avx2")]
pub(super) fn copy<N, const UNIT: bool>(
    dest: &mut [f64],
    source: &[N],
    number: &impl Fn(&N) -> f64,
) -> bool {
    let (out, tail) = dest.as_chunks_mut::<4>();
    let (blocks, rest) = source.as_chunks::<4>();
    let mut valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    for (dst, src) in out.iter_mut().zip(blocks) {
        let v = load(src, number);
        valid = _mm256_and_pd(valid, if UNIT { unit(v) } else { finite(v) });
        store(dst, v);
    }
    let good = super::columns::copy_checked(tail, rest, number, |x| {
        if UNIT {
            super::columns::unit(x)
        } else {
            x.is_finite()
        }
    });
    good && _mm256_movemask_pd(valid) == 15
}

#[target_feature(enable = "avx2")]
pub(super) fn retrace<N>(
    dest: &mut [f64],
    source: &[N],
    behavior: &[N],
    number: &impl Fn(&N) -> f64,
) -> bool {
    let (out, tail) = dest.as_chunks_mut::<4>();
    let (blocks, rest) = source.as_chunks::<4>();
    let (mu, left) = behavior.as_chunks::<4>();
    let mut valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    for ((dst, src), b) in out.iter_mut().zip(blocks).zip(mu) {
        let p = load(src, number);
        let b = load(b, number);
        store(dst, clipped(p, b, &mut valid));
    }
    let mut good = _mm256_movemask_pd(valid) == 15;
    for ((dst, p), b) in tail.iter_mut().zip(rest).zip(left) {
        let (p, b) = (number(p), number(b));
        good &= super::columns::unit(p) & super::columns::probability(b);
        *dst = super::columns::clipped(p, b);
    }
    good
}

#[target_feature(enable = "avx2")]
pub(super) fn all_finite(values: &[f64]) -> bool {
    let (groups, rest) = values.as_chunks::<4>();
    let mut good = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    for row in groups {
        good = _mm256_and_pd(good, finite(load(row, &|&x| x)));
    }
    _mm256_movemask_pd(good) == 15 && super::columns::all(rest, f64::is_finite)
}

// Share the validity mask and order of operations with the state
// corrections. Divide only after clipping to avoid ratio overflow.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn clipped(p: __m256d, b: __m256d, valid: &mut __m256d) -> __m256d {
    *valid = _mm256_and_pd(*valid, unit(p));
    *valid = _mm256_and_pd(*valid, _mm256_cmp_pd::<_CMP_GT_OQ>(b, _mm256_setzero_pd()));
    *valid = _mm256_and_pd(*valid, _mm256_cmp_pd::<_CMP_LE_OQ>(b, _mm256_set1_pd(1.)));
    _mm256_div_pd(_mm256_min_pd(p, b), b)
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn reset<F>(flags: &[F; 4], flag: &impl Fn(&F) -> bool) -> __m256d {
    let bytes = i32::from_le_bytes(flags.each_ref().map(|x| u8::from(flag(x))));
    let flags = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(bytes));
    _mm256_castsi256_pd(_mm256_sub_epi64(_mm256_setzero_si256(), flags))
}

// Preserve the interpolation order of VTrace::edge. A clipped ratio of
// one takes the reward even if the unused difference has overflowed.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn mixture(x: __m256d, v: __m256d, rho: __m256d) -> __m256d {
    let one = _mm256_set1_pd(1.);
    let near = _mm256_cmp_pd::<_CMP_GT_OQ>(rho, _mm256_set1_pd(0.5));
    let start = _mm256_blendv_pd(v, x, near);
    let end = _mm256_blendv_pd(x, v, near);
    let w = _mm256_blendv_pd(rho, _mm256_sub_pd(one, rho), near);
    let mixed = _mm256_fmadd_pd(w, _mm256_sub_pd(end, start), start);
    let full = _mm256_cmp_pd::<_CMP_EQ_OQ>(rho, one);
    _mm256_blendv_pd(mixed, x, full)
}

// State predictions and recorded actions have the same live branch
// backup. Keep the correction in the coordinate system of the smaller
// residual, exactly as in columns::advance and the NEON row reader.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn advance(
    r: __m256d,
    d: __m256d,
    v: __m256d,
    q: __m256d,
    w: __m256d,
    later: __m256d,
) -> __m256d {
    let same = _mm256_cmp_pd::<_CMP_EQ_OQ>(v, q);
    let stop = _mm256_cmp_pd::<_CMP_EQ_OQ>(w, _mm256_setzero_pd());
    let shared = _mm256_mul_pd(_mm256_sub_pd(_mm256_set1_pd(1.), w), v);
    let other = _mm256_fnmadd_pd(w, q, v);
    let correction = _mm256_blendv_pd(other, shared, _mm256_or_pd(same, stop));
    let delta = _mm256_sub_pd(later, q);
    let abs = |x| _mm256_andnot_pd(_mm256_set1_pd(-0.), x);
    let eps = _mm256_set1_pd(super::columns::NEAR_PREDICTION);
    let near = _mm256_cmp_pd::<_CMP_LE_OQ>(abs(delta), _mm256_mul_pd(eps, abs(q)));
    let start = _mm256_fmadd_pd(d, _mm256_blendv_pd(correction, v, near), r);
    let cancelled = _mm256_cmp_pd::<_CMP_LT_OQ>(abs(start), abs(r));
    let mask = _mm256_movemask_pd(_mm256_andnot_pd(_mm256_or_pd(near, stop), cancelled));
    let start = if mask != 0 {
        let lanes = |x| {
            let mut row = [0.; 4];
            store(&mut row, x);
            row
        };
        let fixed =
            super::pair::refine_lanes(mask as u32, lanes(start), [r, d, v, q, w].map(lanes));
        load(&fixed, &|x| *x)
    } else {
        start
    };
    let tail = _mm256_blendv_pd(later, delta, near);
    _mm256_fmadd_pd(_mm256_mul_pd(d, w), tail, start)
}
