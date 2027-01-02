//! Evaluate the same reduced polynomial as the NEON path on four lanes.
//! The caller selects a multiplier only for exact normal reciprocals.

use std::arch::x86_64::*;

#[inline(always)]
pub(super) fn accumulate(
    blocks: &mut [[f64; 8]],
    peak: f64,
    totals: &mut [f64; 8],
    t: f64,
) -> bool {
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        return false;
    }
    // SAFETY: Both features were detected above.
    unsafe {
        match super::exact_inverse(t) {
            Some(inv) => reduce::<true>(blocks, peak, totals, inv),
            None => reduce::<false>(blocks, peak, totals, t),
        }
    }
    true
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn weight(x: __m256d) -> __m256d {
    let v = _mm256_set1_pd;
    let bias = v(6_755_399_441_055_744.);
    let biased = _mm256_fmadd_pd(x, v(std::f64::consts::LOG2_E), bias);
    let k = _mm256_sub_pd(biased, bias);
    let hi = _mm256_fnmadd_pd(k, v(0.693_147_180_369_123_8), x);
    let r = _mm256_fnmadd_pd(k, v(1.908_214_929_270_587_7e-10), hi);
    let shift = _mm256_slli_epi64::<52>(_mm256_castpd_si256(biased));
    let scale = _mm256_castsi256_pd(_mm256_add_epi64(shift, _mm256_castpd_si256(v(1.))));
    let a = _mm256_mul_pd(r, r);
    // Each pair of adjacent Taylor coefficients has the same dependence
    // on r. Start all six before combining them in powers of r².
    let c2 = _mm256_fmadd_pd(r, v(1. / 6.), v(0.5));
    let c4 = _mm256_fmadd_pd(r, v(1. / 120.), v(1. / 24.));
    let c6 = _mm256_fmadd_pd(r, v(1. / 5_040.), v(1. / 720.));
    let c8 = _mm256_fmadd_pd(r, v(1. / 362_880.), v(1. / 40_320.));
    let c10 = _mm256_fmadd_pd(r, v(1. / 39_916_800.), v(1. / 3_628_800.));
    let c12 = _mm256_fmadd_pd(r, v(1. / 6_227_020_800.), v(1. / 479_001_600.));
    // Three independent partial sums shorten the dependency chain.
    let fourth = _mm256_mul_pd(a, a);
    let high = _mm256_fmadd_pd(a, c12, c10);
    let mid = _mm256_fmadd_pd(a, c8, c6);
    let low = _mm256_fmadd_pd(a, c4, c2);
    let p = _mm256_fmadd_pd(fourth, _mm256_fmadd_pd(fourth, high, mid), low);
    let small = _mm256_fmadd_pd(a, p, r);
    _mm256_fmadd_pd(scale, small, scale)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn reduce<const MULTIPLY: bool>(blocks: &mut [[f64; 8]], peak: f64, totals: &mut [f64; 8], t: f64) {
    let top = _mm256_set1_pd(peak);
    let factor = _mm256_set1_pd(t);
    let pad = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut mass = [_mm256_setzero_pd(); 2];
    for row in blocks {
        for (xs, acc) in row.as_chunks_mut::<4>().0.iter_mut().zip(&mut mass) {
            // SAFETY: xs contains four contiguous f64s, with no alignment requirement.
            let x = unsafe { _mm256_loadu_pd(xs.as_ptr()) };
            let mask = _mm256_cmp_pd::<_CMP_EQ_OQ>(x, pad);
            let diff = _mm256_andnot_pd(mask, _mm256_sub_pd(x, top));
            let z = if MULTIPLY {
                _mm256_mul_pd(diff, factor)
            } else {
                _mm256_div_pd(diff, factor)
            };
            let w = _mm256_andnot_pd(mask, weight(z));
            *acc = _mm256_add_pd(*acc, w);
            // SAFETY: xs owns all four output lanes.
            unsafe { _mm256_storeu_pd(xs.as_mut_ptr(), w) };
        }
    }
    for (p, acc) in totals.as_chunks_mut::<4>().0.iter_mut().zip(mass) {
        // SAFETY: p owns four sum slots.
        unsafe { _mm256_storeu_pd(p.as_mut_ptr(), acc) };
    }
}

// One load per table and no horizontal reductions inside the loop.
// Use the portable order for each of the eight independent partial sums.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn normalize(
    scores: &[[f64; 8]],
    weights: &mut [[f64; 8]],
    scale: f64,
    sums: &mut [f64; 8],
    norms: &mut [f64; 8],
) {
    let factor = _mm256_set1_pd(scale);
    let zero = _mm256_setzero_pd();
    let mut dot = [zero; 2];
    let mut norm = [zero; 2];
    for (scores, weights) in scores.iter().zip(weights) {
        let pairs = scores
            .as_chunks::<4>()
            .0
            .iter()
            .zip(weights.as_chunks_mut::<4>().0);
        for ((q, w), (d, n)) in pairs.zip(dot.iter_mut().zip(&mut norm)) {
            // SAFETY: q and w each span four f64s in separate slices.
            let (x, p) = unsafe { (_mm256_loadu_pd(q.as_ptr()), _mm256_loadu_pd(w.as_ptr())) };
            let pad = _mm256_cmp_pd::<_CMP_EQ_OQ>(p, zero);
            let probability = _mm256_mul_pd(p, factor);
            let term = _mm256_mul_pd(probability, _mm256_andnot_pd(pad, x));
            *d = _mm256_add_pd(*d, term);
            *n = _mm256_add_pd(*n, _mm256_andnot_pd(_mm256_set1_pd(-0.), term));
            // SAFETY: w is a mutable four-element array.
            unsafe { _mm256_storeu_pd(w.as_mut_ptr(), probability) };
        }
    }
    for (a, b) in [(&mut *sums, dot), (norms, norm)] {
        for (dst, value) in a.as_chunks_mut::<4>().0.iter_mut().zip(b) {
            // SAFETY: dst owns four complete slots.
            unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), value) };
        }
    }
}

// A disabled lane contributes neutral extrema and receives -infinity
// in the scratch row. Check validity before MAXPD can discard a NaN.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn extrema(
    source: &[[f64; 8]],
    mask: Option<&[[bool; 8]]>,
    blocks: &mut [[f64; 8]],
) -> Option<(f64, f64)> {
    match mask {
        Some(flags) => scan(source, flags.iter().map(Some), blocks),
        None => scan(source, std::iter::repeat(None), blocks),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn scan<'a>(
    source: &[[f64; 8]],
    mask: impl Iterator<Item = Option<&'a [bool; 8]>>,
    blocks: &mut [[f64; 8]],
) -> Option<(f64, f64)> {
    let lo = _mm256_set1_pd(f64::NEG_INFINITY);
    let hi = _mm256_set1_pd(f64::INFINITY);
    let mut low = [hi; 2];
    let mut high = [lo; 2];
    let mut bad = [_mm256_setzero_pd(); 2];
    for ((out, scores), flags) in blocks.iter_mut().zip(source).zip(mask) {
        let mut masks = flags.map(|v| v.as_chunks::<4>().0.iter());
        let entries = scores
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<4>().0);
        let states = low.iter_mut().zip(&mut high).zip(&mut bad);
        for ((xs, dst), ((bottom, peak), invalid)) in entries.zip(states) {
            // SAFETY: xs refers to four input lanes.
            let x = unsafe { _mm256_loadu_pd(xs.as_ptr()) };
            let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.), x);
            let mut error = _mm256_cmp_pd::<_CMP_NLT_UQ>(abs, hi);
            let (a, b) = if let Some(m) = masks.as_mut().and_then(Iterator::next) {
                let bytes = _mm_cvtsi32_si128(i32::from_le_bytes(m.map(u8::from)));
                let off = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
                    _mm256_cvtepu8_epi64(bytes),
                    _mm256_setzero_si256(),
                ));
                error = _mm256_andnot_pd(off, error);
                (_mm256_blendv_pd(x, hi, off), _mm256_blendv_pd(x, lo, off))
            } else {
                (x, x)
            };
            *invalid = _mm256_or_pd(*invalid, error);
            *bottom = _mm256_min_pd(*bottom, a);
            *peak = _mm256_max_pd(*peak, b);
            // SAFETY: dst owns exactly four scores in the output.
            unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), b) };
        }
    }
    let [a, b] = bad;
    if _mm256_movemask_pd(_mm256_or_pd(a, b)) != 0 {
        return None;
    }
    let [a, b] = low;
    let x = _mm256_min_pd(a, b);
    let x = _mm_min_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd::<1>(x));
    let [a, b] = high;
    let y = _mm256_max_pd(a, b);
    let y = _mm_max_pd(_mm256_castpd256_pd128(y), _mm256_extractf128_pd::<1>(y));
    Some((
        _mm_cvtsd_f64(_mm_min_sd(x, _mm_unpackhi_pd(x, x))),
        _mm_cvtsd_f64(_mm_max_sd(y, _mm_unpackhi_pd(y, y))),
    ))
}

#[test]
fn empty_prefix_and_invalid_losers_do_not_depend_on_max_instruction_order() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let check = |scores: &[[f64; 8]; 3], live: &[[bool; 8]; 3]| {
        let mut out = [[0.; 8]; 3];
        // SAFETY: The test only runs on AVX2 hardware.
        let result = unsafe { extrema(scores, Some(live), &mut out) };
        (result, out)
    };
    let mut flags = [[false; 8]; 3];
    let mut q = [[f64::NAN; 8]; 3];
    let (bounds, values) = check(&q, &flags);
    assert_eq!(bounds, Some((f64::INFINITY, f64::NEG_INFINITY)));
    assert_eq!(values, [[f64::NEG_INFINITY; 8]; 3]);
    flags[2].fill(true);
    q[2].fill(-f64::MAX);
    flags[0].fill(true);
    q[0].fill(1.);
    for i in [0, 2] {
        for j in 0..8 {
            let old = q[i][j];
            for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
                q[i][j] = bad;
                assert!(check(&q, &flags).0.is_none());
                flags[i][j] = false;
                let (range, xs) = check(&q, &flags);
                assert_eq!(range, Some((-f64::MAX, 1.)));
                assert_eq!(xs[i][j], f64::NEG_INFINITY);
                flags[i][j] = true;
            }
            q[i][j] = old;
        }
    }
}
