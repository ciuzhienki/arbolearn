//! Keep validation and rounding in the same vector pass as the copy.

use super::{Wire, copy};
use std::arch::x86_64::*;

// Normal f32 and bfloat16 have the same exponent range. The remaining
// requirement for an exact conversion from a double is that all fraction
// bits below the destination precision are zero. Handle signed zeros
// separately. For probabilities the sign bit is part of the range check.
fn range<const UNIT: bool>() -> (i64, i64) {
    let low = f64::from(f32::MIN_POSITIVE);
    let high = if UNIT { 1. } else { f64::from(f32::MAX) };
    (low.to_bits() as i64, high.to_bits() as i64)
}

#[target_feature(enable = "avx2")]
pub(super) fn wide<N, W: Wire, const UNIT: bool, const POSITIVE: bool>(
    source: &[N],
    dest: &mut [W],
    number: &impl Fn(&N) -> f64,
) -> bool {
    let (out, tail) = dest.as_chunks_mut::<4>();
    let (blocks, rest) = source.as_chunks::<4>();
    let mut valid = _mm256_set1_epi64x(-1);
    let zero = _mm256_setzero_si256();
    let (low, high) = range::<UNIT>();
    let mask = _mm256_set1_epi64x((1 << W::DISCARD) - 1);
    for (dst, src) in out.iter_mut().zip(blocks) {
        let v = crate::returns::avx2::load(src, number);
        // SAFETY: The enclosing function enables every feature of this store.
        unsafe { W::put4(dst, _mm256_cvtpd_ps(v)) };
        let raw = _mm256_castpd_si256(v);
        let abs = _mm256_and_si256(raw, _mm256_set1_epi64x(i64::MAX));
        let x = if UNIT { raw } else { abs };
        let normal = _mm256_and_si256(
            _mm256_cmpgt_epi64(x, _mm256_set1_epi64x(low - 1)),
            _mm256_cmpgt_epi64(_mm256_set1_epi64x(high + 1), x),
        );
        let range = if POSITIVE {
            normal
        } else {
            _mm256_or_si256(normal, _mm256_cmpeq_epi64(abs, zero))
        };
        let exact = _mm256_cmpeq_epi64(_mm256_and_si256(raw, mask), zero);
        valid = _mm256_and_si256(valid, _mm256_and_si256(range, exact));
    }
    _mm256_movemask_pd(_mm256_castsi256_pd(valid)) == 15
        && copy::<_, W, UNIT, POSITIVE>(rest, tail, number)
}

#[target_feature(enable = "avx512f,avx512vl,avx2")]
pub(super) fn eight<N, W: Wire, const UNIT: bool, const POSITIVE: bool>(
    source: &[N],
    dest: &mut [W],
    number: &impl Fn(&N) -> f64,
) -> bool {
    let (out, tail) = dest.as_chunks_mut::<8>();
    let (chunks, rest) = source.as_chunks::<8>();
    let mut valid = u8::MAX;
    let zero = _mm512_setzero_si512();
    let signless = _mm512_set1_epi64(i64::MAX);
    let (low, high) = range::<UNIT>();
    let mask = _mm512_set1_epi64((1 << W::DISCARD) - 1);
    for (dst, src) in out.iter_mut().zip(chunks) {
        let v = crate::returns::avx512::load(src, number);
        // SAFETY: The enclosing function enables every feature of this store.
        unsafe { W::put8(dst, _mm512_cvtpd_ps(v)) };
        let raw = _mm512_castpd_si512(v);
        let abs = _mm512_and_si512(raw, signless);
        let x = if UNIT { raw } else { abs };
        // Unsigned subtraction wraps below the lower bound.
        let delta = _mm512_sub_epi64(x, _mm512_set1_epi64(low));
        let normal = _mm512_cmple_epu64_mask(delta, _mm512_set1_epi64(high - low));
        let range = if POSITIVE {
            normal
        } else {
            normal | _mm512_cmpeq_epi64_mask(abs, zero)
        };
        valid &= range & _mm512_testn_epi64_mask(raw, mask);
    }
    valid == u8::MAX && copy::<_, W, UNIT, POSITIVE>(rest, tail, number)
}
