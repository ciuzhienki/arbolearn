//! NEON score validation and mask application. Keep the two mask iterators
//! distinct so an unmasked block needs only the loads, stores and extrema.

use std::arch::aarch64::*;

#[inline]
pub(super) fn extrema(
    source: &[[f64; 8]],
    mask: Option<&[[bool; 8]]>,
    blocks: &mut [[f64; 8]],
) -> Option<(f64, f64)> {
    // SAFETY: This module is compiled only when NEON is enabled.
    unsafe {
        match mask {
            Some(flags) => scan(source, flags.iter().map(Some), blocks),
            None => scan(source, std::iter::repeat(None), blocks),
        }
    }
}

use super::super::neon::lanes;

#[inline]
#[target_feature(enable = "neon")]
fn scan<'a>(
    source: &[[f64; 8]],
    masks: impl Iterator<Item = Option<&'a [bool; 8]>>,
    blocks: &mut [[f64; 8]],
) -> Option<(f64, f64)> {
    let hi = vdupq_n_f64(f64::INFINITY);
    let lo = vdupq_n_f64(f64::NEG_INFINITY);
    let mut largest = [lo; 4];
    let mut smallest = [hi; 4];
    for ((out, q), flags) in blocks.iter_mut().zip(source).zip(masks) {
        let allowed = match flags {
            Some(flags) => lanes(flags.map(u8::from)),
            None => [vdupq_n_u64(u64::MAX); 4],
        };
        let pairs = out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(q.as_chunks::<2>().0);
        for (((o, s), flag), (min, max)) in pairs
            .zip(allowed)
            .zip(smallest.iter_mut().zip(&mut largest))
        {
            // SAFETY: Each pair holds two doubles. Input and output are disjoint.
            let v = unsafe { vld1q_f64(s.as_ptr()) };
            let p = vbslq_f64(flag, v, lo);
            let l = vbslq_f64(flag, v, hi);
            *max = vmaxq_f64(*max, p);
            *min = vminq_f64(*min, l);
            // SAFETY: The pair has room for both masked scores.
            unsafe { vst1q_f64(o.as_mut_ptr(), p) };
        }
    }
    let [a, b, c, d] = smallest;
    let low = vminvq_f64(vminq_f64(vminq_f64(a, b), vminq_f64(c, d)));
    let [a, b, c, d] = largest;
    let peak = vmaxvq_f64(vmaxq_f64(vmaxq_f64(a, b), vmaxq_f64(c, d)));
    // FMIN and FMAX propagate NaNs on live lanes. Padding is neutral for
    // each operation. An entirely masked prefix is legal if the tail is live.
    (!low.is_nan() && low != f64::NEG_INFINITY && peak != f64::INFINITY).then_some((low, peak))
}

// Use the same range reduction and degree as super::exp. Explicit
// vector operations prevent scalar expansion for fixed-width rows.
#[inline]
#[target_feature(enable = "neon")]
fn weight(x: float64x2_t) -> float64x2_t {
    let v = vdupq_n_f64;
    let bias = v(6_755_399_441_055_744.);
    let biased = vfmaq_f64(bias, x, v(std::f64::consts::LOG2_E));
    let bits = vreinterpretq_u64_f64(biased);
    let k = vsubq_f64(biased, bias);
    let hi = vfmaq_f64(x, k, v(-0.693_147_180_369_123_8));
    let r = vfmaq_f64(hi, k, v(-1.908_214_929_270_587_7e-10));
    let scale = {
        let shift = vshlq_n_u64::<52>(bits);
        vreinterpretq_f64_u64(vaddq_u64(shift, vreinterpretq_u64_f64(v(1.))))
    };
    let a = vmulq_f64(r, r);
    // Pair adjacent Taylor coefficients and combine the six independent
    // pairs as a degree-five polynomial in the squared remainder.
    let c2 = vfmaq_f64(v(0.5), r, v(1. / 6.));
    let c4 = vfmaq_f64(v(1. / 24.), r, v(1. / 120.));
    let c6 = vfmaq_f64(v(1. / 720.), r, v(1. / 5_040.));
    let c8 = vfmaq_f64(v(1. / 40_320.), r, v(1. / 362_880.));
    let c10 = vfmaq_f64(v(1. / 3_628_800.), r, v(1. / 39_916_800.));
    let c12 = vfmaq_f64(v(1. / 479_001_600.), r, v(1. / 6_227_020_800.));
    let high = vfmaq_f64(c8, a, vfmaq_f64(c10, a, c12));
    let mid = vfmaq_f64(c4, a, vfmaq_f64(c6, a, high));
    let small = vfmaq_f64(r, a, vfmaq_f64(c2, a, mid));
    vfmaq_f64(scale, scale, small)
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn accumulate<const MULTIPLY: bool>(
    blocks: &mut [[f64; 8]],
    peak: f64,
    totals: &mut [f64; 8],
    t: f64,
) {
    let top = vdupq_n_f64(peak);
    let factor = vdupq_n_f64(t);
    let zero = vdupq_n_f64(0.);
    let mut mass = [zero; 4];
    for row in blocks {
        for (pair, acc) in row.as_chunks_mut::<2>().0.iter_mut().zip(&mut mass) {
            // SAFETY: The pair is an array of two scores.
            let x = unsafe { vld1q_f64(pair.as_ptr()) };
            let mask = vcgtq_f64(x, vdupq_n_f64(f64::NEG_INFINITY));
            let diff = vsubq_f64(vbslq_f64(mask, x, top), top);
            let z = if MULTIPLY {
                vmulq_f64(diff, factor)
            } else {
                vdivq_f64(diff, factor)
            };
            let w = vbslq_f64(mask, weight(z), zero);
            *acc = vaddq_f64(*acc, w);
            // SAFETY: Each pair has space for both weights.
            unsafe { vst1q_f64(pair.as_mut_ptr(), w) };
        }
    }
    for (p, s) in totals.as_chunks_mut::<2>().0.iter_mut().zip(mass) {
        // SAFETY: Each pair has space for both accumulated masses.
        unsafe { vst1q_f64(p.as_mut_ptr(), s) };
    }
}
#[cfg(test)]
pub(super) fn sample(x: f64) -> f64 {
    // SAFETY: The module is compiled only for NEON targets.
    unsafe { vgetq_lane_f64::<0>(weight(vdupq_n_f64(x))) }
}
