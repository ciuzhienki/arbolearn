//! NEON reductions shared by masked root rules.

use std::arch::aarch64::*;

// Test two flags together using masks for their byte positions. The
// byte masks accept all nonzero representations on both byte orders.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn lanes(flags: [u8; 8]) -> [uint64x2_t; 4] {
    let word = vdupq_n_u64(u64::from_le_bytes(flags));
    std::array::from_fn(|i| {
        let mask = vcombine_u64(
            vcreate_u64(255 << (16 * i)),
            vcreate_u64(255 << (16 * i + 8)),
        );
        vtstq_u64(word, mask)
    })
}

// Widen before summing. Every lane fits in a u64 since counts::try_row
// processes at most 2^21 slots. Preserve the scalar path's eight independent
// sums and rounding of the product before its addition.
#[inline(always)]
pub(super) fn weighted(
    blocks: impl Iterator<Item = super::counts::Block>,
) -> ([f64; 8], [f64; 8], [f64; 8]) {
    // SAFETY: This module requires NEON. All vector loads and stores below
    // use pairs of their declared element type, with no alignment requirement.
    unsafe {
        let zero = vdupq_n_f64(0.);
        let mut totals = [vdupq_n_u64(0); 4];
        let mut dot = [zero; 4];
        let mut norm = [zero; 4];
        for (xs, ns, flags) in blocks {
            let live = lanes(flags);
            let inputs = xs.as_chunks::<2>().0.iter().zip(ns.as_chunks::<2>().0);
            let sums = totals.iter_mut().zip(dot.iter_mut().zip(&mut norm));
            for (((x, n), on), (mass, (sum, magnitude))) in inputs.zip(live).zip(sums) {
                let weight = vandq_u64(on, vmovl_u32(vld1_u32(n.as_ptr())));
                let y = vld1q_f64(x.as_ptr());
                // Live NaNs must still invalidate a zero-visit term.
                let term = vbslq_f64(on, vmulq_f64(y, vcvtq_f64_u64(weight)), zero);
                *mass = vaddq_u64(*mass, weight);
                *sum = vaddq_f64(*sum, term);
                *magnitude = vaddq_f64(*magnitude, vabsq_f64(term));
            }
        }
        let unpack = |v: [float64x2_t; 4]| {
            let mut out = [0.; 8];
            for (pair, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(v) {
                vst1q_f64(pair.as_mut_ptr(), x);
            }
            out
        };
        (
            unpack(totals.map(|n| vcvtq_f64_u64(n))),
            unpack(dot),
            unpack(norm),
        )
    }
}
