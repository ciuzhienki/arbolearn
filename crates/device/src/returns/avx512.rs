//! Eight independent checked values. Keep the external decoder so native
//! slices and borrowed read-only cells have the same memory contract.

use std::arch::x86_64::*;

#[inline]
pub(super) fn available() -> bool {
    std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512dq")
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn load<N>(row: &[N; 8], get: &impl Fn(&N) -> f64) -> __m512d {
    let [a, b, c, d, e, f, g, h] = row;
    _mm512_setr_pd(
        get(a),
        get(b),
        get(c),
        get(d),
        get(e),
        get(f),
        get(g),
        get(h),
    )
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn store(row: &mut [f64; 8], x: __m512d) {
    // SAFETY: This store writes eight doubles without requiring alignment.
    unsafe { _mm512_storeu_pd(row.as_mut_ptr(), x) };
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
pub(super) fn finite(x: __m512d) -> u8 {
    // Both infinities, quiet NaNs and signaling NaNs.
    !_mm512_fpclass_pd_mask::<0x99>(x)
}

#[target_feature(enable = "avx512f,avx512dq")]
pub(super) fn all_finite(values: &[f64]) -> bool {
    let (groups, rest) = values.as_chunks::<8>();
    let mut good = u8::MAX;
    for row in groups {
        good &= finite(load(row, &|&x| x));
    }
    good == u8::MAX && super::columns::all(rest, f64::is_finite)
}

// A large pinned upload is typically consumed next by DMA. Avoid
// fetching cache lines just to overwrite every byte of them. Each
// aligned line is written once, then fenced before any following
// read, including the ordinary diagnostic path and panic unwinding.
pub(super) struct Output(pub bool);

impl Drop for Output {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: SSE is available on x86-64. No store issued by
            // this guard can outlive the exclusive output borrows.
            unsafe { _mm_sfence() };
        }
    }
}

impl Output {
    /// # Safety
    ///
    /// Keep the guard alive and drop it before any other operation
    /// accesses this slot, even if the calling loop unwinds.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn write(&self, slot: &mut [f64; 8], x: __m512d) {
        if self.0 && slot.as_ptr().cast::<__m512d>().is_aligned() {
            // SAFETY: The slot owns an aligned cache line. The caller
            // writes disjoint slots and keeps this guard until the last
            // write. Drop fences the stores before returning the slices.
            unsafe { _mm512_stream_pd(slot.as_mut_ptr(), x) };
        } else {
            store(slot, x);
        }
    }
}

/// One predicate bit per edge. Decode each flag without assuming its
/// storage layout or treating an arbitrary byte as a bool.
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn uncut<F>(flags: &[F; 8], flag: &impl Fn(&F) -> bool) -> u8 {
    let [a, b, c, d, e, f, g, h] = flags;
    let bits = [
        u8::from(flag(a)),
        u8::from(flag(b)),
        u8::from(flag(c)),
        u8::from(flag(d)),
        u8::from(flag(e)),
        u8::from(flag(f)),
        u8::from(flag(g)),
        u8::from(flag(h)),
    ];
    let packed = _mm_cvtsi64_si128(i64::from_le_bytes(bits));
    let continuous = _mm_cmpeq_epi8(packed, _mm_setzero_si128());
    _mm_movemask_epi8(continuous) as u8
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn unit(x: __m512d) -> u8 {
    _mm512_cmp_pd_mask::<_CMP_GE_OQ>(x, _mm512_setzero_pd())
        & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(x, _mm512_set1_pd(1.))
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn clipped(p: __m512d, mu: __m512d, good: &mut u8) -> __m512d {
    let one = _mm512_set1_pd(1.);
    *good &= unit(p);
    *good &= _mm512_cmp_pd_mask::<_CMP_GT_OQ>(mu, _mm512_setzero_pd());
    *good &= _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mu, one);
    // Never divide by the subnormal denominator of a saturated ratio.
    _mm512_mask_div_pd(one, _mm512_cmp_pd_mask::<_CMP_LT_OQ>(p, mu), p, mu)
}

#[target_feature(enable = "avx512f,avx512dq")]
pub(super) fn copy<N, const UNIT: bool>(
    dst: &mut [f64],
    src: &[N],
    get: &impl Fn(&N) -> f64,
) -> bool {
    let (out, tail) = dst.as_chunks_mut::<8>();
    let (rows, rest) = src.as_chunks::<8>();
    let mut valid = u8::MAX;
    for (dest, row) in out.iter_mut().zip(rows) {
        let v = load(row, get);
        valid &= if UNIT { unit(v) } else { finite(v) };
        store(dest, v);
    }
    valid == u8::MAX
        && super::columns::copy_checked(tail, rest, get, |x| {
            if UNIT {
                super::columns::unit(x)
            } else {
                x.is_finite()
            }
        })
}

#[target_feature(enable = "avx512f,avx512dq")]
pub(super) fn retrace<N>(
    dst: &mut [f64],
    src: &[N],
    behavior: &[N],
    get: &impl Fn(&N) -> f64,
) -> bool {
    let (out, tail) = dst.as_chunks_mut::<8>();
    let (rows, rest) = src.as_chunks::<8>();
    let (mu, left) = behavior.as_chunks::<8>();
    let mut valid = u8::MAX;
    for ((dest, row), q) in out.iter_mut().zip(rows).zip(mu) {
        store(dest, clipped(load(row, get), load(q, get), &mut valid));
    }
    let mut good = valid == u8::MAX;
    for ((dest, row), q) in tail.iter_mut().zip(rest).zip(left) {
        let (p, b) = (get(row), get(q));
        good &= super::columns::unit(p) & super::columns::probability(b);
        *dest = super::columns::clipped(p, b);
    }
    good
}
