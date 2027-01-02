//! Decode groups of 32 consecutive slots, even across row boundaries.
//! Inline readers can compile into vector loads. A reader with observable
//! side effects still gets exactly one call for each of its input slots.

use std::arch::x86_64::*;

pub(super) fn enabled(width: usize) -> bool {
    width.is_multiple_of(32) && can_pack()
}

pub(super) fn can_pack() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx2")
        && gradual_underflow()
}

// A foreign runtime can request flushing tiny operands or results to zero.
// Leave arithmetic to the device under nondefault rounding or flush modes.
fn gradual_underflow() -> bool {
    let mut control = 0u32;
    // SAFETY: x86-64 provides SSE. Only a writable u32 is accessed.
    // This reads the calling thread's MXCSR without modifying it.
    unsafe {
        std::arch::asm!("stmxcsr [{p}]", p=in(reg) &mut control,
            options(nostack, preserves_flags));
    }
    control & ((1 << 6) | (3 << 13) | (1 << 15)) == 0
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
pub(super) fn mask<M, const N: usize>(flags: &[M; N], read: impl Fn(&M) -> u8) -> u32 {
    const {
        assert!(N <= 32);
    }
    // A temporary array of references can leave a call per group and
    // a gather of 32 individual bytes in the innermost loop. Iterating
    // the original slots lets contiguous byte readers become one load.
    let mut bytes = [0u8; 32];
    for (dst, src) in bytes.iter_mut().zip(flags) {
        *dst = read(src);
    }
    // SAFETY: The array fills exactly one register.
    let bits = unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
    _mm256_cmpneq_epi8_mask(bits, _mm256_setzero_si256())
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn read<Q>(row: &[Q; 8], decode: impl Fn(&Q) -> f64) -> __m512d {
    let mut values = [0.; 8];
    for (dst, src) in values.iter_mut().zip(row) {
        *dst = decode(src);
    }
    // SAFETY: The array has exactly eight doubles.
    unsafe { _mm512_loadu_pd(values.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn finite(q: __m512d) -> u8 {
    let signless = _mm512_set1_epi64(i64::MAX);
    let infinity = _mm512_set1_epi64(f64::INFINITY.to_bits() as i64);
    _mm512_cmplt_epi64_mask(_mm512_and_si512(signless, _mm512_castpd_si512(q)), infinity)
}

// A single pass validates the public input and writes the representation
// used by resident kernels. Enabled infinities cannot become padding.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
pub(super) fn masked<Q, M>(
    actions: usize,
    scores: &[Q],
    flags: &[M],
    output: &mut [f64],
    score: impl Fn(&Q) -> f64,
    enabled: impl Fn(&M) -> bool,
) -> Result<usize, super::Error> {
    Tables {
        actions,
        values: scores,
        selector: &[],
        flags,
    }
    .pack::<false, false>(output, &mut [], score, enabled)
}

pub(super) struct Tables<'a, Q, M> {
    pub(super) actions: usize,
    pub(super) values: &'a [Q],
    pub(super) selector: &'a [Q],
    pub(super) flags: &'a [M],
}

impl<Q, M> Tables<'_, Q, M> {
    // PAIR validates both tables. KEEP also saves the selector when it is
    // needed later. The caller has checked that all columns are rectangular.
    #[allow(clippy::indexing_slicing)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    pub(super) fn pack<const PAIR: bool, const KEEP: bool>(
        &self,
        output: &mut [f64],
        selected: &mut [f64],
        score: impl Fn(&Q) -> f64,
        enabled: impl Fn(&M) -> bool,
    ) -> Result<usize, super::Error> {
        let mut rows = Rows::new(self.actions);
        let missing = _mm512_set1_pd(f64::NEG_INFINITY);
        let source = self.selector.as_chunks::<8>().0;
        let critic = self.values.as_chunks::<8>().0;
        let dest = output.as_chunks_mut::<8>().0;
        let saved = selected.as_chunks_mut::<8>().0;
        let (chunks, tail) = self.flags.as_chunks::<32>();
        for (group, flags) in chunks.iter().enumerate() {
            let live = mask(flags, |v| u8::from(enabled(v)));
            let mut bad = 0u32;
            for j in 0..4 {
                let k = group * 4 + j;
                let slots = (live >> (8 * j)) as u8;
                let v = read(&critic[k], &score);
                let mut valid = finite(v);
                if PAIR {
                    let q = read(&source[k], &score);
                    valid &= finite(q);
                    if KEEP {
                        // SAFETY: The array holds eight doubles, unaligned stores are supported.
                        unsafe {
                            _mm512_storeu_pd(
                                saved[k].as_mut_ptr(),
                                _mm512_mask_mov_pd(missing, slots, q),
                            )
                        };
                    }
                }
                bad |= u32::from(slots & !valid) << (8 * j);
                // SAFETY: The array holds eight doubles, unaligned stores are supported.
                unsafe {
                    _mm512_storeu_pd(dest[k].as_mut_ptr(), _mm512_mask_mov_pd(missing, slots, v))
                };
            }
            rows.accept(32, live, bad)?;
        }
        // At most one short vector per matrix, regardless of the row width.
        let mut live = 0;
        let mut bad = 0;
        for (j, m) in tail.iter().enumerate() {
            let k = 32 * chunks.len() + j;
            let active = enabled(m);
            let v = score(&self.values[k]);
            let mut valid = v.is_finite();
            if PAIR {
                let q = score(&self.selector[k]);
                valid &= q.is_finite();
                if KEEP {
                    selected[k] = if active { q } else { f64::NEG_INFINITY };
                }
            }
            output[k] = if active { v } else { f64::NEG_INFINITY };
            live |= u32::from(active) << j;
            bad |= u32::from(active && !valid) << j;
        }
        rows.accept(tail.len(), live, bad)?;
        debug_assert_eq!(rows.left, self.actions);
        Ok(rows.min)
    }
}

// Validation proceeds in row order even when the first empty row and
// the first non-finite value share a single group of 32 slots.
struct Rows {
    row: usize,
    width: usize,
    left: usize,
    active: usize,
    min: usize,
}

impl Rows {
    fn new(width: usize) -> Self {
        Self {
            row: 0,
            width,
            left: width,
            active: 0,
            min: width,
        }
    }

    #[inline]
    fn accept(&mut self, mut len: usize, live: u32, bad: u32) -> Result<(), super::Error> {
        let mut mask = u64::from(live);
        let mut invalid = u64::from(bad);
        while len != 0 {
            let count = len.min(self.left);
            let bits = (1_u64 << count) - 1;
            if invalid & bits != 0 {
                return Err(super::Error::Numerical { row: self.row });
            }
            self.active += (mask & bits).count_ones() as usize;
            self.left -= count;
            if self.left == 0 {
                if self.active == 0 {
                    return Err(super::Error::Root { row: self.row });
                }
                self.min = self.min.min(self.active);
                self.row += 1;
                self.active = 0;
                self.left = self.width;
            }
            mask >>= count;
            invalid >>= count;
            len -= count;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use std::cell::Cell;

    #[test]
    fn support_checks_stay_in_row_order_across_vector_boundaries() {
        for width in 1..=97 {
            for rows in [1, 3, 17] {
                let n = width * rows;
                for gap in [None, Some(0), Some(rows - 1)] {
                    let mut state = Rows::new(width);
                    let mut expected = width;
                    for r in 0..rows {
                        expected = expected.min(
                            (0..width)
                                .filter(|&i| i == 0 || (r * width + i) % 3 != 1)
                                .count(),
                        );
                    }
                    let mut error = None;
                    for start in (0..n).step_by(32) {
                        let count = 32.min(n - start);
                        let mut live = 0;
                        for j in 0..count {
                            let i = start + j;
                            let active = Some(i / width) != gap && (i % width == 0 || i % 3 != 1);
                            live |= u32::from(active) << j;
                        }
                        if let Err(e) = state.accept(count, live, 0) {
                            error = Some(e);
                            break;
                        }
                    }
                    assert_eq!(error, gap.map(|row| Error::Root { row }));
                    if error.is_none() {
                        assert_eq!((state.row, state.min), (rows, expected));
                    }
                }
            }
        }
        let mut rows = Rows::new(31);
        rows.accept(32, 1, 0).unwrap();
        assert_eq!(
            rows.accept(32, 1 << 30, 1 << 30),
            Err(Error::Root { row: 1 })
        );
    }

    #[test]
    fn packed_tables_preserve_ragged_tails_and_inactive_nonfinite_values() {
        if !can_pack() {
            return;
        }
        for width in 1..=97 {
            let n = width * 17;
            let mut x = vec![1.; n];
            let mut q = vec![-0.; n];
            let mut flags = vec![true; n];
            for k in 0..n {
                if k % width != 0 && k % 3 == 1 {
                    flags[k] = false;
                    x[k] = f64::NAN;
                    q[k] = f64::INFINITY;
                }
            }
            let calls = Cell::new(0usize);
            let read = |&v: &f64| {
                calls.set(calls.get() + 1);
                v
            };
            let mut v = vec![0.; n];
            let mut s = vec![0.; n];
            let inputs = Tables {
                actions: width,
                values: &x,
                selector: &q,
                flags: &flags,
            };
            // SAFETY: can_pack checked all required CPU extensions.
            let min = unsafe { inputs.pack::<true, true>(&mut v, &mut s, read, |&m| m) }.unwrap();
            assert_eq!(
                min,
                flags
                    .chunks(width)
                    .map(|row| row.iter().filter(|&&m| m).count())
                    .min()
                    .unwrap()
            );
            assert_eq!(calls.get(), 2 * n);
            for k in 0..n {
                let want = if flags[k] {
                    (1_f64, -0_f64)
                } else {
                    (f64::NEG_INFINITY, f64::NEG_INFINITY)
                };
                assert_eq!(
                    (v[k].to_bits(), s[k].to_bits()),
                    (want.0.to_bits(), want.1.to_bits())
                );
            }
            flags[n - 1] = true;
            q[n - 1] = f64::NAN;
            let inputs = Tables {
                actions: width,
                values: &x,
                selector: &q,
                flags: &flags,
            };
            // SAFETY: Same check as above. A discarded selector is still validated.
            assert_eq!(
                unsafe { inputs.pack::<true, false>(&mut v, &mut [], read, |&m| m) },
                Err(Error::Numerical { row: 16 })
            );
        }
    }

    #[test]
    fn masked_warps_preserve_signed_zeros_subnormals_and_read_once() {
        if !enabled(96) {
            return;
        }
        let mut xs = [1.; 96 * 3];
        xs[4] = -0.;
        xs[95] = f64::from_bits(1);
        xs[142] = f64::NAN;
        xs[188] = f64::NEG_INFINITY;
        let mut ms = [128u8; 96 * 3];
        ms[142] = 0;
        ms[188] = 0;
        let pack = |flags: &[u8], out: &mut [f64]| {
            let calls = Cell::new(0);
            // SAFETY: enabled() checked the CPU and the width above.
            let result = unsafe {
                masked(
                    96,
                    &xs,
                    flags,
                    out,
                    |&x| {
                        calls.set(calls.get() + 1);
                        x
                    },
                    |&m| {
                        calls.set(calls.get() + 1);
                        m != 0
                    },
                )
            };
            if result.is_ok() {
                assert_eq!(calls.get(), xs.len() * 2);
            }
            result
        };
        let mut out = [0.; 96 * 3];
        assert_eq!(pack(&ms, &mut out).unwrap(), 94);
        for (y, (&x, m)) in out.iter().zip(xs.iter().zip(ms)) {
            let expected = if m == 0 { f64::NEG_INFINITY } else { x };
            assert_eq!(y.to_bits(), expected.to_bits());
        }
        ms[188] = 255;
        assert_eq!(pack(&ms, &mut out), Err(Error::Numerical { row: 1 }));
        ms[188] = 0;
        ms[192..].fill(0);
        assert_eq!(pack(&ms, &mut out), Err(Error::Root { row: 2 }));
    }
}
