//! Carry the validation, terminal, and cut predicates as lane masks.
//! The interpolation order matches the scalar path, including the
//! separate rounding of the subtraction and multiplication.

use super::VTraceColumns;
use crate::returns::avx512::{Output, clipped, finite, load, uncut, unit};
use std::arch::x86_64::*;

#[inline]
fn hint<T>(xs: &[T], i: usize) {
    if let Some(x) = xs.get(i) {
        // SAFETY: The address is inside the borrowed input. SSE is
        // available on every x86-64 host.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(x).cast()) }
    }
}

impl<N, F> VTraceColumns<'_, N, F> {
    #[target_feature(enable = "avx512f,avx512dq")]
    #[allow(clippy::indexing_slicing)]
    pub(super) fn eight<const OFF: bool, const CUT: bool, const LEAD: usize, const MASKS: bool>(
        &self,
        [r, d, next]: [&mut [f64]; 3],
        same: bool,
        stream: bool,
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        let output = Output(stream);
        let groups = (self.rewards.len() - self.lanes).min(r.len()) / 8;
        let (r, next) = (r.as_chunks_mut::<8>().0, next.as_chunks_mut::<8>().0);
        let rewards = self.rewards.as_chunks::<8>().0;
        let discounts = self.discounts.as_chunks::<8>().0;
        let values = self.values.as_chunks::<8>().0;
        let following = self.next_values.as_chunks::<8>().0;
        let baseline = self.values[self.lanes..].as_chunks::<8>().0;
        let target = self.target.unwrap_or_default().as_chunks::<8>().0;
        let behavior = self.behavior.unwrap_or_default().as_chunks::<8>().0;
        let flags = self.cuts.unwrap_or_default().as_chunks::<8>().0;
        let zero = _mm512_setzero_pd();
        let one = _mm512_set1_pd(1.);
        let mut good = u8::MAX;
        for i in 0..groups {
            if LEAD != 0 {
                let ahead = i + LEAD;
                hint(rewards, ahead);
                hint(discounts, ahead);
                hint(values, ahead);
                if !same {
                    hint(following, ahead);
                }
                if OFF {
                    hint(target, ahead);
                    hint(behavior, ahead);
                }
            }
            let x = load(&rewards[i], number);
            let v = load(&values[i], number);
            let discount = load(&discounts[i], number);
            good &= finite(x) & finite(v) & unit(discount);
            let (reward, effective) = if OFF {
                let p = load(&target[i], number);
                let mu = load(&behavior[i], number);
                let rho = clipped(p, mu, &mut good);
                let near = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(rho, _mm512_set1_pd(0.5));
                let start = _mm512_mask_blend_pd(near, v, x);
                let end = _mm512_mask_blend_pd(near, x, v);
                let w = _mm512_mask_sub_pd(rho, near, one, rho);
                let mixed = _mm512_fmadd_pd(w, _mm512_sub_pd(end, start), start);
                let full = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(rho, one);
                let mixed = _mm512_mask_blend_pd(full, mixed, x);
                good &= finite(mixed);
                (mixed, _mm512_mul_pd(rho, discount))
            } else {
                (x, discount)
            };
            let live = _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(effective, zero);
            let child = _mm512_maskz_mov_pd(live, load(&following[i], number));
            good &= finite(child);
            let open = if CUT {
                uncut(&flags[i], flag) & live
            } else {
                live
            };
            if !same {
                let expected = load(&baseline[i], number);
                let eq = _mm512_cmpeq_epi64_mask(
                    _mm512_castpd_si512(child),
                    _mm512_castpd_si512(expected),
                );
                good &= !open | eq;
            }
            // SAFETY: Each iteration writes distinct entries in three
            // exclusively borrowed planes. No reads of these entries
            // occur until output has dropped, even on early unwind.
            unsafe {
                output.write(&mut r[i], reward);
                if MASKS {
                    let zero_bits = _mm512_cmpeq_epi64_mask(
                        _mm512_castpd_si512(effective),
                        _mm512_setzero_si512(),
                    );
                    good &= zero_bits | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(effective, one);
                    d[i] = f64::from(u16::from_le_bytes([live, open]));
                } else {
                    let signed =
                        _mm512_mask_xor_pd(effective, !open, effective, _mm512_set1_pd(-0.));
                    output.write(&mut d.as_chunks_mut::<8>().0[i], signed);
                }
                output.write(&mut next[i], child);
            }
        }
        good == u8::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::returns::avx512::available;
    use std::time::Instant;

    #[allow(clippy::indexing_slicing)]
    fn compare<const OFF: bool, const CUT: bool, const MASKS: bool>(n: usize, rounds: usize) {
        if !available() {
            return;
        }
        let lanes = 128;
        let values = (0..n + lanes)
            .map(|i| (i % 257) as f64 / 91.)
            .collect::<Vec<_>>();
        let rewards = (0..n + lanes)
            .map(|i| (i % 61) as f64 - 24.)
            .collect::<Vec<_>>();
        let flags = (0..n + lanes).map(|i| i % 39 == 11).collect::<Vec<_>>();
        let discounts = (0..n + lanes)
            .map(|i| f64::from(i % 33 != 12))
            .collect::<Vec<_>>();
        let target = (0..n + lanes)
            .map(|i| (i % 113) as f64 / 112.)
            .collect::<Vec<_>>();
        let behavior = (0..n + lanes)
            .map(|i| (i % 73 + 1) as f64 / 73.)
            .collect::<Vec<_>>();
        let mut next = values[lanes..].to_vec();
        if CUT {
            for i in 0..n {
                if flags[i] {
                    next[i] = 0.125;
                }
            }
        }
        next.extend_from_slice(&values[..lanes]);
        let path = VTraceColumns {
            lanes,
            values: &values,
            rewards: &rewards,
            discounts: &discounts,
            cuts: CUT.then_some(flags.as_slice()),
            next_values: &next,
            target: OFF.then_some(target.as_slice()),
            behavior: OFF.then_some(behavior.as_slice()),
        };
        let mut memory = vec![f64::NAN; 3 * n + 16];
        let shift = memory.as_ptr().align_offset(64);
        let len = (if MASKS { n / 8 } else { n }) + 2 * n;
        let mut plain = vec![f64::NAN; len];
        let write = |slice: &mut [f64], stream| {
            let (r, tail) = slice.split_at_mut(n);
            let (v, d) = tail.split_at_mut(n);
            // SAFETY: Both target features were checked. Each plane
            // contains n entries or one mask per eight positions.
            assert!(unsafe {
                path.eight::<OFF, CUT, 0, MASKS>([r, d, v], false, stream, &|x| *x, &|x| *x)
            });
        };
        write(&mut plain, false);
        for k in [shift, shift + 1] {
            let dst = &mut memory[k..k + len];
            dst.fill(f64::NAN);
            write(dst, true);
            assert!(
                dst.iter()
                    .zip(&plain)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
        if rounds == 0 {
            return;
        }
        let dst = &mut memory[shift..shift + len];
        let mut times: [Vec<f64>; 2] = Default::default();
        for turn in 0..rounds + 4 {
            for k in 0..2 {
                let mode = (turn + k) % 2;
                let t = Instant::now();
                write(std::hint::black_box(dst), mode == 1);
                if turn >= 4 {
                    times[mode].push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        for (mode, mut t) in times.into_iter().enumerate() {
            t.sort_unstable_by(f64::total_cmp);
            eprintln!(
                "state n={n} off={OFF} cut={CUT} masks={MASKS} stream={mode} median_us={:.3} p95_us={:.3}",
                t[rounds / 2].midpoint(t[(rounds - 1) / 2]),
                t[(95 * rounds - 1) / 100]
            );
        }
    }

    #[test]
    fn streamed_lines_and_unaligned_edges_preserve_every_bit() {
        for n in [256, 4096] {
            compare::<false, true, false>(n, 0);
            compare::<true, true, false>(n, 0);
            compare::<false, false, true>(n, 0);
            compare::<false, true, true>(n, 0);
        }
    }

    #[test]
    #[ignore = "compare rotating writes to large state snapshots"]
    fn compare_state_writes() {
        for n in [131072, 262144] {
            compare::<false, false, true>(n, 146);
            compare::<false, true, true>(n, 146);
            compare::<true, false, false>(n, 146);
            compare::<true, true, false>(n, 146);
        }
    }
}
