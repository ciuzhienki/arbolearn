//! Fuse validation with the two-plane advantage snapshot. Use the
//! compensated subtraction and single rounding of `Backup::td_error`.
//! Every edge is independent until the later trace scan.
mod avx2;
pub(in crate::returns) use avx2::error;

use super::{Strip, VTraceColumns};
use crate::returns::avx512::{Output, clipped, finite, load, uncut, unit};
use std::arch::x86_64::*;

impl<N, F> VTraceColumns<'_, N, F> {
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) fn freeze_eight(
        &self,
        gamma: f64,
        data: &mut [f64],
        stream: bool,
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        let n = self.rewards.len();
        let (r, d) = data.split_at_mut(data.len() / 2);
        let (r, tail_r) = r.split_at_mut(n).0.as_chunks_mut::<8>();
        let (d, tail_d) = d.split_at_mut(n).0.as_chunks_mut::<8>();
        let output = Output(stream);
        // Specialize the flag stream as well as the policy. With a
        // dynamic Option in the vector loop an unneeded predicate
        // materialization can spill all live residuals at each cut.
        let rows = [r, d];
        let valid = match (self.target.is_some(), self.cuts.is_some()) {
            (false, false) => self.groups::<false, false>(gamma, rows, output, number, flag),
            (false, true) => self.groups::<false, true>(gamma, rows, output, number, flag),
            (true, false) => self.groups::<true, false>(gamma, rows, output, number, flag),
            (true, true) => self.groups::<true, true>(gamma, rows, output, number, flag),
        };
        if !valid || tail_r.is_empty() {
            return valid;
        }
        let start = n - tail_r.len();
        let strip = Strip {
            later: tail_d,
            rows: std::iter::once((start, &mut *tail_r)),
        };
        self.sweep::<true, true>(gamma, 1., strip, number, flag)
            && tail_r.iter().all(|x| x.is_finite())
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[allow(clippy::indexing_slicing)]
    fn groups<const OFF: bool, const CUT: bool>(
        &self,
        gamma: f64,
        [rewards, factors]: [&mut [[f64; 8]]; 2],
        output: Output,
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        let r = self.rewards.as_chunks::<8>().0;
        let d = self.discounts.as_chunks::<8>().0;
        let v = self.values.as_chunks::<8>().0;
        let next = self.next_values.as_chunks::<8>().0;
        let target = self.target.unwrap_or_default().as_chunks::<8>().0;
        let behavior = self.behavior.unwrap_or_default().as_chunks::<8>().0;
        let cuts = self.cuts.unwrap_or_default().as_chunks::<8>().0;
        let one = _mm512_set1_pd(1.);
        let zero = _mm512_setzero_pd();
        let min = _mm512_set1_pd(f64::MIN_POSITIVE);
        let gamma = _mm512_set1_pd(gamma);
        let mut good = u8::MAX;
        for i in 0..rewards.len() {
            let x = load(&r[i], number);
            let discount = load(&d[i], number);
            let base = load(&v[i], number);
            good &= finite(x) & finite(base) & unit(discount);
            let rho = if OFF {
                clipped(
                    load(&target[i], number),
                    load(&behavior[i], number),
                    &mut good,
                )
            } else {
                one
            };
            let factor = _mm512_mul_pd(gamma, _mm512_mul_pd(rho, discount));
            let live = _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(factor, zero);
            let child = _mm512_maskz_mov_pd(live, load(&next[i], number));
            // Match the checked fallback for tiny nonzero weights. A
            // zero weight ignores the child even if the child is NaN.
            good &= finite(child) & (!live | _mm512_cmp_pd_mask::<_CMP_GE_OQ>(factor, min));
            let high = _mm512_sub_pd(x, base);
            let part = _mm512_sub_pd(high, x);
            let low = _mm512_sub_pd(
                _mm512_sub_pd(x, _mm512_sub_pd(high, part)),
                _mm512_add_pd(base, part),
            );
            // Overflow in r-v needs the alternative scalar ordering.
            // The uncentered discount has no factor of rho here.
            let value = _mm512_fmadd_pd(_mm512_mul_pd(gamma, discount), child, high);
            let delta = _mm512_mask_blend_pd(live, high, _mm512_add_pd(value, low));
            let residual = _mm512_mul_pd(rho, delta);
            good &= finite(high) & finite(residual);
            // A cut still bootstraps this edge but ends the trace.
            // Multiplying by zero preserves the sign of a zero factor.
            let keep = if CUT {
                _mm512_mul_pd(factor, _mm512_maskz_mov_pd(uncut(&cuts[i], flag), one))
            } else {
                factor
            };
            // SAFETY: Each row is written once through the exclusive
            // slices. Dropping output fences stores before the tail
            // sweep or any retry in scalar order.
            unsafe {
                output.write(&mut rewards[i], residual);
                output.write(&mut factors[i], keep);
            }
        }
        good == u8::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::returns::avx512::available;
    use crate::returns::columns::all_finite;
    use std::time::Instant;

    // Reuse the same populated output to exercise every non-multiple
    // of eight, padding, zero weights and cancellation.
    fn check(n: usize, off: bool, cut: bool, rounds: usize) {
        let mut d = vec![0.98; n];
        let mut x: Vec<_> = (0..n).map(|i| (i % 113) as f64 / 59. - 1.).collect();
        let mut v: Vec<_> = (0..n).map(|i| (i % 43) as f64 / 41.).collect();
        let mut w: Vec<_> = (0..n).map(|i| (i % 17) as f64 / 21.).collect();
        let mut p: Vec<_> = (0..n).map(|i| (i % 91) as f64 / 91.).collect();
        let mut mu = vec![0.67; n];
        let get = |x: &f64| *x;
        let flag = |x: &u8| *x != 0;
        let gamma = 0.97;
        let stride = if rounds == 1 { n + 7 } else { n };
        let flags: Vec<_> = (0..n)
            .map(|i| if i % 37 == 0 { 255 } else { 0u8 })
            .collect();
        for i in (0..n - 5).step_by(97) {
            d[i] = 0.;
            w[i] = f64::NAN;
            x[i + 1] = 1.;
            v[i + 1] = 1e16;
            w[i + 1] = 1e16;
            d[i + 1] = 1.;
            d[i + 2] = -0.;
            x[i + 2] = -0.;
            v[i + 2] = 0.;
            mu[i + 3] = f64::from_bits(1);
            p[i + 3] = 1.;
            p[i + 4] = 0.;
            p[i + 5] = 0.5 * f64::MIN_POSITIVE * 16.;
        }
        let rows = VTraceColumns {
            lanes: 1,
            rewards: &x,
            discounts: &d,
            values: &v,
            next_values: &w,
            target: off.then_some(&p),
            behavior: off.then_some(&mu),
            cuts: cut.then_some(flags.as_slice()),
        };
        let len = 2 * stride;
        let mut buffers = std::array::from_fn::<_, 3, _>(|_| vec![123.; len + 8]);
        let mut elapsed: [Vec<f64>; 3] = Default::default();
        for round in 0..rounds {
            for k in 0..3 {
                let mode = (round + k) % 3;
                let buffer = &mut buffers[mode];
                let shift = buffer.as_ptr().align_offset(64);
                let dst = &mut buffer[shift..shift + len];
                let t = Instant::now();
                let good = if mode == 0 {
                    rows.evaluate::<true, true>(gamma, 1., dst, get, flag) && all_finite(&dst[..n])
                } else {
                    // SAFETY: Tests dispatch only after runtime feature checks.
                    unsafe { rows.freeze_eight(gamma, dst, mode == 2, &get, &flag) }
                };
                assert!(good);
                if round >= 3 {
                    elapsed[mode].push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
            let [base, cached, streamed] = buffers.each_ref().map(|buf| {
                let shift = buf.as_ptr().align_offset(64);
                &buf[shift..shift + len]
            });
            for wide in [cached, streamed] {
                assert!(
                    wide.iter()
                        .zip(base)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n={n} off={off} cut={cut} first mismatch {:?}",
                    wide.iter()
                        .zip(base)
                        .position(|(a, b)| a.to_bits() != b.to_bits())
                );
            }
        }
        if rounds > 3 {
            for (mode, mut times) in elapsed.into_iter().enumerate() {
                times.sort_unstable_by(f64::total_cmp);
                let count = times.len();
                eprintln!(
                    "centered n={n} off={off} cut={cut} mode={mode} median_us={:.3} p95_us={:.3}",
                    times[count / 2].midpoint(times[(count - 1) / 2]),
                    times[(95 * count - 1) / 100]
                );
            }
        }
    }

    #[test]
    fn frozen_advantages_match_checked_arithmetic_bit_for_bit() {
        if !available() {
            return;
        }
        for n in 128..144 {
            for off in [true, false] {
                for cut in [false, true] {
                    check(n, off, cut, 1);
                }
            }
        }
    }

    #[test]
    #[ignore = "rotate checked advantage snapshot encodings"]
    fn compare_centered_packing() {
        if !available() {
            return;
        }
        for n in [8192, 65536, 131072, 262144] {
            for off in [true, false] {
                for cut in [false, true] {
                    check(n, off, cut, 129);
                }
            }
        }
    }
}
