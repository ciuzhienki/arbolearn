//! Four independent value or advantage paths using the scalar backup order.
use super::{Strip, VTraceColumns};
use crate::returns::avx2::{advance, clipped, finite, load, reset, store, unit};
use std::arch::x86_64::*;

impl<N, F> VTraceColumns<'_, N, F> {
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn four<'a, const CENTERED: bool, const TERMS: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        strip: Strip<'a, impl Iterator<Item = (usize, &'a mut [f64])>>,
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        match (self.target.is_some(), self.cuts.is_some()) {
            (false, false) => {
                self.scan_four::<CENTERED, TERMS, false, false>(gamma, lambda, strip, number, flag)
            }
            (false, true) => {
                self.scan_four::<CENTERED, TERMS, false, true>(gamma, lambda, strip, number, flag)
            }
            (true, false) => {
                self.scan_four::<CENTERED, TERMS, true, false>(gamma, lambda, strip, number, flag)
            }
            (true, true) => {
                self.scan_four::<CENTERED, TERMS, true, true>(gamma, lambda, strip, number, flag)
            }
        }
    }

    // For a partial final vector, move its start back inside the
    // strip. The repeated lanes read the same immutable inputs and
    // the previous timestep's result. Only this worker writes them.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::indexing_slicing)]
    fn scan_four<'a, const CENTERED: bool, const TERMS: bool, const OFF: bool, const CUT: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        Strip { mut later, rows }: Strip<'a, impl Iterator<Item = (usize, &'a mut [f64])>>,
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        let width = later.len();
        let suffix = (!width.is_multiple_of(4)).then(|| width - 4);
        let last = self.rewards.len() - self.lanes;
        let planes = [
            self.rewards,
            self.discounts,
            self.values,
            self.next_values,
            self.target.unwrap_or(self.values),
            self.behavior.unwrap_or(self.values),
        ];
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.);
        let gamma = _mm256_set1_pd(gamma);
        let mut good = _mm256_cmp_pd::<_CMP_EQ_OQ>(zero, zero);
        for (start, dst) in rows {
            let end = start + width;
            for offset in std::iter::once(0).chain(suffix) {
                let start = start + offset;
                let [r, d, v, next, pi, mu] = planes.map(|p| p[start..end].as_chunks::<4>().0);
                let flags = if CUT {
                    self.cuts.unwrap_or_default()[start..end].as_chunks::<4>().0
                } else {
                    &[]
                };
                let decay = if start >= last {
                    zero
                } else {
                    _mm256_set1_pd(lambda)
                };
                let baseline = if CENTERED || start >= last {
                    v
                } else {
                    self.values[start + self.lanes..end + self.lanes]
                        .as_chunks::<4>()
                        .0
                };
                let tail = later[offset..width].as_chunks_mut::<4>().0;
                let result = dst[offset..width].as_chunks_mut::<4>().0;
                for i in 0..result.len() {
                    let x = load(&r[i], number);
                    let base = load(&v[i], number);
                    let discount = load(&d[i], number);
                    // Ordinary on-policy state targets always include the full
                    // reward, even on a zero-discount edge. Checking their
                    // result also checks x. A clipped ratio can hide x.
                    let mut valid = _mm256_and_pd(unit(discount), finite(base));
                    if OFF || CENTERED {
                        valid = _mm256_and_pd(valid, finite(x));
                    }
                    let rho = if OFF {
                        clipped(load(&pi[i], number), load(&mu[i], number), &mut valid)
                    } else {
                        one
                    };
                    let effective = _mm256_mul_pd(rho, discount);
                    let factor = _mm256_mul_pd(gamma, effective);
                    let child = load(&next[i], number);
                    let w = if CUT {
                        _mm256_andnot_pd(reset(&flags[i], flag), decay)
                    } else {
                        decay
                    };
                    let result_value = if CENTERED {
                        // Centered TD errors are independent of the suffix.
                        // A narrow tile can precompute both coefficients.
                        let keep = _mm256_mul_pd(factor, w);
                        let delta = super::centered::error(
                            x,
                            base,
                            child,
                            factor,
                            _mm256_mul_pd(gamma, discount),
                            &mut valid,
                        );
                        let intercept = _mm256_mul_pd(rho, delta);
                        if TERMS {
                            store(&mut tail[i], keep);
                            intercept
                        } else {
                            let later = load(&tail[i], &|x| *x);
                            _mm256_fmadd_pd(keep, later, intercept)
                        }
                    } else {
                        let weighted = if OFF {
                            crate::returns::avx2::mixture(x, base, rho)
                        } else {
                            x
                        };
                        let q = load(&baseline[i], number);
                        let later = load(&tail[i], &|x| *x);
                        let value = advance(weighted, factor, child, q, w, later);
                        let closed = _mm256_cmp_pd::<_CMP_EQ_OQ>(effective, zero);
                        let value = _mm256_blendv_pd(value, weighted, closed);
                        valid = _mm256_and_pd(valid, finite(value));
                        value
                    };
                    store(&mut result[i], result_value);
                    good = _mm256_and_pd(good, valid);
                }
            }
            later = dst;
        }
        // In a centered row even a zero coefficient propagates nonfinite values.
        _mm256_movemask_pd(good) == 15 && (!CENTERED || crate::returns::columns::all_finite(later))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn supported() -> bool {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }

    fn scan<const CENTERED: bool>(
        columns: &VTraceColumns<'_>,
        width: usize,
        offset: usize,
        gamma: f64,
        lambda: f64,
        vector: bool,
    ) -> Vec<u64> {
        let stride = columns.lanes;
        let n = columns.rewards.len() / stride;
        let mut dst = vec![0.; width * n];
        let mut later = vec![0.; width];
        let rows = dst
            .chunks_exact_mut(width)
            .enumerate()
            .rev()
            .map(|(i, row)| (i * stride + offset, row));
        let output = Strip {
            rows,
            later: &mut later,
        };
        let ok = if vector {
            // SAFETY: The test checked AVX2 and FMA before constructing these inputs.
            unsafe { columns.four::<CENTERED, false>(gamma, lambda, output, &|x| *x, &|x| *x) }
        } else {
            columns.sweep::<CENTERED, false>(gamma, lambda, output, |x| *x, |x| *x)
        };
        assert!(ok);
        dst.into_iter().chain(later).map(f64::to_bits).collect()
    }

    #[test]
    fn four_lane_state_and_advantage_paths_preserve_rounding_in_strips() {
        if !supported() {
            return;
        }
        let lanes = 17;
        let n = lanes * 32;
        let mut r = (0..n)
            .map(|i| (i % 37) as f64 / 7. - 1.)
            .collect::<Vec<_>>();
        let mut d = (0..n).map(|i| (i % 47) as f64 / 46.).collect::<Vec<_>>();
        let mut v = (0..n).map(|i| (i % 71) as f64 / 11.).collect::<Vec<_>>();
        let mut child = (0..n).map(|i| (i % 53) as f64 / 31.).collect::<Vec<_>>();
        let p = (0..n).map(|i| (i % 29) as f64 / 28.).collect::<Vec<_>>();
        let mut mu = vec![0.75; n];
        let flags = (0..n).map(|i| i % 11 == 5).collect::<Vec<_>>();
        for i in (1..n - 4).step_by(67) {
            r[i] = 1.;
            d[i] = 1.;
            v[i] = 1e16;
            child[i] = 1e16;
            if i + lanes + 3 < n {
                child[i + 3] = v[i + lanes + 3];
            }
            d[i + 1] = -0.;
            r[i + 1] = -0.;
            v[i + 1] = 0.;
            child[i + 1] = f64::NAN;
            mu[i + 2] = f64::from_bits(1);
        }
        for off in [false, true] {
            for cuts in [None, Some(flags.as_slice())] {
                let batch = VTraceColumns {
                    lanes,
                    rewards: &r,
                    discounts: &d,
                    values: &v,
                    next_values: &child,
                    target: off.then_some(&p[..]),
                    behavior: off.then_some(&mu[..]),
                    cuts,
                };
                for gamma in [0., 0.97, 1.] {
                    for (width, offset) in [
                        (4, 0),
                        (5, 4),
                        (6, 11),
                        (7, 5),
                        (8, 3),
                        (13, 1),
                        (16, 1),
                        (17, 0),
                    ] {
                        for lambda in [-0., 0., 0.853, 1.] {
                            let centered =
                                |vector| scan::<true>(&batch, width, offset, gamma, lambda, vector);
                            let states = |vector| {
                                scan::<false>(&batch, width, offset, gamma, lambda, vector)
                            };
                            assert_eq!(centered(false), centered(true));
                            assert_eq!(states(false), states(true));
                        }
                    }
                }
            }
        }
    }
}
