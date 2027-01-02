//! Reduce exp((selector - peak) / temperature) and its dot product
//! while the decoded host row is still in cache. The last normalization
//! uses the same CUDA pass as a visit-weighted mean.

use super::{paired::Capture, *};
use crate::kernel::rank::exact_inverse;

// For x in [-700, 0], round x / ln(2) to the nearest eighth. The
// exponent of the bias makes one ulp 1/8. Its lowest three bits select
// the positive fractional part even when k is negative. SCALEF supplies
// 2^floor(k). Correct each rounded table entry T[j] with the residual
// ln(2^(j/8) / T[j]), precomputed in higher precision. This leaves a
// reduced argument |r| < 0.044 and a degree-eight Taylor remainder
// smaller than exp(0.044) * 0.044^9 / 9! < 2e-18.
#[inline]
#[target_feature(enable = "avx512f")]
fn weight(x: __m512d) -> __m512d {
    let v = _mm512_set1_pd;
    let madd = _mm512_fmadd_pd;
    let bias = v(844_424_930_131_968.);
    let biased = madd(x, v(std::f64::consts::LOG2_E), bias);
    let k = _mm512_sub_pd(biased, bias);
    let index = _mm512_castpd_si512(biased);
    let table = _mm512_setr_pd(
        1.,
        1.090_507_732_665_257_7,
        1.189_207_115_002_721,
        1.296_839_554_651_009_6,
        std::f64::consts::SQRT_2,
        1.542_210_825_407_940_7,
        1.681_792_830_507_429,
        1.834_008_086_409_342_4,
    );
    let fraction = _mm512_permutexvar_pd(index, table);
    let reduced = madd(k, v(-0.693_147_180_369_123_8), x);
    let residual = _mm512_permutexvar_pd(
        index,
        _mm512_setr_pd(
            0.,
            -2.793_911_485_951_573_3e-17,
            3.348_462_333_625_152_4e-17,
            1.957_258_529_311_203_6e-17,
            -6.835_808_657_661_923e-17,
            5.154_830_117_078_678_3e-17,
            4.875_160_526_227_062e-17,
            1.790_126_907_604_513e-17,
        ),
    );
    let r = _mm512_add_pd(madd(k, v(-1.908_214_929_270_587_7e-10), reduced), residual);
    let c = madd(r, v(1. / 40_320.), v(1. / 5_040.));
    let c = madd(r, c, v(1. / 720.));
    let c = madd(r, c, v(1. / 120.));
    let c = madd(r, c, v(1. / 24.));
    let c = madd(r, c, v(1. / 6.));
    let c = madd(r, c, v(0.5));
    let small = madd(_mm512_mul_pd(r, r), c, r);
    let e = madd(fraction, small, fraction);
    _mm512_scalef_pd(e, k)
}

impl Capture {
    #[allow(clippy::indexing_slicing)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    pub(super) fn boltzmann(
        mut self,
        t: f64,
        row: usize,
        scratch: &Scratch,
        meta: &mut [f64; FIELDS],
    ) -> Result<(), Error> {
        if self.invalid {
            return Err(Error::Numerical { row });
        }
        if self.count == 0 {
            return Err(Error::Root { row });
        }
        for k in 1..4 {
            self.minimum[0] = _mm512_min_pd(self.minimum[0], self.minimum[k]);
            self.maximum[0] = _mm512_max_pd(self.maximum[0], self.maximum[k]);
        }
        let min = _mm512_reduce_min_pd(self.minimum[0]);
        let max = _mm512_reduce_max_pd(self.maximum[0]);
        let peak = min.abs().max(max.abs());
        if min == max {
            if min != 0. {
                *meta = [0., 1., min, min];
                return Ok(());
            }
            // Preserve the first supported zero's sign. An eligible slot can
            // still underflow, so only use it when even division by the full
            // width (at most 4096) leaves a positive normal probability.
            if let Some((i, x)) = scratch
                .selector
                .iter()
                .enumerate()
                .find(|(_, x)| x.is_finite())
                && (*x - self.top) / t >= -700.
            {
                let first = scratch.q[i];
                *meta = [0., 1., first, first];
                return Ok(());
            }
        }
        if (f64::MIN_POSITIVE * 4294967296. ..=1e288).contains(&peak) {
            let normal = match exact_inverse(t) {
                Some(inv) => self.reduce::<true>(scratch, inv),
                None => self.reduce::<false>(scratch, t),
            };
            if let Some((dot, mass)) = normal
                && dot.abs() > peak * (mass * (scratch.q.len() + 128) as f64 * f64::EPSILON)
            {
                *meta = [dot, mass, min, max];
                return Ok(());
            }
        }
        // Preserve scalar semantics for underflow, extreme payoffs,
        // cancellation, and constant signed zeros. No foreign rereads.
        let mask = scratch
            .selector
            .iter()
            .map(|x| x.is_finite())
            .collect::<Vec<_>>();
        let value = Rule::Boltzmann(t)
            .expected_masked(&scratch.selector, Some(&scratch.q), None, Some(&mask))
            .map_err(|_| Error::Numerical { row })?;
        *meta = [0., 1., value, value];
        Ok(())
    }

    #[inline]
    #[allow(clippy::indexing_slicing)]
    #[target_feature(enable = "avx512f")]
    fn reduce<const INVERSE: bool>(&self, scratch: &Scratch, factor: f64) -> Option<(f64, f64)> {
        let scale = _mm512_set1_pd(factor);
        let zero = _mm512_setzero_pd();
        let mut partial = [zero; 4];
        let mut masses = [zero; 4];
        let mut clipped = 0u8;
        for (xs, ys) in scratch
            .selector
            .as_chunks::<32>()
            .0
            .iter()
            .zip(scratch.q.as_chunks::<32>().0)
        {
            for k in 0..4 {
                // SAFETY: Both scratch rows consist of four eight-double groups.
                let (x, y) = unsafe {
                    (
                        _mm512_loadu_pd(xs.as_chunks::<8>().0[k].as_ptr()),
                        _mm512_loadu_pd(ys.as_chunks::<8>().0[k].as_ptr()),
                    )
                };
                // Capture replaced masked selectors with -infinity. They fail
                // the same cutoff as negligible weights. The masked FMA never
                // incorporates a padded critic, even if it contains a NaN.
                let diff = _mm512_sub_pd(x, _mm512_set1_pd(self.top));
                let arg = if INVERSE {
                    _mm512_mul_pd(diff, scale)
                } else {
                    _mm512_div_pd(diff, scale)
                };
                let valid = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(arg, _mm512_set1_pd(-700.));
                clipped |= _mm512_mask_cmp_pd_mask::<_CMP_GT_OQ>(
                    !valid,
                    x,
                    _mm512_set1_pd(f64::NEG_INFINITY),
                );
                let w = weight(_mm512_max_pd(_mm512_set1_pd(-700.), arg));
                masses[k] = _mm512_mask_add_pd(masses[k], valid, masses[k], w);
                partial[k] = _mm512_mask3_fmadd_pd(w, y, partial[k], valid);
            }
        }
        // For live logits below the normal range, only the scalar rule
        // knows exactly which probabilities round to zero. A different
        // payoff there must not break a tie on the true support. The
        // fallback also recovers overflowing score differences at high t.
        if clipped != 0 {
            return None;
        }
        Some((sum(partial), sum(masses)))
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests {
    use super::*;
    use arbolearn::rng::Rng;

    #[test]
    fn exponential_range_and_reduction_boundaries() {
        if !available(64) {
            return;
        }
        let check = |x: f64| {
            if x < -700. {
                return;
            }
            // SAFETY: available checks AVX-512, with default rounding.
            let got = unsafe { _mm512_reduce_max_pd(weight(_mm512_set1_pd(x))) };
            assert!(
                got.to_bits().abs_diff(x.exp().to_bits()) <= 2,
                "{x}: {got} vs {}",
                x.exp()
            );
        };
        for i in 0..=70_000 {
            check(-f64::from(i) / 100.);
        }
        let mut rng = Rng::new(82421);
        for _ in 0..100_000 {
            check(-700. * rng.open01());
        }
        for k in 0..8080 {
            let x = -(f64::from(k) + 0.5) * std::f64::consts::LN_2 / 8.;
            for x in [x.next_down(), x, x.next_up()] {
                check(x);
            }
        }
    }

    #[test]
    fn underflow_preserves_an_exact_constant_on_the_support() {
        if !available(96) {
            return;
        }
        let mut scores = [-1000.; 96];
        let mut critic = [5.; 96];
        for i in [0, 32, 64] {
            scores[i] = 0.;
            critic[i] = 0.1;
        }
        let input = RootSlices::<_, u32, bool> {
            actions: 96,
            scores: &scores,
            critic: Some(&critic),
            visits: None,
            mask: None,
        };
        let mut fields = [0.; 4];
        let mut scratch = Scratch::new(96, true);
        let rule = Rule::Boltzmann(1.);
        Stream::supported(&input, rule, 1)
            .unwrap()
            .pack(
                0,
                &mut fields,
                &mut scratch,
                |x| *x,
                |x| *x,
                |x| u8::from(*x),
            )
            .unwrap();
        let [dot, mass, low, high] = fields;
        let got = if low == high {
            low
        } else {
            (dot / mass).clamp(low, high)
        };
        assert_eq!(got, 0.1);
        assert_eq!(
            rule.expected_masked(&scores, Some(&critic), None, None),
            Ok(got)
        );
    }

    #[test]
    fn soft_means_retain_original_slots_and_match_scalar_rules() {
        if !available(64) {
            return;
        }
        let mut rng = Rng::new(771);
        for width in [64, 96, 512, 4096] {
            let mut q = (0..width)
                .map(|_| rng.open01() * 12. - 6.)
                .collect::<Vec<_>>();
            let mut y = (0..width)
                .map(|_| rng.open01() * 50. - 25.)
                .collect::<Vec<_>>();
            let mask = (0..width).map(|i| i % 6 != 2).collect::<Vec<_>>();
            for i in (2..width).step_by(6) {
                q[i] = f64::NAN;
                y[i] = f64::INFINITY;
            }
            for mode in 0..6 {
                match mode {
                    1 => y[3] = f64::MAX,
                    2 => {
                        y.fill(0.);
                        y[0] = -0.;
                    }
                    3 => {
                        y.fill(f64::from_bits(2));
                        y[1] = f64::from_bits(4);
                    }
                    4 => {
                        q.fill(5.);
                        y.fill(0.);
                        y[0] = -1.;
                        y[1] = 1.;
                    }
                    5 => {
                        q[0] = -f64::MAX;
                        q[1] = f64::MAX;
                    }
                    _ => {}
                }
                for critic in [None, Some(y.as_slice())] {
                    let src = RootSlices::<_, u32, _> {
                        actions: width,
                        scores: &q,
                        critic,
                        mask: Some(&mask),
                        visits: None,
                    };
                    for t in [
                        0.25,
                        0.01,
                        0.13,
                        1.,
                        f64::from_bits(1),
                        f64::MAX / 128.,
                        f64::MIN_POSITIVE.recip(),
                        f64::MAX,
                    ] {
                        let rule = Rule::Boltzmann(t);
                        let stream = Stream::supported(&src, rule, 1).unwrap();
                        let mut fields = [0.; 4];
                        let mut scratch = Scratch::new(width, true);
                        let calls = std::cell::Cell::new(0);
                        stream
                            .pack(
                                0,
                                &mut fields,
                                &mut scratch,
                                |x| {
                                    calls.set(calls.get() + 1);
                                    *x
                                },
                                |n| *n,
                                |m| u8::from(*m),
                            )
                            .unwrap();
                        assert_eq!(
                            calls.get(),
                            if critic.is_some() { 2 * width } else { width }
                        );
                        let [dot, mass, lo, hi] = fields;
                        let got = if lo == hi {
                            lo
                        } else {
                            (dot / mass).clamp(lo, hi)
                        };
                        let expected = rule.expected_masked(&q, critic, None, Some(&mask)).unwrap();
                        if expected == 0. || expected.is_subnormal() {
                            assert_eq!(got.to_bits(), expected.to_bits(), "{mode} {t} {width}");
                        } else {
                            assert!(
                                (got - expected).abs() <= 3e-13 * expected.abs().max(1.),
                                "{mode} {t} {width} {got} {expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}
