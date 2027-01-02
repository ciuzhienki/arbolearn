//! Lossless transport of predictions originally produced by float32 or bfloat16
//! networks. The search and the importance ratios still use float64.
//! Require a normal float32 or a signed zero to avoid a dependence on
//! subnormal handling in the device conversion.

use super::TraceColumns;

mod constant;

#[cfg(target_arch = "x86_64")]
mod simd;
#[cfg(all(test, target_arch = "x86_64"))]
mod widths;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// A failed copy stays private to the uploader. Check the represented
// value in scalar code and its exponent and significand in SIMD code.
trait Wire: Copy {
    #[cfg(target_arch = "x86_64")]
    const DISCARD: u32;
    fn encode(x: f32) -> Self;
    fn wire_float(self) -> f32;
    #[cfg(target_arch = "x86_64")]
    unsafe fn put4(dst: &mut [Self; 4], v: __m128);
    #[cfg(target_arch = "x86_64")]
    unsafe fn put8(dst: &mut [Self; 8], v: __m256);
}

impl Wire for f32 {
    #[cfg(target_arch = "x86_64")]
    const DISCARD: u32 = 52 - 23;

    fn encode(x: f32) -> Self {
        x
    }
    fn wire_float(self) -> f32 {
        self
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn put4(dst: &mut [Self; 4], v: __m128) {
        // SAFETY: Four writable floats.
        unsafe { _mm_storeu_ps(dst.as_mut_ptr(), v) };
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn put8(dst: &mut [Self; 8], v: __m256) {
        // SAFETY: Eight writable floats.
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) };
    }
}

impl Wire for u16 {
    #[cfg(target_arch = "x86_64")]
    const DISCARD: u32 = 52 - 7;

    fn encode(x: f32) -> Self {
        (x.to_bits() >> 16) as u16
    }
    fn wire_float(self) -> f32 {
        f32::from_bits(u32::from(self) << 16)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn put4(dst: &mut [Self; 4], v: __m128) {
        let words = _mm_castps_si128(v);
        let a = _mm_srli_epi32::<16>(words);
        // SAFETY: Four words in range 0..=65535, eight writable bytes.
        unsafe { _mm_storel_epi64(dst.as_mut_ptr().cast(), _mm_packus_epi32(a, a)) };
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx2")]
    unsafe fn put8(dst: &mut [Self; 8], v: __m256) {
        let words = _mm256_castps_si256(v);
        let a = _mm256_cvtepi32_epi16(_mm256_srli_epi32::<16>(words));
        // SAFETY: Eight bfloat16 words fill the destination exactly.
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), a) };
    }
}

#[inline]
fn exact(x: f64, packed: f32) -> bool {
    (f64::from(packed).to_bits() == x.to_bits()) & (packed.is_normal() | (packed == 0.))
}

fn copy<N, W: Wire, const UNIT: bool, const POSITIVE: bool>(
    source: &[N],
    dest: &mut [W],
    number: &impl Fn(&N) -> f64,
) -> bool {
    let mut valid = true;
    for (v, x) in source.iter().zip(dest) {
        let v = number(v);
        *x = W::encode(v as f32);
        valid &= exact(v, x.wire_float());
        if UNIT {
            valid &= super::unit(v);
        }
        if POSITIVE {
            valid &= v > 0.;
        }
    }
    valid
}

fn plane<N, W: Wire, const UNIT: bool, const POSITIVE: bool>(
    source: &[N],
    dest: &mut [W],
    number: &impl Fn(&N) -> f64,
) -> bool {
    let Some((cells, padding)) = dest.split_at_mut_checked(source.len()) else {
        return false;
    };
    padding.fill(W::encode(0.));
    #[cfg(target_arch = "x86_64")]
    if source.len() >= 256
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx2")
    {
        // SAFETY: All target features are checked. The two slices have equal length.
        return unsafe { simd::eight::<_, W, UNIT, POSITIVE>(source, cells, number) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above. All ranges are checked slices.
        return unsafe { simd::wide::<_, W, UNIT, POSITIVE>(source, cells, number) };
    }
    copy::<_, W, UNIT, POSITIVE>(source, cells, number)
}

impl<N> TraceColumns<'_, N> {
    // The caller has checked dimensions and determined whether v and q
    // are interchangeable. Quickly reject double precision sources before
    // allocating a transfer buffer. Always check every cell while packing.
    pub(crate) fn may_narrow(
        &self,
        planes: usize,
        constant: bool,
        number: impl Fn(&N) -> f64,
    ) -> bool {
        self.fits::<f32>(planes, constant, number)
    }

    pub(crate) fn may_bfloat(
        &self,
        planes: usize,
        constant: bool,
        number: impl Fn(&N) -> f64,
    ) -> bool {
        self.fits::<u16>(planes, constant, number)
    }

    fn fits<W: Wire>(&self, planes: usize, constant: bool, number: impl Fn(&N) -> f64) -> bool {
        let eligible = |column: &[N]| {
            column.iter().take(32).all(|x| {
                let v = number(x);
                exact(v, W::encode(v as f32).wire_float())
            })
        };
        eligible(self.rewards)
            && (constant || eligible(self.discounts))
            && eligible(self.values)
            && (planes == 4 || eligible(self.q))
            && (constant || (eligible(self.target) && self.behavior.is_none_or(eligible)))
    }

    pub(crate) fn write_narrow(
        &self,
        planes: usize,
        constant: bool,
        dest: &mut [f32],
        number: impl Fn(&N) -> f64,
    ) -> bool {
        self.write_wire(planes, constant, dest, number)
    }

    pub(crate) fn write_bfloat(
        &self,
        planes: usize,
        constant: bool,
        dest: &mut [u16],
        number: impl Fn(&N) -> f64,
    ) -> bool {
        self.write_wire(planes, constant, dest, number)
    }

    fn write_wire<W: Wire>(
        &self,
        planes: usize,
        constant: bool,
        dest: &mut [W],
        number: impl Fn(&N) -> f64,
    ) -> bool {
        let n = self.rewards.len();
        let sent = if constant {
            planes - 2
        } else {
            planes + usize::from(self.behavior.is_some())
        };
        if n == 0 || n.checked_mul(sent) != Some(dest.len()) {
            return false;
        }
        let mut out = dest.chunks_exact_mut(n);
        let mut next = || out.next().unwrap_or_default();
        plane::<_, W, false, false>(self.rewards, next(), &number)
            && (constant || plane::<_, W, true, false>(self.discounts, next(), &number))
            && plane::<_, W, false, false>(self.values, next(), &number)
            && (planes == 4 || plane::<_, W, false, false>(self.q, next(), &number))
            && (constant
                || (plane::<_, W, true, false>(self.target, next(), &number)
                    && self
                        .behavior
                        .is_none_or(|mu| plane::<_, W, true, true>(mu, next(), &number))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn packing_accepts_only_exact_normal_values_and_valid_probabilities() -> Result<(), Error> {
        let n = 5 * 207;
        let m = n - 5;
        let r = [
            0.,
            -0.,
            1.,
            -1.,
            f64::from(f32::MAX),
            f64::from(f32::MIN_POSITIVE),
        ]
        .into_iter()
        .cycle()
        .take(n)
        .collect::<Vec<_>>();
        let d = [1., 0.25, -0.]
            .into_iter()
            .cycle()
            .take(n)
            .collect::<Vec<_>>();
        let mut out = vec![f32::NAN; n * 6];
        let mu = vec![0.75; m];
        let input = TraceColumns {
            lanes: 5,
            rewards: &r,
            discounts: &d,
            values: &r,
            q: &d[..m],
            target: &d[..m],
            behavior: Some(&mu),
        };
        assert_eq!(input.plane_count(|x| *x)?, 5);
        assert!(input.may_narrow(5, false, |x| *x));
        assert!(input.write_narrow(5, false, &mut out, |x| *x));
        for (i, src) in [&r[..], &d, &r, &d[..m], &d[..m], &mu].iter().enumerate() {
            let row = &out[i * n..(i + 1) * n];
            assert!(
                src.iter()
                    .zip(row)
                    .all(|(a, b)| a.to_bits() == f64::from(*b).to_bits())
            );
            assert!(row[src.len()..].iter().all(|x| x.to_bits() == 0));
        }
        let shared = TraceColumns {
            q: &r[..m],
            behavior: None,
            ..input
        };
        assert_eq!(shared.plane_count(|x| *x)?, 4);
        assert!(!shared.write_narrow(4, false, &mut out, |x| *x));
        assert!(shared.write_narrow(4, false, &mut out[..4 * n], |x| *x));
        for i in [0, 1, 2, 3, m - 1, n - 1] {
            for bad in [
                f64::NAN,
                f64::INFINITY,
                f64::MIN,
                1_f64.next_up(),
                f64::from(f32::from_bits(1)),
                f64::from_bits(1),
            ] {
                let mut invalid = r.clone();
                invalid[i] = bad;
                let row = TraceColumns {
                    values: &invalid,
                    ..input
                };
                assert_eq!(row.may_narrow(5, false, |x| *x), i >= 32);
                assert!(!row.write_narrow(5, false, &mut out, |x| *x));
            }
        }
        for bad in [-0., 0., 1.25, -1.] {
            let mut invalid = mu.clone();
            invalid[m - 1] = bad;
            let row = TraceColumns {
                behavior: Some(&invalid),
                ..input
            };
            assert!(!row.write_narrow(5, false, &mut out, |x| *x));
            let row = TraceColumns {
                target: &invalid,
                ..input
            };
            assert_eq!(row.write_narrow(5, false, &mut out, |x| *x), bad == 0.);
        }
        Ok(())
    }
}

#[cfg(test)]
mod bfloat_tests {
    use super::*;
    use crate::Error;

    #[test]
    fn every_normal_encoding_round_trips_and_other_words_fail() {
        let mut valid = vec![];
        let mut words = vec![];
        for x in 0..=u16::MAX {
            let v = x.wire_float();
            if v.is_normal() || v == 0. {
                valid.push(f64::from(v));
                words.push(x);
            } else {
                assert!(!plane::<_, u16, false, false>(
                    &[f64::from(v)],
                    &mut [0],
                    &|x| *x
                ));
            }
        }
        let mut dest = vec![0; valid.len()];
        assert!(plane::<_, _, false, false>(&valid, &mut dest, &|x| *x));
        assert_eq!(dest, words);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Exercise the four-wide fallback even on AVX-512 hosts.
            assert!(unsafe { simd::wide::<_, _, false, false>(&valid, &mut dest, &|x| *x) });
            assert_eq!(dest, words);
        }
    }

    #[test]
    fn last_word_controls_eligibility_after_a_positive_probe() -> Result<(), Error> {
        let n = 4099;
        let mut values = vec![1.; n];
        let d = vec![0.75; n];
        let (active, _) = d.split_at(n - 1);
        for v in [
            0.,
            -0.,
            0.5,
            f64::from(f32::MIN_POSITIVE),
            f64::from(0.5_f32.next_up()),
            f64::MIN_POSITIVE,
            1_f64.next_down(),
            f64::INFINITY,
            f64::NAN,
        ] {
            *values.last_mut().ok_or(Error::Dimensions)? = v;
            let columns = TraceColumns {
                lanes: 1,
                rewards: &d,
                discounts: &d,
                values: &values,
                q: active,
                target: active,
                behavior: Some(active),
            };
            assert!(columns.may_bfloat(5, false, |&x| x));
            let mut words = vec![0; n * 6];
            let short = columns.write_bfloat(5, false, &mut words, |&x| x);
            assert_eq!(short, exact(v, u16::encode(v as f32).wire_float()));
            if short {
                let last = words.get(n * 3 - 1).ok_or(Error::Dimensions)?;
                assert_eq!(f64::from(last.wire_float()).to_bits(), v.to_bits());
            }
            let mut floats = vec![0.; n * 6];
            assert_eq!(
                columns.write_narrow(5, false, &mut floats, |&x| x),
                exact(v, v as f32)
            );
        }
        Ok(())
    }
}
