//! Masked maxima with an optional second table for evaluation.

use super::Error;

/// Return the maximum enabled score in parallel score and mask slices.
/// Read arbitrary numeric formats without materializing an intermediate
/// row. The callback yields the score and its eligibility flag. It must
/// give a stable result on repeated reads. The first signed zero wins.
/// Disabled slots can contain any value.
///
/// # Errors
///
/// The lengths must agree. At least one slot must be enabled, and every
/// enabled score must be finite.
pub fn masked_maximum_by<T, M>(
    values: &[T],
    legal: &[M],
    read: impl Fn(&T, &M) -> (f64, bool),
) -> Result<f64, Error> {
    peak(values, values, legal, |x, _, m| read(x, m))
}

/// First eligible maximum and its payoff from borrowed columns. The
/// decoder returns the selection score, payoff and eligibility flag.
/// This is [`super::masked_argmax`] for data that requires conversion.
/// Keep the input stable across reads. An input slot may be read
/// more than once. Every enabled payoff must be finite, even for a losing slot.
///
/// # Errors
///
/// The columns must have equal length. At least one slot must be
/// eligible, and both numbers at every eligible slot must be finite.
pub fn masked_argmax_by<T, C, M>(
    values: &[T],
    payoffs: &[C],
    legal: &[M],
    read: impl Fn(&T, &C, &M) -> (f64, f64, bool),
) -> Result<(usize, f64), Error> {
    let top = paired_peak(values, payoffs, legal, &read)?;
    values
        .iter()
        .zip(payoffs)
        .zip(legal)
        .enumerate()
        .find_map(|(slot, ((x, y), m))| {
            let (score, payoff, on) = read(x, y, m);
            (on & (score == top)).then_some((slot, payoff))
        })
        .ok_or(Error::NoDecision)
}

pub(super) fn paired_peak<T, C, M>(
    values: &[T],
    payoffs: &[C],
    legal: &[M],
    read: impl Fn(&T, &C, &M) -> (f64, f64, bool),
) -> Result<f64, Error> {
    peak(values, payoffs, legal, |x, y, m| {
        let (score, payoff, on) = read(x, y, m);
        // Forward any invalid payoff through the same masked check.
        (
            std::hint::select_unpredictable(payoff.is_finite(), score, payoff),
            on,
        )
    })
}

fn peak<T, C, M>(
    values: &[T],
    payoffs: &[C],
    legal: &[M],
    read: impl Fn(&T, &C, &M) -> (f64, bool),
) -> Result<f64, Error> {
    if legal.len() != values.len() || payoffs.len() != values.len() {
        return Err(Error::Dimensions);
    }
    // Independent accumulators keep comparisons vectorizable.
    let (rows, tail) = values.as_chunks::<8>();
    let (critics, end) = payoffs.as_chunks::<8>();
    let (masks, rest) = legal.as_chunks::<8>();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled for the compilation target. The helper
    // uses only register operations and safe array destructuring.
    let mut top = unsafe { extrema(rows, critics, masks, &read) }?;
    #[cfg(target_arch = "x86_64")]
    let mut top = if !rows.is_empty() && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available for the complete block scan.
        unsafe { extrema(rows, critics, masks, &read) }?
    } else {
        portable(rows, critics, masks, &read)?
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    let mut top = portable(rows, critics, masks, &read)?;
    for ((score, payoff), flag) in tail.iter().zip(end).zip(rest) {
        let (x, on) = read(score, payoff, flag);
        if on {
            if !x.is_finite() {
                return Err(Error::NonFinite);
            }
            top = top.max(x);
        }
    }
    if top == f64::NEG_INFINITY {
        Err(Error::NoDecision)
    } else if top == 0. || top == -f64::MAX {
        // Keep the first signed zero. At the lowest finite value,
        // distinguish a legal maximum from entirely disabled SIMD lanes.
        values
            .iter()
            .zip(payoffs)
            .zip(legal)
            .find_map(|((score, payoff), flag)| {
                let (x, on) = read(score, payoff, flag);
                (on && x == top).then_some(x)
            })
            .ok_or(Error::NoDecision)
    } else {
        Ok(top)
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
fn portable<T, C, M>(
    rows: &[[T; 8]],
    critics: &[[C; 8]],
    masks: &[[M; 8]],
    read: &impl Fn(&T, &C, &M) -> (f64, bool),
) -> Result<f64, Error> {
    let mut peak = [f64::NEG_INFINITY; 8];
    let mut valid = [true; 8];
    for ((row, critic), mask) in rows.iter().zip(critics).zip(masks) {
        for (((score, payoff), flag), (ok, high)) in row
            .iter()
            .zip(critic)
            .zip(mask)
            .zip(valid.iter_mut().zip(&mut peak))
        {
            let (x, on) = read(score, payoff, flag);
            *ok &= !on | x.is_finite();
            if on & (x > *high) {
                *high = x;
            }
        }
    }
    if !valid.into_iter().all(|x| x) {
        return Err(Error::NonFinite);
    }
    Ok(super::best(&peak))
}

// MAXPD can discard a NaN when another lane wins later. Accumulate
// the validity mask independently and include both signs of infinity.
// At -MAX the caller checks the original row, including an empty mask.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn extrema<T, C, M>(
    rows: &[[T; 8]],
    critics: &[[C; 8]],
    masks: &[[M; 8]],
    read: &impl Fn(&T, &C, &M) -> (f64, bool),
) -> Result<f64, Error> {
    use std::arch::x86_64::*;
    let mut high = [_mm256_set1_pd(-f64::MAX); 2];
    let mut invalid = [_mm256_setzero_pd(); 2];
    let limit = _mm256_set1_pd(f64::INFINITY);
    for ((row, critic), mask) in rows.iter().zip(critics).zip(masks) {
        let mut lanes = [0.; 8];
        let mut enabled = [0; 8];
        // The row, critic and mask each contain exactly eight entries.
        // A fixed trip count lets LLVM load native columns in vectors.
        // Nested iterator zips can retain an end check for every lane.
        #[allow(clippy::indexing_slicing)]
        for i in 0..8 {
            let (value, on) = read(&row[i], &critic[i], &mask[i]);
            lanes[i] = value;
            enabled[i] = u8::from(on);
        }
        let groups = lanes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(enabled.as_chunks::<4>().0);
        for (((p, flags), best), bad) in groups.zip(&mut high).zip(&mut invalid) {
            let bytes = _mm_cvtsi32_si128(i32::from_le_bytes(*flags));
            let off = _mm256_cmpeq_epi64(_mm256_cvtepu8_epi64(bytes), _mm256_setzero_si256());
            // SAFETY: Each load covers one complete four-element array.
            let raw = unsafe { _mm256_loadu_pd(p.as_ptr()) };
            let x = _mm256_blendv_pd(raw, _mm256_set1_pd(-f64::MAX), _mm256_castsi256_pd(off));
            let magnitude = _mm256_andnot_pd(_mm256_set1_pd(-0.), x);
            *bad = _mm256_or_pd(*bad, _mm256_cmp_pd::<_CMP_NLT_UQ>(magnitude, limit));
            *best = _mm256_max_pd(*best, x);
        }
    }
    let [a, b] = invalid;
    if _mm256_movemask_pd(_mm256_or_pd(a, b)) != 0 {
        return Err(Error::NonFinite);
    }
    let [a, b] = high;
    let x = _mm256_max_pd(a, b);
    let pair = _mm_max_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd::<1>(x));
    Ok(_mm_cvtsd_f64(_mm_max_sd(pair, _mm_unpackhi_pd(pair, pair))))
}

// Use both extrema to detect infinities of either sign. FMIN and FMAX
// also propagate a NaN. A disabled lane must therefore use a finite
// sentinel. Select it before the reductions even on irregular masks.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
fn extrema<T, C, M>(
    rows: &[[T; 8]],
    critics: &[[C; 8]],
    masks: &[[M; 8]],
    read: &impl Fn(&T, &C, &M) -> (f64, bool),
) -> Result<f64, Error> {
    use std::arch::aarch64::*;
    let mut low = [vdupq_n_f64(f64::MAX); 4];
    let mut high = [vdupq_n_f64(-f64::MAX); 4];
    for ((row, critic), mask) in rows.iter().zip(critics).zip(masks) {
        let pairs = row
            .as_chunks::<2>()
            .0
            .iter()
            .zip(critic.as_chunks::<2>().0)
            .zip(mask.as_chunks::<2>().0);
        for (((([x, y], [q, r]), [m, n]), lo), hi) in pairs.zip(&mut low).zip(&mut high) {
            let (a, active) = read(x, q, m);
            let (b, enabled) = read(y, r, n);
            let values = vcombine_f64(
                vdup_n_f64(std::hint::select_unpredictable(active, a, -f64::MAX)),
                vdup_n_f64(std::hint::select_unpredictable(enabled, b, -f64::MAX)),
            );
            *lo = vminq_f64(*lo, values);
            *hi = vmaxq_f64(*hi, values);
        }
    }
    let [a, b, c, d] = low;
    let minimum = vminvq_f64(vminq_f64(vminq_f64(a, b), vminq_f64(c, d)));
    let [a, b, c, d] = high;
    let maximum = vmaxvq_f64(vmaxq_f64(vmaxq_f64(a, b), vmaxq_f64(c, d)));
    if !minimum.is_finite() || !maximum.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(maximum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_maximum_checks_losers_and_reads_the_first_winning_payoff() {
        let read = |s: &f64, v: &f64, flag: &u8| (*s, *v, *flag != 0);
        for n in [1, 7, 8, 9, 16, 31, 64, 127, 512] {
            let mut scores = vec![0.; n];
            let mut critics = vec![1.; n];
            let mut mask = vec![0; n];
            assert_eq!(
                masked_argmax_by(&scores, &critics, &mask, read),
                Err(Error::NoDecision)
            );
            mask.fill(2);
            critics[0] = -0.;
            let (index, v) = masked_argmax_by(&scores, &critics, &mask, read).unwrap();
            assert_eq!((index, v.to_bits()), (0, (-0_f64).to_bits()));
            assert_eq!(
                masked_argmax_by(&scores, &critics[1..], &mask, read),
                Err(Error::Dimensions)
            );
            if n > 1 {
                for pos in [1, n - 1] {
                    scores[pos] = -1.;
                    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                        critics[pos] = invalid;
                        assert_eq!(
                            masked_argmax_by(&scores, &critics, &mask, read),
                            Err(Error::NonFinite)
                        );
                        mask[pos] = 0;
                        scores[pos] = invalid;
                        assert_eq!(
                            masked_argmax_by(&scores, &critics, &mask, read),
                            Ok((0, -0.))
                        );
                        mask[pos] = 1;
                        critics[pos] = 1.;
                        assert_eq!(
                            masked_argmax_by(&scores, &critics, &mask, read),
                            Err(Error::NonFinite)
                        );
                        scores[pos] = -1.;
                    }
                }
            }
        }
    }

    #[test]
    fn irregular_and_periodic_masks_have_the_same_contract() {
        let mut rng = crate::rng::Rng::new(63991);
        for width in [0, 1, 7, 8, 9, 16, 31, 64, 127, 512] {
            for pattern in 0..4 {
                let mask = (0..width)
                    .map(|i| match pattern {
                        0 => i % 5 != 3,
                        1 => rng.bernoulli(0.8),
                        2 => false,
                        _ => true,
                    })
                    .collect::<Vec<_>>();
                for peak in [0., -0., -f64::MAX, f64::MIN_POSITIVE, f64::MAX] {
                    let row = mask
                        .iter()
                        .enumerate()
                        .map(|(i, &on)| {
                            if !on {
                                f64::NAN
                            } else if i % 4 == 0 {
                                peak
                            } else {
                                -f64::MAX
                            }
                        })
                        .collect::<Vec<_>>();
                    let expected = row
                        .iter()
                        .copied()
                        .filter(|x| x.is_finite())
                        .reduce(|a, b| if b > a { b } else { a })
                        .ok_or(Error::NoDecision);
                    let read = |&x: &f64, &m: &bool| (x, m);
                    let actual = masked_maximum_by(&row, &mask, read);
                    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
                    if width > 0 && width % 8 == 0 {
                        let reference = portable(
                            row.as_chunks().0,
                            row.as_chunks().0,
                            mask.as_chunks().0,
                            &|x, _, m| read(x, m),
                        );
                        assert_eq!(reference, Ok(expected.unwrap_or(f64::NEG_INFINITY)));
                    }
                }
            }
        }
    }
}
