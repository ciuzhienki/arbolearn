//! One normalization for table rows, generated roots and recurrent edges.
//! All three accumulate in binary64 before casting to the search precision.
#![allow(clippy::manual_range_contains)]
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// Fixed tables and recurrent expansions use the same normalization. Scale subnormal weights and sums that could overflow.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(crate) fn prior_scale(peak: f64, actions: usize) -> f64 {
    if peak > 0.0 && (peak > f64::MAX / (2.0 * actions as f64) || peak < f64::MIN_POSITIVE) {
        peak
    } else {
        1.0
    }
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(crate) fn normalized_prior(w: f64, scale: f64, mass: f64, support: u32) -> f64 {
    if w < 0.0 {
        -1.0
    } else if mass > 0.0 {
        if scale == 1. {
            w / mass
        } else {
            w / scale / mass
        }
    } else {
        1.0 / (support as f64)
    }
}

// Validate the full row even when the caller will exclude some actions.
// Accumulate only legal weights in slot order. The sum usually proves
// the scale, including for masked rows. Exceptional rows need the peak.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn scan(
    priors: &[f64],
    start: usize,
    actions: usize,
    chance: bool,
) -> (bool, u32, f64, f64, usize) {
    let mut valid = true;
    let mut support = 0u32;
    let mut end = 0usize;
    let mut mass = 0.0_f64;
    for i in 0..actions {
        let w = priors[start + i];
        if w >= 0.0 {
            support += 1;
            end = i + 1;
            mass += w;
        } else {
            valid = valid && w == -1.0;
        }
    }
    valid = valid && (!chance || support == 0 || mass > 0.0);
    // A nonnegative sum bounds every addend. Even with upward rounding
    // over at most 2^31 additions, subnormals alone cannot reach twice
    // the width times MIN_POSITIVE. An infinite sum can be a finite row
    // that overflowed, so reject infinity only after checking the peak.
    let twice = 2.0 * actions as f64;
    let mut scale = 1.0_f64;
    if mass > 0.0 && (mass < f64::MIN_POSITIVE * twice || mass > f64::MAX / twice) {
        let mut peak = 0.0_f64;
        for i in 0..actions {
            peak = peak.max(priors[start + i]);
        }
        valid = valid && peak <= f64::MAX;
        scale = prior_scale(peak, actions);
    }
    if scale != 1.0 {
        mass = 0.0;
        for i in 0..actions {
            mass += priors[start + i].max(0.0) / scale;
        }
    }
    (valid, support, scale, mass, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_uses_the_same_scale_and_order_as_two_pass_normalization() {
        let tiny = f64::from_bits(1);
        for row in [
            [-1., -1., -1., -1.],
            [0., -1., -0., 0.],
            [1., tiny, -1., 2.],
            [tiny, -1., 2. * tiny, tiny],
            [f64::MIN_POSITIVE, tiny, -1., 0.],
            [f64::MAX, 1., f64::MAX, -1.],
            [f64::MAX / 8., f64::MAX / 16., -1., 0.],
            [1e200, 1e190, 1e190, 1e190],
        ] {
            let mut source = vec![f64::NAN, f64::INFINITY];
            source.extend(row);
            source.push(f64::NEG_INFINITY);
            let peak = row.into_iter().fold(0., f64::max);
            let expected = prior_scale(peak, row.len());
            let n = row.iter().filter(|&&x| x >= 0.).count() as u32;
            let sum: f64 = row.into_iter().map(|x| x.max(0.) / expected).sum();
            for chance in [false, true] {
                let (valid, support, scale, mass, end) = scan(&source, 2, row.len(), chance);
                assert_eq!(valid, !chance || n == 0 || peak > 0.);
                assert_eq!(support, n);
                assert_eq!(end, row.iter().rposition(|&w| w >= 0.).map_or(0, |i| i + 1));
                assert_eq!(scale, expected);
                assert_eq!(mass, sum);
                assert!(mass.is_finite());
                for x in row {
                    let old = if x < 0. {
                        -1.
                    } else if sum > 0. {
                        x / expected / sum
                    } else {
                        1. / f64::from(n)
                    };
                    assert_eq!(
                        normalized_prior(x, scale, mass, support).to_bits(),
                        old.to_bits()
                    );
                }
            }
        }
        for bad in [-2., -0.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(!scan(&[1., bad, 0.], 0, 3, false).0);
        }
    }
}
