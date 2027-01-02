//! One normalization for table rows, generated roots, and recurrent edges. All three accumulate in binary64 before casting to the search precision.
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
// Sum in slot order during validation. Discard the provisional sum if it could overflow or if all positive weights are subnormal. In these cases scaling each term before adding preserves the original rounding order.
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
    let mut peak = 0.0_f64;
    let mut mass = 0.0_f64;
    for i in 0..actions {
        let w = priors[start + i];
        valid = valid && (w == -1.0 || (w >= 0.0 && w <= f64::MAX));
        if w >= 0.0 {
            support += 1;
            end = i + 1;
            peak = peak.max(w);
            mass += w;
        }
    }
    valid = valid && (!chance || support == 0 || peak > 0.0);
    let scale = prior_scale(peak, actions);
    if scale != 1.0 {
        mass = 0.0;
        for i in 0..actions {
            mass += priors[start + i].max(0.0) / scale;
        }
    }
    (valid, support, scale, mass, end)
}
