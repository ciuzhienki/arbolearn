//! Temporary weights for prior-weighted decisions. Only the normalized probabilities leave the search step.

#![allow(
    clippy::unnecessary_cast,
    reason = "only the f32 tree needs wider arithmetic for a tiny weight"
)]

use super::*;

const SINGLE: bool = Real::MANTISSA_DIGITS == f32::MANTISSA_DIGITS;
const TAIL_CUTOFF: Real = -208.0;

// A normalized prior is at most one. The best supported score contributes at least 2^-149, so gaps below -208 cannot survive normalization. Keep a recoverable negative gap in the weight slot itself. A rounded product could break a tie even after rescaling.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(in super::super) fn product(prior: Real, gap: Real, exponential: Real) -> Real {
    let weight = prior * exponential;
    if SINGLE && weight < Real::MIN_POSITIVE && gap > TAIL_CUTOFF {
        // Keep zero support out of the signed representation. A fused
        // subtract may also leave a small positive gap at a tied peak.
        if prior > 0. && gap < 0. { gap } else { prior }
    } else {
        weight
    }
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(in super::super) fn weight(prior: Real, gap: Real) -> Real {
    product(prior, gap, gap.exp())
}

// A negative entry holds a gap, including a gap whose exponential rounded to zero.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(in super::super) fn mixed(least: Real) -> bool {
    SINGLE && least < 0.
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(in super::super) fn restore(prior: Real, entry: Real) -> f64 {
    if mixed(entry) {
        (prior as f64) * (entry as f64).exp()
    } else {
        entry as f64
    }
}

#[cfg(feature = "cuda")]
#[cube]
#[inline]
pub(in super::super) fn probability(prior: Real, entry: Real, mass: Real, tail: f64) -> Real {
    if SINGLE && tail > 0. {
        (restore(prior, entry) / (mass as f64 + tail)) as Real
    } else if mass > 0. {
        entry / mass
    } else {
        entry
    }
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn pair(left: Real, right: Real, first: Real, second: Real) -> (Real, Real) {
    if mixed(first.min(second)) {
        let a = restore(left, first);
        let b = restore(right, second);
        let sum = a + b;
        ((a / sum) as Real, (b / sum) as Real)
    } else {
        let sum = first + second;
        if sum > 0. {
            (first / sum, second / sum)
        } else {
            (first, second)
        }
    }
}

// Replay only marked rows. Keep the ordinary f32 sum in slot order. Resolve the small terms in f64 before rounding their probabilities. A single gap needs just one exponential.
#[cfg_attr(feature = "cuda", cube)]
#[cold]
pub(in super::super) fn normalize(
    weights: &mut [Real],
    start: usize,
    stride: usize,
    len: usize,
    priors: &[Real],
    first: usize,
    step: usize,
    uniform: bool,
) {
    let mut mass = zero();
    let mut tail = 0.0_f64;
    let mut count = 0u32;
    for i in 0..len {
        let entry = weights[start + i * stride];
        if mixed(entry) {
            let prior = if uniform {
                one()
            } else {
                priors[first + i * step]
            };
            tail += restore(prior, entry);
            count += 1;
        } else {
            mass += entry;
        }
    }
    let sum = mass as f64 + tail;
    for i in 0..len {
        let pos = start + i * stride;
        let entry = weights[pos];
        let numerator = if !mixed(entry) {
            entry as f64
        } else if count == 1 {
            tail
        } else {
            let prior = if uniform {
                one()
            } else {
                priors[first + i * step]
            };
            restore(prior, entry)
        };
        weights[pos] = (numerator / sum) as Real;
    }
}
