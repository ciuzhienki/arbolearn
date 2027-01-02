//! Classification of a shared prediction is independent of runtime lambda.

use super::super::columns::NEAR_PREDICTION;
use std::hint::select_unpredictable as choose;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::returns) enum Shape {
    Zero,
    Product(f64),
    General,
}

impl Shape {
    // For c in [1/2, 1], the last possible bit of c V is at
    // floor(log2 |V|) - 105. Keep it in binary64 range (>= -1074).
    const MIN: f64 = f64::from_bits(54 << 52);

    pub(super) fn detect(
        values: &[f64],
        discounts: &[f64],
        weights: &[f64],
    ) -> (Self, Option<f64>) {
        // V-trace and TD(lambda) store only continuation flags. Combine
        // the checks as independent boolean reductions so the compiler
        // can vectorize them without a serial floating-point minimum.
        let first = weights.first().copied().unwrap_or_default();
        let mut same = first > 0.;
        let mut unit = true;
        let mut zero = true;
        let mut safe = true;
        for (&v, &w) in values.iter().zip(weights) {
            let live = (v != 0.) & (w != 0.);
            same &= w == first;
            unit &= !live | (w == 1.);
            zero &= v == 0.;
            safe &= !live | (v.abs() >= Self::MIN);
        }
        let shape = if zero {
            Self::Zero
        } else if safe && unit {
            Self::Product(1.)
        } else if safe && same && first >= 0.5 {
            // A single live prediction establishes the exact minimum.
            let live = values
                .iter()
                .zip(discounts)
                .any(|(&v, &d)| (v != 0.) & (d != 0.));
            Self::Product(if live { first } else { 1. })
        } else {
            Self::mixed(values, discounts, weights)
        };
        (shape, same.then_some(first))
    }

    // A zero discount can hide a tiny prediction or a low weight.
    fn mixed(values: &[f64], discounts: &[f64], weights: &[f64]) -> Self {
        let mut minimum = 1f64;
        for ((&v, &d), &w) in values.iter().zip(discounts).zip(weights) {
            if (v != 0.) & (d != 0.) & (w != 0.) {
                if (w < 0.5) | (v.abs() < Self::MIN) {
                    return Self::General;
                }
                minimum = minimum.min(w);
            }
        }
        Self::Product(minimum)
    }

    // Compare the same rounded product as the scan, including at 1/2.
    pub(super) fn at(self, lambda: f64) -> Self {
        match self {
            Self::Product(minimum) if lambda * minimum < 0.5 => Self::General,
            shape => shape,
        }
    }
}

#[inline(always)]
pub(super) fn zero(r: f64, d: f64, v: f64, c: f64, later: f64) -> f64 {
    // Preserve the sign of the centered continuation at -0.
    (d * c).mul_add(later - v, d.mul_add(v, r))
}

#[inline(always)]
pub(super) fn product(r: f64, d: f64, v: f64, c: f64, later: f64) -> f64 {
    // Sterbenz: 1 - c and V - round(c V) are exact. Since the
    // product residual fits, normalization gives the high and low
    // words of (1 - c) V directly. A cut uses only V.
    let keep = 1. - c;
    let high = keep * v;
    let low = keep.mul_add(v, -high);
    let delta = later - v;
    let near = delta.abs() <= (NEAR_PREDICTION * v).abs();
    let rounded = d.mul_add(choose(near, v, high), r);
    // An exact residual takes the same single FMA as pair::prepend.
    let refine = !near & (c != 0.) & (low != 0.) & (rounded.abs() < r.abs());

    let p = d * high;
    let error = d.mul_add(low, d.mul_add(high, -p));
    let sum = r + p;
    // Only use FastTwoSum when the reward shrinks. Then |p| <= 2|r|.
    // For |p| > |r| the subtraction is exact by Sterbenz as well.
    let rest = p - (sum - r);
    let corrected = sum + (rest + error);
    let start = choose(refine, corrected, rounded);
    (d * c).mul_add(choose(near, delta, later), start)
}
