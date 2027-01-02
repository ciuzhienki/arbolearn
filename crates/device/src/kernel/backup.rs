//! Weighted state values and reverse traversal.
use super::*;
use crate::returns::pair::{Pair, exact, plus, prepend, scale};

// CUDA can fuse a product with the following sum. Request one rounding on both backends. The CubeCL intrinsic has no host implementation, so scalar search uses the native operation.
#[inline]
pub(crate) fn fused(a: Real, b: Real, c: Real) -> Real {
    a.mul_add(b, c)
}

#[cfg(feature = "cuda")]
pub(crate) mod fused {
    pub(crate) use cubecl::prelude::fma::expand;
}

// As in Lambda::edge, form the residual before applying the discount.
// When the reward cancels the prediction, even rounding 1 - lambda can
// break a tie on the first visit. Retain the low words until the sum.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
#[allow(
    clippy::unnecessary_cast,
    reason = "the single precision tree widens the residual before cancellation"
)]
fn lambda_reward(reward: Real, discount: Real, value: Real, lambda: Real) -> Real {
    let result = fused(discount, (1.0 - lambda) * value, reward);
    if lambda > 0.0 && (result.abs() < reward.abs() || result.abs() > Real::MAX) {
        let v = exact(value as f64);
        let residual = plus(v, scale(v, -(lambda as f64)), false);
        let corrected = prepend(reward as f64, discount as f64, residual, true);
        corrected.high as Real
    } else {
        result
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn restore(value: Real, lifted: bool) -> Real {
    if lifted {
        value / lift()
    } else {
        let limit = Real::MAX * 0.25;
        value.clamp(-limit, limit) * 4.0
    }
}

// Keep negative padding. For uniform priors the common weight cancels when normalizing both the weighted mean and the softmax.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn reference(prior: Real, uniform: bool) -> Real {
    if uniform && prior >= 0. { one() } else { prior }
}

// One child has unit conditional mass. Form the numerator before division
// so rounding n / (1 + n) cannot reverse the sign near cancellation.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
#[allow(
    clippy::unnecessary_cast,
    reason = "the single precision tree widens its operands before the fused sum"
)]
pub(super) fn single_child(initial: Real, q: Real, visits: u32) -> Real {
    // Halving the sum is exact for normal results. A sum small enough
    // to give a subnormal midpoint is itself exactly representable.
    let sum = initial + q;
    if visits == 1 && initial != q && sum.abs() <= Real::MAX {
        sum * 0.5
    } else {
        expectation::with_prediction(initial as f64, q as f64, visits) as Real
    }
}

// A rounded n / (n + 1) can turn a tie into a positive or negative
// first-play value. On cancellation, accumulate before dividing. For
// priors the numerator is sum(w * (initial + n * Q)). For counts it is
// initial + sum(visits * Q). Keep the low word across opposing terms.
#[cfg_attr(feature = "cuda", cube)]
#[allow(
    clippy::unnecessary_cast,
    reason = "the single precision tree widens the products and sums"
)]
fn recover(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    visits: u32,
    peak: Real,
    mass: Real,
    weighted: bool,
    uniform: bool,
) -> Real {
    // Two factors below 2^31 cover the visit count and the sum of
    // uniform weights. Work in units of the covered prior mass if it
    // could underflow when multiplied by a small return.
    let factor = lift() as f64;
    let unit = if peak as f64 > f64::MAX / factor {
        1.0 / factor
    } else if tiny(peak) {
        factor
    } else {
        1.0_f64
    };
    let divisor = if (mass as f64) < 1.0 / factor {
        mass as f64
    } else {
        1.0_f64
    };
    let initial = (data[node + (1 + p) * d.n] as f64) * unit;
    let mut high = if weighted { 0.0_f64 } else { initial };
    let mut low = 0.0_f64;
    let offset = if weighted { initial } else { 0.0_f64 };
    let mut total = if weighted { 0.0_f64 } else { 1.0_f64 };
    for a in 0..action_span(d, tree, node) {
        let child = link(d, tree, node, a);
        if child != 0 && tree[child + 4 * d.n] > 0 {
            let count = if weighted {
                visits
            } else {
                tree[child + 4 * d.n]
            };
            let q = (data[child + (1 + 2 * d.p + p) * d.n] as f64) * unit;
            let mut w = 1.0_f64;
            if weighted {
                w = (reference(prob(d, data, node, a), uniform) as f64) / divisor;
                total += w;
            }
            let value = plus(exact(offset), scale(exact(q), count as f64), false);
            let next = plus(Pair { high, low }, scale(value, w), false);
            high = next.high;
            low = next.low;
        }
    }
    (high / (total * (1.0 + visits as f64)) / unit) as Real
}

// Preserve action order and skip links without a completed visit. PUCT
// needs both the covered prior mass and a mean weighted by visit counts.
#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(super) struct Children {
    peak: Real,
    mass: Real,
    pub(super) total: u32,
    visited: u32,
    last_q: Real,
}

#[cfg_attr(feature = "cuda", cube)]
#[inline(always)]
pub(super) fn empty(initial: Real) -> Children {
    Children {
        peak: initial.abs(),
        mass: zero(),
        total: 0u32,
        visited: 0u32,
        last_q: zero(),
    }
}

// Retain one set of sufficient statistics in slot order. Both strided
// and short rows use the same completion, including cancellation repair.
#[cfg_attr(feature = "cuda", cube)]
#[inline(always)]
pub(super) fn include(seen: &mut Children, count: u32, q: Real, prior: Real) {
    seen.peak = seen.peak.max(q.abs());
    seen.mass += prior;
    seen.total += count;
    seen.visited += 1u32;
    seen.last_q = q;
}

#[cfg_attr(feature = "cuda", cube)]
#[inline(always)]
fn children(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    priors: bool,
    uniform: bool,
) -> Children {
    let initial = data[node + (1 + p) * d.n];
    let mut seen = empty(initial);
    let span = action_span(d, tree, node);
    for a in 0..span {
        let child = link(d, tree, node, a);
        if child != 0 {
            let visits = tree[child + 4 * d.n];
            if visits > 0 {
                let q = data[child + (1 + 2 * d.p + p) * d.n];
                let prior = if priors {
                    reference(prob(d, data, node, a), uniform)
                } else {
                    zero()
                };
                include(&mut seen, visits, q, prior);
            }
        }
    }
    seen
}

// Blend one evaluation with outgoing visits. A completed Q weights visited moves by prior. A decision value uses counts. The final report needs both and shares the two passes.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn means(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    weighted: bool,
    both: bool,
    uniform: bool,
) -> (Real, Real) {
    let seen = children(d, tree, data, node, p, weighted, uniform);
    blend(d, tree, data, node, p, weighted, both, uniform, seen)
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn first_play(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    scale: Real,
    fpu: Real,
) -> Real {
    let seen = children(d, tree, data, node, p, true, false);
    let (value, _) = blend(d, tree, data, node, p, false, false, false, seen);
    first_value(value, scale, fpu, seen)
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn first_value(value: Real, scale: Real, fpu: Real, seen: Children) -> Real {
    value * scale - (fpu * scale) * seen.mass.sqrt()
}

#[path = "backup/completion.rs"]
mod completion;
use completion::blend;
pub(super) use completion::cached;

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn mixed(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    weighted: bool,
) -> Real {
    let (value, _) = means(d, tree, data, node, p, weighted, false, false);
    value
}

// Only a fresh prediction changes the statistics. Every interior decision on the next descent sees the same scale. The first output value has no reader until `policy::finish` has chosen the action.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn refresh_scale(d: Dims, row: usize, scores: &mut [Real]) {
    let count = scores[row + 2 * d.b].max(1.0);
    let sigma = (scores[row + d.b] / (2.0 * count)).sqrt();
    scores[row + (3 + 2 * d.a) * d.b] = sigma.max(1.0e-8 * scores[row]);
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn record_error(d: Dims, row: usize, scores: &mut [Real], estimate: Real, observed: Real) {
    let mut units = scores[row];
    let mut total = scores[row + d.b];
    if units == 1.0 && (observed - estimate).abs() > LARGE {
        units = RESCALE;
        total = total * units * units;
        scores[row] = units;
    }
    let diff = observed * units - estimate * units;
    scores[row + d.b] = total + diff * diff;
    scores[row + 2 * d.b] += 1.0;
    refresh_scale(d, row, scores);
}

// A prediction error belongs to the nearest decision, across any intervening chance transitions. Only a fresh prediction with legal moves contributes.
#[cfg_attr(feature = "cuda", cube)]
fn observe(d: Dims, row: usize, tree: &[u32], data: &[Real], scores: &mut [Real], leaf: usize) {
    let mut node = leaf;
    let mut parent = tree[node + d.n] as usize;
    while parent != row && tree[parent + 3 * d.n] != 0 {
        node = parent;
        parent = tree[node + d.n] as usize;
    }
    if tree[parent + 3 * d.n] == 0 {
        let p = tree[parent + 2 * d.n] as usize;
        let mut observed = data[leaf + (1 + p) * d.n];
        node = leaf;
        while node != parent {
            observed = fused(data[node], observed, data[node + (1 + d.p + p) * d.n]);
            node = tree[node + d.n] as usize;
        }
        let estimate = data[parent + (1 + p) * d.n];
        record_error(d, row, scores, estimate, observed);
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn backup(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    leaf: usize,
    fresh: bool,
) {
    let mut observe_player = d.p;
    if fresh && tree[leaf + 5 * d.n] != 0 {
        // A root with one visit needs the full child prediction even when another root raises the depth of the block.
        let lambda = reals[2];
        if lambda < 1.0
            && d.depth > 1
            && params[HEADER + row + d.b] > 1
            && tree[leaf + 3 * d.n] == 0
        {
            let discount = data[leaf];
            for p in 0..d.p {
                let pos = leaf + (1 + d.p + p) * d.n;
                let v = data[leaf + (1 + p) * d.n];
                let r = lambda_reward(data[pos], discount, v, lambda);
                data[pos] = if r.abs() <= Real::MAX {
                    r
                } else {
                    out[row + d.b] = 1;
                    zero()
                };
            }
            data[leaf] = discount * lambda;
        }
        if d.standard {
            if d.stochastic {
                // Chance expectations can replace a sample during the ascent.
                observe(d, row, &*tree, &*data, scores, leaf);
            } else {
                // For a deterministic edge the observation is exactly the first backed-up sample, including the lambda correction.
                let parent = tree[leaf + d.n] as usize;
                observe_player = tree[parent + 2 * d.n] as usize;
            }
        }
    }
    for p in 0..d.p {
        let mut node = leaf;
        let mut value = data[node + (1 + p) * d.n];
        while node != row {
            let parent = tree[node + d.n] as usize;
            if p == 0 {
                tree[node + 4 * d.n] += 1;
            }
            let count = tree[node + 4 * d.n];
            let sample = fused(data[node], value, data[node + (1 + d.p + p) * d.n]);
            // Do not feed non-finite coordinates to a chance expectation or another ancestor. This row will stop after the backup.
            let sample = if sample.abs() <= Real::MAX {
                sample
            } else {
                out[row + d.b] = 1;
                zero()
            };
            let pos = node + (1 + 2 * d.p + p) * d.n;
            if d.stochastic {
                // Discovering a rare outcome revises the entire chance estimate, including visits already propagated above that node.
                data[pos] = sample;
                if parent != row {
                    value = if tree[parent + 3 * d.n] != 0 {
                        let (live, _) = expectation::chance(d, &*tree, &*data, parent, p);
                        live
                    } else {
                        mixed(d, &*tree, &*data, parent, p, false)
                    };
                }
            } else {
                // A first visit already has its exact mean. At depth one every revisit observes that same edge. Halving the sample first could flush a subnormal return.
                if count == 1 || d.depth == 1 {
                    if p == observe_player && node == leaf {
                        let estimate = data[parent + (1 + p) * d.n];
                        record_error(d, row, scores, estimate, sample);
                    }
                    data[pos] = sample;
                } else {
                    update_mean(d, pos, count, sample, data);
                }
                value = sample;
            }
            node = parent;
        }
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn online(old: Real, sample: Real, n: Real) -> Real {
    // Halving protects opposite extremes but can erase the entire correction for a tiny return.
    if tiny(old.abs().max(sample.abs())) {
        let scaled = old * lift();
        (scaled + (sample * lift() - scaled) / n) / lift()
    } else {
        let delta = 0.5 * sample - 0.5 * old;
        old + (delta / n) * 2.0
    }
}

#[cfg(test)]
#[path = "_tests/completion.rs"]
mod tests;
