//! Expectations shared by live stochastic search and frozen tree reads.
//! Single precision trees supply f32 observations and use f64 arithmetic
//! for the ordered dot product, just like their frozen counterparts.

use super::{Dims, Real};
use crate::kernel::{
    backup, precise, rank,
    revalue::layout::{Layout, columns, edge, interior, payoff, weights_start},
};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

#[cfg_attr(feature = "cuda", cube)]
fn weight(d: Layout, data: &[Real], node: usize, a: usize) -> f64 {
    data[weights_start(d, node) + a * d.stride] as f64
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn chance(d: Dims, tree: &[u32], data: &[Real], node: usize, p: usize) -> (Real, Real) {
    let slots = interior(d, node, false);
    let mut mass = 0.0_f64;
    let mut visits = 0u32;
    for a in 0..d.a {
        let child = edge(slots, tree, node, a);
        if child != 0 {
            visits += tree[child + 4 * d.n];
            mass += weight(slots, data, node, a);
        }
    }
    let initial = data[node + (1 + p) * d.n] as f64;
    let mut result = initial;
    let mut mean = initial;
    if mass > 0. && visits > 0 {
        mean = expected(slots, tree, data, node, p, mass, false);
        result = with_prediction(initial, mean, visits);
    }
    (result as Real, mean as Real)
}

// One visit belongs to the prediction in both live and replayed
// estimates. Use the same rounding even when the terms nearly cancel.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn with_prediction(initial: f64, mean: f64, visits: u32) -> f64 {
    let mut result = initial;
    if visits != 0 && mean != initial {
        let n = visits as f64;
        let sum = backup::fused(mean, n, initial);
        result = if sum.abs() <= f64::MAX {
            sum / (1. + n)
        } else if (initial < 0.) == (mean < 0.) {
            mean + (initial - mean) / (1. + n)
        } else {
            mean * (n / (n + 1.)) + initial / (n + 1.)
        };
    }
    result
}

// Interior visit weights are already present under each linked
// child. Preserve the column layout for published decision reports.
#[cfg_attr(feature = "cuda", cube)]
fn supported(
    d: Layout,
    tree: &[u32],
    data: &[Real],
    node: usize,
    a: usize,
    child: usize,
    counted: bool,
) -> f64 {
    if counted && !d.columns {
        tree[child + 4 * d.n] as f64
    } else {
        weight(d, data, node, a)
    }
}

// A decision report includes unvisited priors and completed action
// values. Its distribution has already been normalized by selection.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn improved(d: Dims, row: usize, out: &[u32], scores: &[Real], player: usize) -> Real {
    let report = columns(d.b, d.a, d.p, true);
    let result = expected(report, out, scores, row, player, 1., false);
    let limit = Real::MAX as f64;
    result.clamp(-limit, limit) as Real
}

// Recover a decision from the stored evidence. A visit rule still
// has integer weights here. All other rules use the published policy.
#[cfg_attr(feature = "cuda", cube)]
#[inline(never)]
fn exact(
    d: Layout,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    mass: f64,
    counted: bool,
) -> f64 {
    let mut positive = precise::zero();
    let mut negative = precise::zero();
    let mut bit = 0u32;
    while bit < precise::END {
        let mut total = 0i64;
        // Start with a runtime scalar so CubeCL can update it in the loop.
        let mut next = 0xffff_ffffu32;
        for a in 0..d.a {
            let child = edge(d, tree, node, a);
            if child != 0 {
                let raw = supported(d, tree, data, node, a, child, counted);
                let factor = if counted { raw } else { raw / mass };
                let (digit, slot) = precise::term(factor, data[payoff(d, child, p)] as f64, bit);
                total += digit;
                next = next.min(slot);
            }
        }
        precise::push(&mut positive, total, bit, next);
        precise::push(&mut negative, -total, bit, next);
        bit = next;
    }
    if counted {
        precise::ratio(positive, negative, mass as u64)
    } else {
        precise::dot(positive, negative)
    }
}

// Preserve the first supported zero and exact constants. A cancellation
// error can change which move wins when this value reaches its parent.
#[cfg_attr(feature = "cuda", cube)]
#[inline(always)]
pub(super) fn expected(
    d: Layout,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    mass: f64,
    counted: bool,
) -> f64 {
    // Condition both distributions on the covered mass. A chance
    // branch always carries a probability, even under a visit rule.
    let mut value = 0.0_f64;
    {
        let mut first = 0.0_f64;
        let mut seen = false;
        let mut same = true;
        let mut magnitude = 0.0_f64;
        for a in 0..d.a {
            let child = edge(d, tree, node, a);
            if child != 0 {
                let w = supported(d, tree, data, node, a, child, counted) / mass;
                if w > 0. {
                    let x = data[payoff(d, child, p)] as f64;
                    if !seen {
                        first = x;
                        seen = true;
                    }
                    same = same && x == first;
                    // Publish the same rounded products that the scalar
                    // policy mean sums. Otherwise NVRTC can contract the
                    // product into the sum and change a later ranking.
                    // The constant case restores the first zero's sign.
                    let term = backup::fused(w, x, 0.);
                    value += term;
                    magnitude += term.abs();
                }
            }
        }
        let finite = value.abs() <= f64::MAX;
        if same {
            value = first;
        } else if !finite
            || rank::tiny(value.abs())
            || rank::extreme(magnitude)
            || value.abs() <= magnitude * ((d.a as f64 + 8.) * f64::EPSILON)
        {
            value = exact(d, tree, data, node, p, mass, counted);
        }
    }
    // Rounded unit mass can overflow a finite convex combination.
    if value.abs() > f64::MAX {
        value = rescale(d, tree, data, node, p, mass, counted);
    }
    value
}

// Keep the overflow recovery out of the branch specialized for
// ordinary tree links or a one-step decision report.
#[cfg_attr(feature = "cuda", cube)]
#[inline(never)]
fn rescale(
    d: Layout,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    mass: f64,
    counted: bool,
) -> f64 {
    let mut mean = 0.0_f64;
    let mut total = 0.0_f64;
    for a in 0..d.a {
        let child = edge(d, tree, node, a);
        if child != 0 {
            let w = supported(d, tree, data, node, a, child, counted) / mass;
            if w > 0. {
                let x = data[payoff(d, child, p)] as f64;
                let f = total.min(w) / (total + w);
                let bigger = if w > total { x } else { mean };
                let smaller = if w > total { mean } else { x };
                mean = if (bigger < 0.) == (smaller < 0.) {
                    bigger + (smaller - bigger) * f
                } else {
                    bigger * (1. - f) + smaller * f
                };
                total += w;
            }
        }
    }
    mean
}

#[test]
fn extreme_weighted_payoffs_retain_the_last_bit_in_a_report() {
    let d = columns(1, 2, 1, true);
    let mut data = [0.; 11];
    let start = weights_start(d, 0);
    for counted in [false, true] {
        let mass = if counted { 4. } else { 1. };
        data[start] = (0.75 * mass) as Real;
        data[start + 1] = (0.25 * mass) as Real;
        for a in [Real::MAX, -Real::MAX] {
            data[payoff(d, edge(d, &[], 0, 0), 0)] = a;
            data[payoff(d, edge(d, &[], 0, 1), 0)] = -a;
            assert_eq!(expected(d, &[], &data, 0, 0, mass, counted), a as f64 / 2.);
        }
    }
}
