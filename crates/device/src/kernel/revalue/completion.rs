//! Optional backups on incomplete nodes of a retained forest.

use super::*;
use crate::returns::pair::{Pair, exact, plus, scale};

// Zero-probability outcomes are legal slots with no contribution. Test the slots themselves because the covered mass can round to one.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn missing_outcome(slots: Layout, tree: &[u32], data: &[f64], node: usize) -> bool {
    let mut missing = false;
    for a in 0..slots.a {
        if edge(slots, tree, node, a) == 0 && weight(slots, data, node, a) > 0. {
            missing = true;
            break;
        }
    }
    missing
}

// Resolve one mixture per node so every payoff coordinate uses the
// actor's decision and the same trace. A reversed mixture multiplies
// the prediction by the small remaining mass directly.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn mixture(
    d: Dims,
    slots: Layout,
    tree: &[u32],
    frozen: &[f32],
    data: &[f64],
    node: usize,
    choice: prior::Choice,
    mode: u32,
    decay: f64,
) -> (bool, bool, bool, f64) {
    let mut complete = false;
    let mut keep = false;
    let mut reversed = false;
    let mut fraction = decay;
    if choice.mass > 0. {
        if tree[node + 3 * d.n] != 0 {
            fraction = 1.;
            if mode & 8u32 != 0 {
                complete = missing_outcome(slots, tree, data, node);
            }
        } else if mode & 80u32 != 0 {
            let mut count = 0u32;
            let mut seen = 0.;
            let mut missing = 0.;
            for a in 0..d.a {
                let visited = edge(slots, tree, node, a) != 0;
                if visited {
                    count += 1;
                }
                if mode & 64u32 != 0 {
                    let source = node + (1 + 3 * d.p) * d.n + a * d.edges;
                    let prior = original(d, data, frozen, source);
                    // Padding and zero-probability actions have no mass.
                    if prior > 0. {
                        if visited {
                            seen += prior;
                        } else {
                            missing += prior;
                        }
                    }
                }
            }
            if mode & 16u32 != 0 && count < (tree[node + 5 * d.n] & 0x3fff_ffffu32) {
                let actor = tree[node + 2 * d.n] as usize;
                let observed = prior::backup(slots, tree, data, node, actor, choice);
                keep = original(d, data, frozen, node + (1 + actor) * d.n) > observed;
            }
            if missing > 0. {
                let total = seen + missing;
                fraction = decay * (seen / total);
                if fraction > 0.5 {
                    reversed = true;
                    fraction = (missing + (1. - decay) * seen) / total;
                }
            }
        }
    }
    (keep, complete, reversed, fraction)
}

// Add changes from frozen one-step values at the full outcome probabilities. Include the transformed rewards and discounts of the original search. Keep the low word until all outcomes have been combined.
#[cfg_attr(feature = "cuda", cube)]
fn accumulate(
    d: Dims,
    slots: Layout,
    tree: &[u32],
    frozen: &[f32],
    data: &[f64],
    node: usize,
    p: usize,
    factor: f64,
) -> f64 {
    let base = scale(
        exact(original(d, data, frozen, node + (1 + p) * d.n)),
        factor,
    );
    let mut high = base.high;
    let mut low = base.low;
    for a in 0..d.a {
        let child = edge(slots, tree, node, a);
        if child != 0 {
            // Match the rounding in the reverse pass. A fresh edge
            // contributes exactly zero change at its parent.
            let initial = backup::fused(
                original(d, data, frozen, child),
                original(d, data, frozen, child + (1 + p) * d.n),
                original(d, data, frozen, child + (1 + d.p + p) * d.n),
            );
            let revised = data[payoff(slots, child, p)];
            if revised != initial {
                let w = weight(slots, data, node, a);
                let update = scale(exact(revised), factor);
                let remove = scale(exact(initial), -factor);
                let delta = plus(update, remove, false);
                let next = plus(Pair { high, low }, scale(delta, w), false);
                high = next.high;
                low = next.low;
            }
        }
    }
    let result = scale(Pair { high, low }, 1. / factor);
    result.high
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn corrected(
    d: Dims,
    slots: Layout,
    tree: &[u32],
    frozen: &[f32],
    data: &[f64],
    node: usize,
    p: usize,
) -> f64 {
    let value = accumulate(d, slots, tree, frozen, data, node, p, 1.);
    if value.abs() <= f64::MAX {
        value
    } else {
        accumulate(d, slots, tree, frozen, data, node, p, 0.25)
    }
}
