//! Back up a retained model tree in reverse allocation order. Each node was created after its parent.

use super::*;

// Use the plan precision. A CUDA placeholder for an absent plane can
// still have storage and must never select the single-precision layout.
// All policy and return arithmetic is in double precision. For single
// trees widen frozen inputs at the point of use, keeping only a compact
// workspace for Q and a temporary policy per lane.
#[cfg_attr(feature = "cuda", cube)]
fn original(d: Dims, data: &[f64], frozen: &[f32], i: usize) -> f64 {
    if !d.single { data[i] } else { frozen[i] as f64 }
}

mod completion;
pub(super) mod layout;
use super::expectation::expected;
use layout::{Layout, branches, edge, payoff, weight, weights_start};

// Plan construction checks a larger allocation with the same dimensions.
pub(crate) fn scratch_len(params: &[u32]) -> usize {
    let d = dims(params);
    d.p * d.n + d.a * d.b
}

// For a wide elite rank, find its exact score in at most 64 bit tests. Count ties by value so signed zeros split mass evenly.
#[cfg_attr(feature = "cuda", cube)]
fn radix(d: Layout, tree: &[u32], data: &[f64], node: usize, actor: usize, k: u32) -> (f64, f64) {
    let mut prefix = 0u64;
    for bit in 0..64u32 {
        let trial = prefix | (1u64 << (63u64 - bit as u64));
        let mut above = 0u32;
        for a in 0..d.a {
            let child = edge(d, tree, node, a);
            if child != 0 && rank::key(data[payoff(d, child, actor)]) >= trial {
                above += 1;
            }
        }
        if above >= k {
            prefix = trial;
        }
    }
    let threshold = rank::score(prefix);
    let mut remaining = k;
    let mut tied = 0u32;
    for a in 0..d.a {
        let child = edge(d, tree, node, a);
        if child != 0 {
            let x = data[payoff(d, child, actor)];
            if x > threshold {
                remaining -= 1;
            }
            if x == threshold {
                tied += 1;
            }
        }
    }
    (threshold, remaining as f64 / tied as f64)
}

#[cfg_attr(feature = "cuda", cube)]
fn cutoff(
    d: Layout,
    tree: &[u32],
    data: &[f64],
    node: usize,
    actor: usize,
    best: f64,
    ties: u32,
    k: u32,
) -> (f64, f64) {
    let mut remaining = k;
    let mut tied = ties;
    let mut threshold = best;
    while remaining > tied && tied > 0 {
        remaining -= tied;
        let mut peak = policy::lowest();
        let mut count = 0u32;
        for a in 0..d.a {
            let child = edge(d, tree, node, a);
            if child != 0 {
                let x = data[payoff(d, child, actor)];
                if x < threshold && x >= peak {
                    count = if x == peak { count + 1 } else { 1u32 };
                    peak = x;
                }
            }
        }
        tied = count;
        threshold = peak;
    }
    (threshold, remaining as f64 / tied as f64)
}

#[cfg_attr(feature = "cuda", cube)]
fn decision_actor(d: Layout, tree: &[u32], node: usize) -> usize {
    if d.columns {
        tree[node + (3 + d.a) * d.edges] as usize
    } else {
        tree[node + 2 * d.n] as usize
    }
}

// A negative mass signals a rule with insufficient support. A zero mass leaves the boundary prediction intact.
#[cfg_attr(feature = "cuda", cube)]
fn weights(
    d: Layout,
    tree: &[u32],
    data: &mut [f64],
    node: usize,
    mode: u32,
    parameter: f64,
    k: u32,
    publish: bool,
) -> (f64, usize) {
    let chance = !d.columns && tree[node + 3 * d.n] != 0;
    let actor = decision_actor(d, tree, node);
    let mut n = 0u32;
    let mut best = policy::lowest();
    let mut ties = 0u32;
    let mut mass = 0.0_f64;
    let mut winner = 0usize;
    let start = weights_start(d, node);
    for a in 0..d.a {
        let child = edge(d, tree, node, a);
        if child != 0 {
            n += 1;
            if chance {
                mass += weight(d, &*data, node, a);
            } else if mode == 0 {
                let count = if d.columns {
                    tree[node + (3 + a) * d.edges] as f64
                } else {
                    tree[child + 4 * d.n] as f64
                };
                if !publish && !d.columns {
                    // A non-root node with any child spent one visit
                    // on its own prediction and all others on children.
                    // A horizon leaf has no links and keeps zero mass.
                    mass = (tree[node + 4 * d.n] - 1u32) as f64;
                    if count == mass {
                        winner = child;
                    }
                    break;
                }
                data[start + a * d.stride] = count;
                mass += count;
            } else {
                let x = data[payoff(d, child, actor)];
                if x >= best {
                    ties = if x == best { ties + 1 } else { 1u32 };
                    best = x;
                    if ties == 1 {
                        winner = child;
                    }
                }
            }
        }
    }
    // An interior decision need not publish probabilities. A unique
    // supported child, the first maximum under Argmax, or an unshared
    // greedy maximum lets every player take exactly the same child.
    let mut point = 0usize;
    if !publish
        && !chance
        && (mode != 3 || k > 0)
        && (n == 1
            || mode == 4
            || (ties == 1 && ((mode == 1 && parameter == 0.) || (mode == 3 && k == 1))))
    {
        point = winner;
    }
    if !chance && n > 0 && mode != 0 {
        if mode == 3 && k > n {
            mass = -1.;
            point = 0;
        } else if point != 0 {
            mass = 1.;
        } else {
            let mut floor = best;
            let mut share = 1.0_f64;
            if mode == 3 {
                if k == n {
                    floor = policy::lowest();
                } else if k > ties + 64 {
                    let (threshold, fraction) = radix(d, tree, &*data, node, actor, k);
                    floor = threshold;
                    share = fraction;
                } else {
                    let (threshold, fraction) = cutoff(d, tree, &*data, node, actor, best, ties, k);
                    floor = threshold;
                    share = fraction;
                }
            }
            for a in 0..d.a {
                let child = edge(d, tree, node, a);
                if child != 0 {
                    let x = data[payoff(d, child, actor)];
                    let w = if mode == 4 {
                        if x == best && mass == 0. { 1. } else { 0. }
                    } else if mode == 1 {
                        let bonus = if x == best {
                            (1. - parameter) / ties as f64
                        } else {
                            0.
                        };
                        parameter / n as f64 + bonus
                    } else if mode == 2 {
                        rank::boltzmann(x, best, parameter)
                    } else if x > floor {
                        1.
                    } else if x == floor {
                        share
                    } else {
                        0.
                    };
                    // Only visited entries contribute to the policy.
                    data[start + a * d.stride] = w;
                    mass += w;
                }
            }
            // Match the denominators used by Rule::write_branches even if the fractional weights round slightly high or low.
            if mode == 1 {
                mass = 1.;
            } else if mode == 3 {
                mass = k as f64;
            }
        }
    }
    (mass, point)
}

pub(crate) fn actors<'a>(params: &[u32], tree: &'a [u32]) -> &'a [u32] {
    let d = dims(params);
    &tree[2 * d.n..2 * d.n + d.b]
}

#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(crate) struct Settings {
    mode: u32,
    parameter: f64,
    k: u32,
    trace_decay: f64,
    prior_limit: f64,
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn settings(
    mode: u32,
    parameter: f64,
    k: u32,
    trace_decay: f64,
    prior_limit: f64,
) -> Settings {
    Settings {
        mode,
        parameter,
        k,
        trace_decay,
        prior_limit,
    }
}

// Compute depths with one forward pass over allocation order. The
// reverse pass consumes each depth before replacing it with the new
// first payoff. No extra device buffers or parent-chain walks.
#[cfg_attr(feature = "cuda", cube)]
fn depths(d: Dims, slots: Layout, lane: usize, nodes: usize, tree: &[u32], data: &mut [f64]) {
    for i in 0..nodes {
        let node = node_at(d, tree, lane, i + 1);
        let parent = tree[node + d.n] as usize;
        let h = if parent == lane {
            0.0_f64
        } else {
            data[payoff(slots, parent, 0)]
        };
        data[payoff(slots, node, 0)] = h + 1.;
    }
}

// Search failures take priority over missing root support. Reserve MAX and
// MAX - 1 for search and keep later numerical failures in the projection
// phase for both a single snapshot and a complete set of labels.
#[cfg(feature = "cuda")]
#[cube]
pub(crate) fn projection_status(eligible: u32, code: u32) -> u32 {
    if code == 3 {
        // The query lacks a Q or the visited support has zero prior mass.
        u32::MAX - 3
    } else if code == 1 {
        u32::MAX - 2
    } else if code != 0 {
        u32::MAX - 4
    } else {
        eligible
    }
}

mod pass;
mod prior;
#[cfg(any(test, feature = "cuda"))]
pub(crate) use pass::reported;
#[cfg(feature = "cuda")]
pub(crate) use pass::update;
pub(crate) use pass::{row, targets};
#[cfg(feature = "cuda")]
pub(crate) use prior::prior_reported;
pub(crate) use prior::prior_targets;

#[cfg(test)]
mod _tests;
