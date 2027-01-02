//! One independent tree per lane. The first `common` levels of expansion
//! order are interleaved. Additional nodes occupy a private tail per lane.
//! The root has no incoming visits. Zero is therefore a safe null child index in every row.
//! All addresses are bounded by the checked layout and the number of actual expansions.

#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

use crate::plan::HEADER;

type Real = f64;
// Leave room to sum 2^31 squared differences, even between opposite extrema.
// The scale 2^-530 introduces no additional mantissa rounding.
const LARGE: Real = 1.0229345649675443e149;
const RESCALE: Real = 2.8451311993408992e-160;
#[cfg(any(test, feature = "cuda"))]
pub(crate) mod rows;
mod steps;
pub(crate) use steps::solve;
use steps::*;
#[cfg(feature = "cuda")]
pub(crate) use steps::{report_roots, search};
pub(crate) mod single;

#[cfg(test)]
mod _tests;
mod backup;
#[allow(
    clippy::unnecessary_cast,
    reason = "expectation.rs also widens f32 inputs in single"
)]
mod expectation;
mod halving;
pub(crate) mod model;
mod policy;
pub(crate) mod precise;
pub(crate) mod prior;
pub(crate) mod rank;
pub(crate) mod revalue;
#[cfg(feature = "cuda")]
pub(crate) mod warp;

#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    b: usize,
    a: usize,
    p: usize,
    n: usize,
    edges: usize,
    depth: usize,
    rule: u32,
    standard: bool,
    reconsider: bool,
    noisy: bool,
    compensated: bool,
    stochastic: bool,
    single: bool,
    root_scale_limit: u32,
    levels: usize,
    common: usize,
    split: usize,
}

#[cfg_attr(feature = "cuda", cube)]
fn dims(params: &[u32]) -> Dims {
    Dims {
        b: params[0] as usize,
        a: params[1] as usize,
        p: params[2] as usize,
        n: params[3] as usize,
        edges: params[crate::plan::PARENTS] as usize,
        depth: params[4] as usize,
        rule: params[5],
        standard: params[6] & 1 != 0,
        reconsider: params[6] & 2 != 0,
        noisy: params[6] & 4 != 0,
        compensated: params[6] & 8 != 0,
        stochastic: params[6] & 16 != 0,
        single: params[6] & 32 != 0,
        root_scale_limit: params[7],
        levels: params[8] as usize,
        common: params[9] as usize,
        split: params[10] as usize,
    }
}

// Ordinal zero is the root. A non-root stores its actual parent. The
// root has no parent, so that word stores the start of its private tail.
#[cfg_attr(feature = "cuda", cube)]
fn physical(d: Dims, tree: &[u32], row: usize, ordinal: usize) -> usize {
    if ordinal < d.common {
        row + ordinal * d.b
    } else if ordinal < d.split {
        tree[row + d.n] as usize + (ordinal - d.common)
    } else {
        // Only projected latent models split tails. They load the root
        // state from parameters and can reuse the table state word.
        tree[row] as usize + (ordinal - d.split)
    }
}

// Integer planes: model state, parent, player, chance, visits, support, then links.
// Real planes: discount, values[P], rewards[P], incoming Q[P], priors[A] (-1 for illegal).
// Each row with a bounded parent prefix counts its non-root parents.
// Leaves fill the remaining slots in their own order of arrival.
#[cfg_attr(feature = "cuda", cube)]
fn allocate_node(d: Dims, tree: &mut [u32], row: usize, branch: bool, ordinal: usize) -> usize {
    let mut slot = ordinal;
    if d.edges < d.n && d.depth > 1 {
        let base = 6 * d.n + d.a * d.edges;
        let count = tree[base + row] as usize;
        if branch {
            slot = count + 1;
            tree[base + row] = slot as u32;
        } else {
            slot = d.edges / d.b + (ordinal - 1 - count);
        }
    }
    physical(d, &*tree, row, slot)
}

// The retained tree is still topologically sorted. Visit all parents
// in expansion order and then their leaves. Ignore unused parent slots.
#[cfg_attr(feature = "cuda", cube)]
fn node_at(d: Dims, tree: &[u32], row: usize, ordinal: usize) -> usize {
    let mut slot = ordinal;
    if d.edges < d.n && d.depth > 1 {
        let count = tree[6 * d.n + d.a * d.edges + row] as usize;
        if ordinal > count {
            slot = d.edges / d.b + (ordinal - 1 - count);
        }
    }
    physical(d, tree, row, slot)
}

// The support count is needed after replay replaces the priors. It
// fits in 30 bits because the checked i32 output length includes
// two columns per action. Bit 31 marks a strict prefix and bit 30
// marks a reverse map from packed slots to original model actions.
#[cfg_attr(feature = "cuda", cube)]
fn support_word(actions: usize, count: u32, end: usize) -> u32 {
    if count != 0 && end == count as usize && end < actions {
        count | 0x8000_0000u32
    } else {
        count
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn action_span(d: Dims, tree: &[u32], node: usize) -> usize {
    // Roots can exclude actions and keep the full output layout.
    let mut span = d.a;
    if node >= d.b {
        let tag = tree[node + 5 * d.n];
        if tag >= 0x8000_0000u32 {
            span = (tag & 0x3fff_ffffu32) as usize;
        }
    }
    span
}

#[cfg_attr(feature = "cuda", cube)]
fn link(d: Dims, tree: &[u32], node: usize, a: usize) -> usize {
    tree[node + 6 * d.n + a * d.edges] as usize
}

#[cfg_attr(feature = "cuda", cube)]
fn visits(d: Dims, tree: &[u32], node: usize, a: usize) -> u32 {
    let child = link(d, tree, node, a);
    if child != 0 {
        tree[child + 4 * d.n]
    } else {
        0u32
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn update_mean(_d: Dims, pos: usize, count: u32, sample: Real, data: &mut [Real]) {
    data[pos] = backup::online(data[pos], sample, count as Real);
}

// Shared by interior decision backups and clipped trace rewards. A finite convex combination
// can have an overflowing difference. Start from the nearer endpoint otherwise.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn interpolate(a: f64, b: f64, weight: f64, limit: f64) -> f64 {
    let delta = b - a;
    if weight == 0. {
        a
    } else if weight == 1. {
        b
    } else if delta.abs() > limit {
        crate::returns::pair::weighted(crate::returns::pair::exact(b), a, weight).high
    } else if weight > 0.5 {
        backup::fused(1. - weight, a - b, b)
    } else {
        backup::fused(weight, delta, a)
    }
}
