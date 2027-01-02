//! Read the same branches either through tree links or directly from a one-step report.

use super::*;

#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(in crate::kernel) struct Layout {
    pub a: usize,
    pub p: usize,
    pub n: usize,
    pub edges: usize,
    pub columns: bool,
    pub include_unvisited: bool,
    pub compact: bool,
    pub stride: usize,
    pub lanes: usize,
    pub owner: usize,
}

#[cfg_attr(feature = "cuda", cube)]
pub(in crate::kernel) fn branches(d: Dims, owner: usize) -> Layout {
    interior(d, owner, d.single)
}

// During search, the prior and Q still belong to the node itself in
// either precision. Only a frozen single tree uses compact scratch.
#[cfg_attr(feature = "cuda", cube)]
pub(in crate::kernel) fn interior(d: Dims, owner: usize, compact: bool) -> Layout {
    Layout {
        a: d.a,
        lanes: d.b,
        owner,
        p: d.p,
        n: d.n,
        edges: d.edges,
        columns: false,
        include_unvisited: false,
        compact,
        stride: if compact { d.b } else { d.edges },
    }
}

// Improved decisions can put probability on an unvisited action.
// A fresh projection from counts is restricted to visited support.
#[cfg_attr(feature = "cuda", cube)]
pub(in crate::kernel) fn columns(
    rows: usize,
    actions: usize,
    players: usize,
    include_unvisited: bool,
) -> Layout {
    Layout {
        a: actions,
        p: players,
        n: rows,
        edges: rows,
        columns: true,
        include_unvisited,
        compact: false,
        stride: rows,
        lanes: rows,
        owner: 0,
    }
}

// Zero is the missing-edge sentinel. A live branch names its child node or the position of coordinate zero in the report.
#[cfg_attr(feature = "cuda", cube)]
pub(in crate::kernel) fn edge(d: Layout, tree: &[u32], node: usize, a: usize) -> usize {
    if d.columns {
        if d.include_unvisited || tree[node + (3 + a) * d.edges] > 0 {
            node + (3 + 2 * d.a + (2 + a) * d.p) * d.edges
        } else {
            0usize
        }
    } else {
        tree[node + 6 * d.n + a * d.edges] as usize
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(in crate::kernel) fn payoff(d: Layout, child: usize, p: usize) -> usize {
    if d.columns {
        child + p * d.edges
    } else if d.compact {
        child + p * d.n
    } else {
        child + (1 + 2 * d.p + p) * d.n
    }
}

// A report has rank scratch. Both tree precisions share one temporary
// policy row per lane. In double precision the root has a spare row,
// since root priors come from a separate input. Preserve all interior
// priors so the next read can choose another rule on exactly that tree.
// Each lane handles one root and visits its nodes sequentially.
// A node in a private tail need not have its owner's residue modulo b.
#[cfg_attr(feature = "cuda", cube)]
pub(in crate::kernel) fn weights_start(d: Layout, node: usize) -> usize {
    if d.columns {
        // Live improvement writes the policy first, then ranking
        // scores. Frozen projections preserve the policy and reuse
        // the rank scratch for their new weights.
        let offset = if d.include_unvisited { 3usize } else { 3 + d.a };
        node + offset * d.edges
    } else if d.compact {
        d.p * d.n + d.owner
    } else {
        d.owner + (1 + 3 * d.p) * d.n
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(in crate::kernel) fn weight(d: Layout, data: &[f64], node: usize, a: usize) -> f64 {
    data[weights_start(d, node) + a * d.stride]
}
