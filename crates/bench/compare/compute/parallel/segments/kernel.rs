//! A credit interval represents one subtree. No action row is stored for an interior node.

#![allow(clippy::too_many_arguments)]
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// Tables hold child ids then integer prior weights, followed by one actor per state.
// Real data are immediate rewards followed by one evaluation per state.
// Tree planes hold credit count, state, incoming edge and two disjoint depth tags.
// Nodes from the same root have stride "lanes".

#[cfg_attr(feature = "cuda", cube)]
pub fn initialize(id: usize, lanes: usize, n: usize, tree: &mut [u32], roots: &[u32]) {
    tree[id + 3 * n] = 0u32;
    tree[id + 4 * n] = 0u32;
    if id < lanes {
        tree[id] = (n / lanes) as u32;
        tree[id + n] = roots[id];
        tree[id + 2 * n] = 0u32;
        tree[id + 3 * n] = 1u32;
    }
}

// A midpoint on a 16-bit grid. The hash depends on the lane's key and the node's
// credit address, never on its execution order. Products fit in 64 bits.
#[cfg_attr(feature = "cuda", cube)]
pub fn offset(seed: u32, slot: usize) -> u32 {
    let z = seed ^ ((slot as u64 + 1u64) * 0x9e3779b9u64) as u32;
    let a = ((z ^ (z >> 16u32)) as u64 * 0x7feb352du64) as u32;
    let b = ((a ^ (a >> 15u32)) as u64 * 0x846ca68bu64) as u32;
    1u32 + 2u32 * (b >> 16u32)
}

// Count systematic points in [0, draws * cumulative / total).
#[cfg_attr(feature = "cuda", cube)]
pub fn boundary(draws: u32, cumulative: u32, total: u32, odd: u32) -> u32 {
    let top = draws as u64 * cumulative as u64 * 131072u64;
    ((top + (131072u32 - odd) as u64 * total as u64 - 1u64) / (131072u64 * total as u64)) as u32
}

#[cfg_attr(feature = "cuda", cube)]
pub fn expand(
    id: usize,
    level: usize,
    lanes: usize,
    width: usize,
    edges: usize,
    table: &[u32],
    roots: &[u32],
    tree: &mut [u32],
) {
    let n = tree.len() / 5;
    if tree[id + (3 + level % 2) * n] == level as u32 + 1u32 {
        let draws = tree[id] - 1u32;
        if draws > 0u32 {
            let start = tree[id + n] as usize * width;
            let mut total = 0u32;
            for j in 0..width {
                total += table[edges + start + j];
            }
            let odd = offset(roots[lanes + id % lanes], id / lanes);
            let mut previous = 0u32;
            let mut prefix = 0u32;
            for j in 0..width {
                let edge = start + j;
                prefix += table[edges + edge];
                let end = boundary(draws, prefix, total, odd);
                if end > previous {
                    let child = id + lanes * (previous as usize + 1);
                    tree[child] = end - previous;
                    tree[child + n] = table[edge];
                    tree[child + 2 * n] = edge as u32;
                    tree[child + (4 - level % 2) * n] = level as u32 + 2u32;
                    previous = end;
                }
            }
        }
    }
}

// In units of lambda, d = (u - best) / lambda has a root in [best_mass, 1].
// Newton starts on the convex side. Every step stays below the root in exact
// arithmetic. Keep a bound on iterations and expose the final mass error.
#[cfg_attr(feature = "cuda", cube)]
fn solve(
    start: usize,
    end: usize,
    lanes: usize,
    direction: f64,
    penalty: f64,
    edges: usize,
    table: &[u32],
    tree: &[u32],
    values: &[f64],
) -> f64 {
    let n = tree.len() / 5;
    let mut best = direction * values[start];
    let mut winners = 0u32;
    let mut total = 0u32;
    let mut i = start;
    while i < end {
        let q = direction * values[i];
        let weight = table[edges + tree[i + 2 * n] as usize];
        if q > best {
            best = q;
            winners = 0u32;
        }
        if q == best {
            winners += weight;
        }
        total += weight;
        i += lanes * tree[i] as usize;
    }
    let mut d = winners as f64 / total as f64;
    let mut steps = 0u32;
    while d < 1.0_f64 && steps < 48u32 {
        let mut mass = 0.0_f64;
        let mut slope = 0.0_f64;
        let mut x = start;
        while x < end {
            let gap = (best - direction * values[x]) / penalty;
            let p = table[edges + tree[x + 2 * n] as usize] as f64 / (d + gap);
            mass += p;
            slope += p / (d + gap);
            x += lanes * tree[x] as usize;
        }
        if mass <= (1.0_f64 + 2e-14_f64) * total as f64 {
            break;
        }
        d = (d + (mass - total as f64) / slope).min(1.0_f64);
        steps += 1u32;
    }
    d
}

// In the reverse pass each child already holds reward + continuation in player
// zero's units. The policy uses the actor's units. Only the root needs a row.
#[cfg_attr(feature = "cuda", cube)]
pub fn propagate(
    id: usize,
    level: usize,
    lanes: usize,
    width: usize,
    edges: usize,
    c: f64,
    table: &[u32],
    data: &[f64],
    tree: &[u32],
    values: &mut [f64],
    policies: &mut [f64],
) {
    let n = tree.len() / 5;
    if tree[id + (3 + level % 2) * n] == level as u32 + 1u32 {
        let state = tree[id + n] as usize;
        let size = tree[id] as usize;
        let mut v = data[edges + state];
        let mut error = 0.0_f64;
        if level == 0 {
            for a in 0..width {
                policies[id + lanes * a] = 0.0_f64;
            }
        }
        if size > 1 {
            let sign = if table[2 * edges + state] == 0u32 {
                1.0_f64
            } else {
                -1.0_f64
            };
            let start = id + lanes;
            let end = id + size * lanes;
            let penalty = c / ((size - 1) as f64).sqrt();
            let mut i = start;
            let mut best = sign * values[start];
            while i < end {
                best = best.max(sign * values[i]);
                i += lanes * tree[i] as usize;
            }
            let d = solve(
                start, end, lanes, sign, penalty, edges, table, tree, &*values,
            );
            let mut total = 0u32;
            let mut weighted = 0.0_f64;
            let mut mass = 0.0_f64;
            let mut child = start;
            while child < end {
                let edge = tree[child + 2 * n] as usize;
                let w = table[edges + edge];
                let gap = (best - sign * values[child]) / penalty;
                let p = w as f64 / (d + gap);
                mass += p;
                total += w;
                weighted += p * values[child];
                if level == 0 {
                    policies[id + lanes * (edge % width)] = p;
                }
                child += lanes * tree[child] as usize;
            }
            error = (mass / total as f64 - 1.0_f64).abs();
            let expected = weighted / mass;
            v = (v + (size - 1) as f64 * expected) / size as f64;
            if level == 0 {
                for action in 0..width {
                    policies[id + lanes * action] /= mass;
                }
                policies[id + lanes * width] = expected;
            }
        }
        if level > 0 {
            v += data[tree[id + 2 * n] as usize];
        }
        values[id] = v;
        values[id + n] = error;
    }
}
