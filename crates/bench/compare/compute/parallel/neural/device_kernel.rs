//! Three phases on one CUDA queue. A block owns one tree in the first and last.
//! Between them one warp evaluates a row. The integer prior fixes every request
//! before the first network call, so even the deepest rows can share that call.

use crate::{
    kernel,
    model::{H, I, STATES},
};
use cubecl::prelude::*;

const _: () = assert!(H == 4 * 32);

#[cube(launch)]
pub fn grow(
    lanes: usize,
    width: usize,
    edges: usize,
    height: usize,
    table: &[u32],
    roots: &[u32],
    tree: &mut [u32],
) {
    let id = CUBE_POS + UNIT_POS as usize * lanes;
    let n = tree.len() / 5;
    if id < n {
        kernel::initialize(id, lanes, n, tree, roots);
    }
    sync_storage();
    for level in 0..height {
        if id < n {
            kernel::expand(id, level, lanes, width, edges, table, roots, tree);
        }
        sync_storage();
    }
}

// Adjacent lanes own adjacent hidden columns. Keep four accumulators in each
// lane. The hidden FMA order matches model.rs. The f64 output reduction uses a
// different addition tree, followed by the same f32 rounding as on the host.
#[cube]
pub fn predict(state: usize, x: &[f32], w: &[f32]) -> f64 {
    let lane = UNIT_POS_PLANE as usize;
    let bias = I * H + lane;
    let mut a = w[bias];
    let mut b = w[bias + 32];
    let mut c = w[bias + 64];
    let mut d = w[bias + 96];
    for i in 0..I {
        let input = x[state * I + i];
        let k = i * H + lane;
        a = fma(input, w[k], a);
        b = fma(input, w[k + 32], b);
        c = fma(input, w[k + 64], c);
        d = fma(input, w[k + 96], d);
    }
    let v = bias + H;
    let partial = a.max(0.0_f32) as f64 * w[v] as f64
        + b.max(0.0_f32) as f64 * w[v + 32] as f64
        + c.max(0.0_f32) as f64 * w[v + 64] as f64
        + d.max(0.0_f32) as f64 * w[v + 96] as f64;
    ((plane_sum(partial) + w[w.len() - 1] as f64) as f32) as f64
}

// Values after the fixed rewards occupy three disjoint regions. Positions
// 0..n are private to nodes. The next STATES rows hold a reusable full table.
// The final STATES rows hold predictions for this unique-state pass only.
#[cube(launch)]
pub fn project(
    edges: usize,
    first: usize,
    rows: usize,
    epoch: u32,
    full: u32,
    tag: u32,
    tree: &[u32],
    x: &[f32],
    w: &[f32],
    marks: &[Atomic<u32>],
    data: &mut [f64],
) {
    let row = ABSOLUTE_POS / 32;
    if row < rows {
        let n = tree.len() / 5;
        let id = first + row;
        let mut state = row;
        let mut output = n + row;
        if full == 0u32 {
            state = tree[n + id] as usize;
            output = id;
        }
        let mut owner = true;
        if tag > 0u32 {
            owner = tree[3 * n + id] + tree[4 * n + id] == tag;
        }
        if epoch > 0u32 {
            // Only lane zero claims the state. A later kernel consumes the
            // result, so no reader ever waits on another warp in this launch.
            let mut old = 0u32;
            if UNIT_POS_PLANE == 0 {
                old = marks[state].exchange(epoch);
            }
            // CubeCL uses the current active mask for a shuffle. Rejoin
            // lane zero after its atomic before broadcasting the old epoch.
            sync_plane();
            owner = plane_shuffle(old, 0u32) != epoch;
            output = n + STATES + state;
        }
        if owner {
            let mut value = 0.0_f64;
            if state < STATES - 1 {
                value = predict(state, x, w);
            }
            if UNIT_POS_PLANE == 0 {
                data[edges + output] = value;
            }
        }
    }
}

#[cube(launch)]
pub fn finish(
    lanes: usize,
    width: usize,
    edges: usize,
    height: usize,
    base: usize,
    c: f64,
    table: &[u32],
    data: &[f64],
    tree: &mut [u32],
    values: &mut [f64],
    policies: &mut [f64],
    actions: &mut [u32],
) {
    let root = CUBE_POS;
    let id = root + UNIT_POS as usize * lanes;
    let n = tree.len() / 5;
    let mut original = 0u32;
    if id < n {
        // The frozen backup uses state only for actor and estimate. Stations
        // has just one actor. Incoming edge indices still select the rewards
        // and priors. Restore all original states for exact tree validation.
        original = tree[n + id];
        let row = if base == 0 {
            id
        } else {
            base + original as usize
        };
        tree[n + id] = row as u32;
    }
    sync_storage();
    for rev in 0..height + 1 {
        if id < n {
            let level = height - rev;
            kernel::propagate(
                id, level, lanes, width, edges, c, table, data, &*tree, values, policies,
            );
        }
        sync_storage();
    }
    if id < n {
        tree[n + id] = original;
    }
    if UNIT_POS == 0 {
        let mut best = 0usize;
        for a in 1..width {
            if policies[root + a * lanes] > policies[root + best * lanes] {
                best = a;
            }
        }
        policies[root + (width + 1) * lanes] = values[root];
        actions[root] = best as u32;
    }
}

// Before a correctness pass, make missing outputs observable even after a
// different mode already ran. A cached pass may retain only the full table.
#[cube(launch)]
pub fn invalidate(
    edges: usize,
    keep_table: u32,
    tree: &mut [u32],
    values: &mut [f64],
    policies: &mut [f64],
    actions: &mut [u32],
    data: &mut [f64],
) {
    let id = ABSOLUTE_POS;
    let n = tree.len() / 5;
    if id < tree.len() {
        tree[id] = 0u32;
    }
    if id < values.len() {
        values[id] = f64::NAN;
    }
    if id < policies.len() {
        policies[id] = f64::NAN;
    }
    if id < actions.len() {
        actions[id] = u32::MAX;
    }
    if edges + id < data.len() && (keep_table == 0u32 || id < n || id >= n + STATES) {
        data[edges + id] = f64::NAN;
    }
}
