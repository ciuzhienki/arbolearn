//! Each block owns a complete tree. A slot keeps its own prediction, incoming reward and final error.

#![allow(clippy::too_many_arguments, clippy::explicit_auto_deref)]

use crate::{algebra, stage};
use cubecl::prelude::*;

// All 32 lanes solve one equation together. Only the owner uses its prediction and reward.
#[cube]
fn backup(
    parent: usize,
    degree: u32,
    direction: f64,
    c: f64,
    estimate: f64,
    reward: f64,
    meta: &[u32],
    children: &[u32],
    q: &mut [f64],
    policy: &mut [f64],
) -> f64 {
    let lane = UNIT_POS_PLANE;
    let live = lane < degree;
    let mut value = 0.0_f64;
    let mut w = 0u32;
    let mut action = 0usize;
    if live {
        let child = children[parent + lane as usize] as usize;
        value = q[child];
        w = stage::weight(meta[child]);
        action = stage::action(meta[child]);
    }
    sync_plane();
    let best = plane_max(select(live, direction * value, -f64::MAX));
    let total = plane_sum(w);
    let winners = plane_sum(select(direction * value == best, w, 0u32));
    let size = stage::size(meta[parent]);
    let penalty = c / ((size - 1) as f64).sqrt();
    // Padding contributes zero even when every signed score is negative.
    let gap = select(live, best - direction * value, 0.0_f64) / penalty;
    let mut d = winners as f64 / total as f64;
    let mut steps = 0u32;
    while d < 1.0_f64 && steps < 48u32 {
        let p = w as f64 / (d + gap);
        let mass = plane_sum(p);
        let slope = plane_sum(p / (d + gap));
        if mass <= (1.0_f64 + 2e-14_f64) * total as f64 {
            break;
        }
        d = (d + (mass - total as f64) / slope).min(1.0_f64);
        steps += 1u32;
    }
    let p = w as f64 / (d + gap);
    let mass = plane_sum(p);
    let weighted = plane_sum(p * value);
    let expected = weighted / mass;
    if parent == 0 && live {
        policy[action] = p / mass;
    }
    if UNIT_POS as usize == parent {
        let v = (estimate + (size - 1) as f64 * expected) / size as f64;
        if parent == 0 {
            let width = policy.len() - 1;
            q[parent] = v;
            policy[width] = expected;
        } else {
            q[parent] = v + reward;
        }
    }
    (mass / total as f64 - 1.0_f64).abs()
}

// Use a multiple of 32 threads covering capacity. Padded slots never own a node.
#[cube(launch)]
pub fn finish(
    lanes: usize,
    #[comptime] width: usize,
    edges: usize,
    height: usize,
    base: usize,
    c: f64,
    table: &[u32],
    data: &[f64],
    tree: &[u32],
    values: &mut [f64],
    policies: &mut [f64],
    actions: &mut [u32],
    #[comptime] capacity: usize,
    #[comptime] variant: u32,
) {
    let root = CUBE_POS;
    let slot = UNIT_POS as usize;
    let id = root + slot * lanes;
    let n = tree.len() / 5;
    let mut meta: Shared<[u32]> = Shared::new_slice(capacity);
    let mut q: Shared<[f64]> = Shared::new_slice(capacity);
    let mut policy: Shared<[f64]> = Shared::new_slice(width + 1);
    let mut children: Shared<[u32]> = Shared::new_slice(capacity);
    let mut tag = 0u32;
    let mut amount = 0u32;
    let mut direction = 1.0_f64;
    let mut estimate = 0.0_f64;
    let mut reward = 0.0_f64;
    let mut error = 0.0_f64;
    if slot < capacity {
        amount = tree[id];
        let state = tree[n + id] as usize;
        let edge = tree[2 * n + id] as usize;
        tag = tree[3 * n + id] + tree[4 * n + id];
        meta[slot] = stage::pack(amount, table[edges + edge], (edge % width) as u32);
        q[slot] = f64::NAN;
        if table[2 * edges + state] != 0u32 {
            direction = -1.0_f64;
        }
        // Plain tables have one row per state. Extended tables reserve the first rows for individual nodes.
        let mut row = base + state;
        if base == 0 && data.len() != edges + edges / width {
            row = id;
        }
        estimate = data[edges + row];
        reward = data[edge];
    }
    if slot <= width {
        policy[slot] = 0.0_f64;
    }
    sync_cube();
    for rev in 0..height + 1 {
        let level = height - rev;
        let active = tag == level as u32 + 1u32;
        let mut wide = false;
        let mut count = 0u32;
        if comptime![variant == 1 && width == 32] {
            wide = active && amount >= 9u32;
            if wide {
                // Subtrees at a given depth occupy disjoint intervals. Only the owner's warp reads this list.
                let mut child = slot + 1;
                while child < slot + amount as usize {
                    children[slot + count as usize] = child as u32;
                    child += stage::size(meta[child]);
                    count += 1u32;
                }
            }
        }
        if active && !wide {
            if comptime![variant == 2] {
                error = algebra::propagate(
                    slot,
                    c,
                    direction,
                    estimate,
                    reward,
                    &*meta,
                    &mut *q,
                    &mut *policy,
                );
            } else {
                error = stage::propagate(
                    slot,
                    c,
                    direction,
                    estimate,
                    reward,
                    &*meta,
                    &mut *q,
                    &mut *policy,
                );
            }
        }
        if comptime![variant == 1 && width == 32] {
            sync_plane();
            let ballot = plane_ballot(wide);
            let mut pending = ballot.extract(0usize);
            while pending != 0u32 {
                let owner = pending.trailing_zeros();
                pending &= pending - 1u32;
                let parent = slot / 32 * 32 + owner as usize;
                let degree = plane_shuffle(count, owner);
                let sign = plane_shuffle(direction, owner);
                let residual = backup(
                    parent,
                    degree,
                    sign,
                    c,
                    estimate,
                    reward,
                    &*meta,
                    &*children,
                    &mut *q,
                    &mut *policy,
                );
                if slot == parent {
                    error = residual;
                }
                sync_plane();
            }
        }
        // Complete every child value before its parent loads it. The next level may reuse the lists.
        sync_cube();
    }
    if slot < capacity {
        values[id] = q[slot];
        values[n + id] = error;
    }
    if slot <= width {
        policies[root + slot * lanes] = policy[slot];
    }
    if slot == 0 {
        let mut best = 0usize;
        for a in 1..width {
            if policy[a] > policy[best] {
                best = a;
            }
        }
        actions[root] = best as u32;
        policies[root + (width + 1) * lanes] = q[0];
    }
}
