//! One thread per row, so probabilities are added in the same order as on the CPU.

#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

use crate::cuda::targets::kernel::ordered;
use crate::cuda::targets::search::decision;
use cubecl::prelude::*;

// CubeCL uses scalar comparisons inside kernels.
#[allow(clippy::manual_range_contains)]
#[cube(launch)]
pub(super) fn labels<F: Float>(
    actions: usize,
    players: usize,
    tolerance: f64,
    limit: f32,
    policy: &[F],
    value: &[F],
    illegal: &[u32],
    result: &[u32],
    policy_out: &mut [f32],
    value_out: &mut [f32],
    status: &mut [u32],
    #[comptime] from_search: bool,
) {
    let row = ABSOLUTE_POS;
    let rows = status.len();
    if row < rows {
        let mut state = 1u32;
        if from_search {
            state = decision(row, rows, actions, players, result, policy);
        }
        let mut total = 0.0_f64;
        let mut valid = true;
        let mut first = 0usize;
        while first < actions {
            let stop = ordered::end(first, actions);
            let mut part = 0.0_f64;
            for a in first..stop {
                let i = row * actions + a;
                let index = if from_search { row + (3 + a) * rows } else { i };
                let p = f64::cast_from(policy[index]);
                // A NaN fails both comparisons. Test forbidden mass before rounding can hide it.
                let blocked = illegal[i / 32] & (1u32 << (i % 32) as u32);
                valid = valid && p >= 0. && p <= 1. && (blocked == 0 || p == 0.);
                part += p;
                policy_out[i] = p as f32;
            }
            total += part;
            first = stop;
        }
        let mut finite = true;
        for p in 0..players {
            let i = row * players + p;
            let index = if from_search {
                row + (3 + 2 * actions + players + p) * rows
            } else {
                i
            };
            let x = f32::cast_from(value[index]);
            finite = finite && x.abs() <= limit;
            value_out[i] = x;
        }
        if state == u32::MAX - 1 {
            status[row] = 3;
        } else if state == u32::MAX {
            status[row] = 2;
        } else if state == 0 || !valid || (total - 1.).abs() > tolerance {
            status[row] = 1;
        } else if !finite {
            status[row] = 2;
        } else {
            status[row] = 0;
        }
    }
}
