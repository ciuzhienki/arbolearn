//! Time-major returns. Each output has at most one writer in each launch.

#![allow(clippy::indexing_slicing)]

use crate::{
    kernel::rank,
    returns::{
        columns::NEAR_PREDICTION,
        pair::{Pair, exact, intercept, intercept_terms, plus, prepend, scale},
    },
};
use cubecl::prelude::*;

mod compensated;
mod tile;

// Decode every layout in one place, including when looking for a cut
// in the previous tile. In three-plane state batches the sign marks
// a bootstrap without a continuation. The magnitude is unchanged.
#[cube]
fn weights(
    input: &[f64],
    n: usize,
    i: usize,
    gamma: f64,
    lambda: f64,
    #[comptime] planes: usize,
) -> (f64, f64) {
    let d = input[n + i];
    if comptime![planes == 2] {
        (gamma * d, lambda)
    } else if comptime![planes == 3] {
        let c = if d > 0. { lambda } else { 0. };
        (gamma * d.abs(), c)
    } else {
        (gamma * d, lambda * input[comptime![planes - 1] * n + i])
    }
}

#[cube]
fn baseline(input: &[f64], n: usize, i: usize, #[comptime] planes: usize) -> f64 {
    if comptime![planes == 5] {
        input[3 * n + i]
    } else {
        input[2 * n + i]
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn apply(
    input: &[f64],
    n: usize,
    i: usize,
    d: f64,
    c: f64,
    later: f64,
    limit: f64,
    #[comptime] planes: usize,
) -> f64 {
    let mut v = 0.0_f64;
    let mut q = 0.0_f64;
    if comptime![planes != 2] {
        v = input[2 * n + i];
        q = baseline(input, n, i, planes);
    }
    compose(input[i], v, q, d, c, later, limit, planes)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn compose(
    reward: f64,
    v: f64,
    q: f64,
    d: f64,
    c: f64,
    later: f64,
    limit: f64,
    #[comptime] planes: usize,
) -> f64 {
    if d > 0.0 {
        // Match Backup::from_target, including the shared prediction
        // case. The staged three-plane reader uses the same product.
        let base = if comptime![planes == 2] {
            reward
        } else {
            let remainder = if v == q || c == 0. {
                (1.0 - c) * v
            } else {
                fma(-c, q, v)
            };
            // An unrepresentable correction reaches the same refinement
            // in apply_base as a finite correction that cancels the reward.
            fma(d, remainder, reward)
        };
        apply_base(reward, v, q, d, c, base, later, limit, planes)
    } else {
        reward
    }
}

// Shared by individual steps and staged loads. Keep the original
// predictions until the continuation is known. The affine coefficients
// alone cannot represent exact cancellation or overflow recovery.
#[cube]
#[allow(clippy::too_many_arguments)]
fn apply_base(
    reward: f64,
    v: f64,
    q: f64,
    d: f64,
    c: f64,
    base: f64,
    later: f64,
    limit: f64,
    #[comptime] planes: usize,
) -> f64 {
    let keep = d * c;
    // Keep exactly the same re-centering rule in compressed and
    // explicit layouts. In particular, d * c can round to zero even
    // though the correction at G == Q has to cancel before scaling.
    let delta = later - q;
    let near = delta.abs() <= comptime![NEAR_PREDICTION] * q.abs();
    let base = if comptime![planes != 2]
        && !near
        && c > 0.
        && (base.abs() < reward.abs() || base.abs() > limit)
    {
        let refined = if comptime![planes == 5] {
            intercept(reward, d, v, q, c, true).high
        } else {
            let (_, shared) = intercept_terms(reward, d, v, v, c, true);
            shared.high
        };
        if refined.abs() <= limit {
            refined
        } else {
            base
        }
    } else {
        base
    };
    if comptime![planes != 2] && d > 0. && c > 0. && near && q != 0.0 {
        let fixed = fma(d, v, reward);
        if fixed.abs() > limit {
            recover(reward, v, q, d, c, later)
        } else {
            fma(keep, delta, fixed)
        }
    // A separate episode may have overflowed. Never carry its infinity across a cut.
    } else if comptime![planes != 2] && keep > 0.0 && base.abs() > limit {
        recover(reward, v, q, d, c, later)
    } else if keep > 0.0 {
        fma(keep, later, base)
    } else {
        base
    }
}

// As in Continuation::branch, quartering bounds the four terms. Keep
// the low words until the tail and reward have both been included.
// Rounding the child alone can put a finite result above MAX.
#[cube]
fn recover(reward: f64, v: f64, q: f64, d: f64, c: f64, later: f64) -> f64 {
    let quarter = 0.25_f64;
    let delta = plus(exact(later * quarter), exact(-q * quarter), false);
    let child = plus(exact(v * quarter), scale(delta, c), false);
    let result = prepend(reward * quarter, d, child, false);
    result.high * 4.0_f64
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn step(
    input: &[f64],
    n: usize,
    i: usize,
    gamma: f64,
    lambda: f64,
    g: f64,
    low: f64,
    limit: f64,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
) -> Pair {
    let (d, c) = weights(input, n, i, gamma, lambda, planes);
    compensated::advance(input, n, i, d, c, g, low, limit, planes, precise)
}

#[cube(launch)]
pub(crate) fn scan(
    lanes: u32,
    gamma: f64,
    lambda: f64,
    input: &[f64],
    out: &mut [f64],
    limit: f64,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
    #[comptime] group: usize,
) {
    let n = out.len();
    let b = lanes as usize;
    let row = ABSOLUTE_POS;
    if row < b {
        // The entire lane is one tile with a known zero continuation.
        // Grouping issues independent loads before each serial backup.
        tile::read(
            input,
            n,
            row,
            b,
            0usize,
            n / b,
            gamma,
            lambda,
            0.0_f64,
            0.0_f64,
            limit,
            out,
            true,
            planes,
            precise,
            group,
        );
    }
}

// Split a long lane only where the next return has zero weight. Each worker owns the last such cut inside its tile and all earlier rows up to, but excluding, the last cut of a preceding tile. A tile with no cut writes nothing. Preparation always closes the last row. No target is read from a different worker.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn segmented(
    lanes: u32,
    width: u32,
    gamma: f64,
    lambda: f64,
    input: &[f64],
    out: &mut [f64],
    limit: f64,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
    #[comptime] group: usize,
) {
    let n = out.len();
    let b = lanes as usize;
    let steps = n / b;
    let row = ABSOLUTE_POS % b;
    let tile = ABSOLUTE_POS / b;
    // Exclude padding threads before multiplying by a potentially large tile width.
    if tile <= (steps - 1) / width as usize {
        let start = tile * width as usize;
        let stop = start + width as usize;
        let end = if stop < steps { stop } else { steps };
        if comptime![group > 1] {
            let top = tile::cut(input, n, row, b, start, end, gamma, lambda, planes);
            if top > start {
                let bottom = tile::cut(input, n, row, b, 0, start, gamma, lambda, planes);
                tile::read(
                    input, n, row, b, bottom, top, gamma, lambda, 0., 0., limit, out, true, planes,
                    precise, group,
                );
            }
        } else {
            let mut g = 0.0_f64;
            let mut low = 0.0_f64;
            let mut active = false;
            for offset in 0..end {
                let t = end - 1 - offset;
                let i = t * b + row;
                let (d, c) = weights(input, n, i, gamma, lambda, planes);
                let cut = d == 0.0 || c == 0.0;
                if t < start && (!active || cut) {
                    break;
                }
                if cut {
                    active = true;
                }
                if active {
                    let next =
                        compensated::advance(input, n, i, d, c, g, low, limit, planes, precise);
                    g = next.high;
                    low = next.low;
                    out[i] = g;
                }
            }
        }
    }
}

// Predict each tile's first return with zero continuation at its far end. An earlier tile may use this prediction only if the second pass confirms it exactly.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn heads(
    lanes: u32,
    width: u32,
    horizon: u32,
    gamma: f64,
    lambda: f64,
    input: &[f64],
    guesses: &mut [f64],
    limit: f64,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
    #[comptime] group: usize,
) {
    let n = input.len() / planes;
    let b = lanes as usize;
    let steps = n / b;
    let row = ABSOLUTE_POS % b;
    let tile = ABSOLUTE_POS / b;
    // Exclude padding threads before multiplying by a potentially large tile width.
    if tile <= (steps - 1) / width as usize {
        let start = tile * width as usize;
        // A shorter output tile can still predict its head from
        // several following tiles. The first head is never consumed.
        let stop = if start == 0 {
            start
        } else {
            start + horizon as usize
        };
        let end = if stop < steps { stop } else { steps };
        let mut g = 0.0_f64;
        let mut low = 0.0_f64;
        let state = tile::read(
            input, n, row, b, start, end, gamma, lambda, g, low, limit, guesses, false, planes,
            precise, group,
        );
        g = state.high;
        low = state.low;
        guesses[ABSOLUTE_POS] = g;
        if precise {
            let lower = guesses.len() / 2;
            guesses[lower + ABSOLUTE_POS] = low;
        }
    }
}

// Scan each tile from the next tile's predicted first return. If the first result of each tile after the first matches its prediction, all boundary conditions are satisfied. Starting at the final tile and inducting backward gives the ordinary serial recurrence. A mismatch marks the affected lane for repair, without a tolerance.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify(
    lanes: u32,
    width: u32,
    gamma: f64,
    lambda: f64,
    retry: f64,
    input: &[f64],
    guesses: &[f64],
    out: &mut [f64],
    limit: f64,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
    #[comptime] group: usize,
) {
    let n = out.len();
    let b = lanes as usize;
    let steps = n / b;
    let row = ABSOLUTE_POS % b;
    let tile = ABSOLUTE_POS / b;
    // Exclude padding threads before multiplying by a potentially large tile width.
    if tile <= (steps - 1) / width as usize {
        let start = tile * width as usize;
        let stop = start + width as usize;
        let end = if stop < steps { stop } else { steps };
        let mut g = 0.0_f64;
        let mut low = 0.0_f64;
        if end < steps {
            g = guesses[ABSOLUTE_POS + b];
            if precise {
                low = guesses[guesses.len() / 2 + ABSOLUTE_POS + b];
            }
        }
        let state = tile::read(
            input, n, row, b, start, end, gamma, lambda, g, low, limit, out, true, planes, precise,
            group,
        );
        g = state.high;
        low = state.low;
        // A zero crossing can change a sign even though the boundary
        // compares equal numerically. It can reach earlier fused steps.
        let mut matches = rank::key(g) == rank::key(guesses[ABSOLUTE_POS]);
        if precise {
            matches =
                matches && rank::key(low) == rank::key(guesses[guesses.len() / 2 + ABSOLUTE_POS]);
        }
        if start > 0 && !matches {
            out[start * b + row] = retry;
        }
    }
}

// One worker owns a lane after all marker writes finish. Starting
// at the exact terminal continuation, replay marked tiles and those
// whose right input changed. A matching head alone cannot certify
// the interior. A cut can hide an incorrect continuation at the head.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn repair(
    lanes: u32,
    width: u32,
    gamma: f64,
    lambda: f64,
    input: &[f64],
    guesses: &mut [f64],
    out: &mut [f64],
    limit: f64,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
) {
    let row = ABSOLUTE_POS;
    let b = lanes as usize;
    if row < b {
        let n = out.len();
        let steps = n / b;
        let stride = width as usize;
        let last = (steps - 1) / stride;
        let mut remaining = last + 1;
        let mut changed = false;
        while remaining > 0 {
            // Skip runs of verified tiles independently. Neighboring
            // lanes can replay different positions in the same loop.
            if !changed {
                while remaining > 0 {
                    let head = out[(remaining - 1) * stride * b + row];
                    let finite = head.abs() <= limit;
                    if !finite {
                        break;
                    }
                    remaining -= 1;
                }
            }
            if remaining > 0 {
                remaining -= 1;
                let slot = remaining * b + row;
                let start = remaining * stride;
                let mut end = steps;
                let mut high = 0.0_f64;
                let mut low = 0.0_f64;
                if remaining < last {
                    end = start + stride;
                    high = guesses[slot + b];
                    if precise {
                        low = guesses[guesses.len() / 2 + slot + b];
                    }
                }
                // Keep the scalar step here. Unrolling this fallback
                // inflates first-use compilation even on a full hit.
                let state = tile::read(
                    input, n, row, b, start, end, gamma, lambda, high, low, limit, out, true,
                    planes, precise, 1usize,
                );
                // Compare before overwriting either word. Slot zero
                // supplies no earlier tile and is never consumed.
                if remaining > 0 {
                    changed = rank::key(state.high) != rank::key(guesses[slot]);
                    guesses[slot] = state.high;
                    if precise {
                        let lower = guesses.len() / 2 + slot;
                        changed = changed || rank::key(state.low) != rank::key(guesses[lower]);
                        guesses[lower] = state.low;
                    }
                }
            }
        }
    }
}
