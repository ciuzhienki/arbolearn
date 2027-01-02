//! One slot per lane. This pass keeps scores and weights in registers.
//! The general kernel completes flagged rows using the same original
//! inputs, so the integer accumulator stays off the common path.

use super::{
    accurate,
    means::{active, exploration},
    ordered, peaks, rank,
};
use cubecl::prelude::*;

// The second pass usually finds no work. Let each warp inspect a
// contiguous set of flags, then replay only exceptional rows. A true
// result of MAX also goes through the general kernel. Both kernels
// run on the same stream and own disjoint groups of rows.
const CHECK: usize = 8;

// The caller uses 128 threads per block, four complete NVIDIA warps.
pub(in crate::cuda::targets) fn blocks(rows: usize, repair: bool) -> CubeCount {
    let size = if repair { CHECK * 4 } else { 4 };
    CubeCount::Static(rows.div_ceil(size) as u32, 1, 1)
}

#[cube]
pub(super) fn pending(value: &[f64], limit: f64, #[comptime] repair: bool) -> (usize, u32) {
    let warp = ABSOLUTE_POS / 32;
    if repair {
        let first = warp * CHECK;
        let lane = UNIT_POS_PLANE as usize;
        let mut retry = false;
        if lane < CHECK && first + lane < value.len() {
            retry = value[first + lane] == limit;
        }
        let ballot = plane_ballot(retry);
        (first, ballot.extract(0usize))
    } else {
        // A normal launch has no previous result to inspect.
        (warp, (warp < value.len()) as u32)
    }
}

// Reduce independent power-of-two groups inside a warp. Start at the
// lowest bit, exactly as in CubeCL plane_sum. Inactive slots contribute
// zero. Dropping the high zero-only stages preserves the rounding order.
#[cube]
fn sum(x: f64, #[comptime] levels: u32) -> f64 {
    if comptime![levels == 5] {
        plane_sum(x)
    } else {
        let mut v = x;
        #[unroll]
        for i in 0u32..levels {
            v += plane_shuffle_xor(v, 1u32 << i);
        }
        v
    }
}

#[cube]
fn peak(x: u64, #[comptime] levels: u32) -> u64 {
    if comptime![levels == 5] {
        plane_max(x)
    } else {
        let mut v = x;
        #[unroll]
        for i in 0u32..levels {
            v = v.max(plane_shuffle_xor(v, 1u32 << i));
        }
        v
    }
}

// Each CUDA warp has 32 lanes. All of them vote, including padding.
// Mask the ballot to this row before counting. A full warp needs no
// shift by 32. The group size is a power of two.
#[cube]
fn votes(flag: bool, #[comptime] levels: u32) -> u32 {
    let ballot = plane_ballot(flag);
    let word = ballot.extract(0usize);
    if comptime![levels == 5] {
        word.count_ones()
    } else {
        let width = 1u32 << levels;
        let first = UNIT_POS_PLANE & !(width - 1u32);
        ((word >> first) & ((1u32 << width) - 1u32)).count_ones()
    }
}

#[cube]
fn moments(mass: f64, y: f64, #[comptime] levels: u32, #[comptime] binary: bool) -> (f64, f64) {
    let total = if binary {
        votes(mass > 0., levels) as f64
    } else {
        sum(mass, levels)
    };
    let dot = if mass > 0. { fma(mass, y, 0.) } else { 0.0_f64 };
    (total, sum(dot, levels) / total)
}

// Prove that the usual clamp would leave the mean alone, without two
// 64-bit extrema reductions. The lane with greatest magnitude checks
// the same cancellation bound as the general pass. Additional retries
// (a tiny non-maximal payoff, rounded constants or all zeros) are safe.
// Even the last partial warp must reach all three ballots.
#[cube]
fn rejected(
    mean: f64,
    mass: f64,
    payoff: f64,
    retry: bool,
    width: u32,
    #[comptime] levels: u32,
) -> bool {
    let paid = mass > 0.;
    let lower = votes(paid && payoff <= mean, levels);
    let upper = votes(paid && payoff >= mean, levels);
    let risk = paid && accurate::sensitive(mean, payoff.abs(), width);
    let bad = votes(retry || risk, levels);
    lower == 0 || upper == 0 || bad != 0
}

// Fixed policies reuse the same reduction. Missing critic scores matter
// only under positive mass. Defer exceptional rows to the complete check
// so even a nonfinite mean or a value of MAX retains its usual status.
#[cube(launch)]
pub(in crate::cuda::targets) fn reprice(
    width: u32,
    limit: f64,
    policy: &[f64],
    scores: &[f64],
    value: &mut [f64],
    status: &mut [u32],
    #[comptime] levels: u32,
) {
    let group = 1u32 << levels;
    let row = ABSOLUTE_POS / group as usize;
    let lane = UNIT_POS_PLANE & (group - 1);
    let live = row < value.len();
    let i = row * width as usize + lane as usize;
    let mut mass = 0.0_f64;
    let mut payoff = 0.0_f64;
    let mut missing = 0u32;
    if live && lane < width {
        let p = policy[i];
        if p > 0. {
            mass = p;
            let q = scores[i];
            if q.abs() <= limit {
                payoff = q;
            } else {
                missing = 1;
            }
        }
    }
    let (total, mean) = moments(mass, payoff, levels, false);
    let invalid = missing != 0 || (total - 1.).abs() > 1e-10 || ordered::verify(total, width);
    let retry = rejected(mean, mass, payoff, invalid, width, levels);
    if live && lane == 0 {
        value[row] = if retry { limit } else { mean };
        status[row] = 1;
    }
}

#[cube(launch)]
pub(in crate::cuda::targets) fn narrow(
    width: u32,
    temperature: f64,
    inverse: f64,
    epsilon: f64,
    limit: f64,
    q: &[f64],
    critic: &[f64],
    visits: &[u32],
    policy: &mut [f64],
    value: &mut [f64],
    mask: ComptimeOption<&[u8]>,
    status: ComptimeOption<&mut [u32]>,
    #[comptime] counted: bool,
    #[comptime] greedy: bool,
    #[comptime] explore: bool,
    #[comptime] paired: bool,
    #[comptime] full: bool,
    #[comptime] levels: u32,
    #[comptime] direct: bool,
) {
    let group = 1u32 << levels;
    let row = ABSOLUTE_POS / group as usize;
    // All lanes reach the shuffles even in the last partial warp.
    let live = row < value.len();
    let lane = UNIT_POS_PLANE & (group - 1);
    let i = row * width as usize + lane as usize;
    let mut x = -limit;
    let mut y = 0.0_f64;
    let mut mass = 0.0_f64;
    let mut valid = false;
    let mut retry = 0u32;
    let mut enabled = false;
    if live && lane < width {
        enabled = active(mask, i);
    }
    if enabled {
        let score = q[i];
        let payoff = if paired { critic[i] } else { score };
        valid = score >= -limit;
        #[comptime]
        if let ComptimeOption::Some(_) = status {
            // Send invalid rows through the usual error ordering,
            // including invalid scores paired with a zero count.
            if !(score.abs() <= limit && payoff.abs() <= limit) {
                retry = 1;
            }
        }
        if valid {
            x = score;
            y = payoff;
            if counted {
                mass = visits[i] as f64;
            }
        }
    }
    let mut best = -limit;
    if !counted {
        best = rank::score(peak(rank::key(x), levels));
        if valid {
            if explore {
                // Use unit mass for the exploration component. The
                // exploitation mean requires only the tied maxima.
                mass = 1.;
            } else {
                mass = if greedy {
                    peaks::weight(x, best, temperature, inverse, true)
                } else {
                    peaks::soft(x, best, temperature, inverse, direct)
                };
                // Only a positive subnormal can disappear on division.
                // A zero mass has already been excluded from moments.
                if !greedy && mass > 0. && mass < f64::MIN_POSITIVE {
                    retry = 1;
                }
            }
        }
    }
    // Up to 32 u32 counts add exactly in binary64.
    let (total, average) = moments(mass, y, levels, comptime![greedy || explore]);
    let mut mean = average;
    let mut probability = 0.0_f64;
    if full && !explore {
        probability = mass / total;
    }
    if explore {
        let hit = valid && x == best;
        let tied = votes(hit, levels) as f64;
        let mut exploit = best;
        if paired {
            let winners = sum(if hit { y } else { 0.0_f64 }, levels);
            exploit = if tied == 1. { winners } else { winners / tied };
        }
        // Match average() in means.rs. A dot product with the rounded
        // policy would yield a different result on ordinary rows.
        mean = epsilon * average + (1. - epsilon) * exploit;
        if full && valid {
            probability = exploration(x, best, epsilon / total, (1. - epsilon) / tied);
        }
    }
    let redo = rejected(mean, mass, y, retry != 0, width, levels);
    if full && live && lane < width && !redo {
        policy[i] = probability;
    }
    if live && lane == 0 {
        value[row] = if redo { limit } else { mean };
        #[comptime]
        if let ComptimeOption::Some(errors) = status {
            errors[row] = 0;
        }
    }
}
