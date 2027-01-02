//! One warp per independent row. Each lane owns its temporary slots.

#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

use cubecl::prelude::*;

use crate::kernel::rank;

// Small k needs at most k scans. Binary selection bounds the cost for larger ranks.
#[cube]
fn threshold(q: &[f64], start: usize, end: usize, peak: f64, k: u32, limit: f64) -> f64 {
    if k <= 8 {
        let mut cutoff = peak;
        let mut remaining = k;
        while remaining > 1 {
            let mut next = -limit;
            let mut tied = 0u32;
            let mut i = start;
            while i < end {
                let x = q[i];
                if x < cutoff {
                    next = f64::max(next, x);
                }
                if x == cutoff {
                    tied += 1;
                }
                i += 32;
            }
            let count = plane_sum(tied);
            if remaining <= count {
                remaining = 1;
            } else {
                cutoff = plane_max(next);
                remaining -= count;
            }
        }
        cutoff
    } else {
        let mut prefix = 0u64;
        for step in 0..64u32 {
            let bit = 1u64 << (63u64 - step as u64);
            let trial = prefix | bit;
            let mut above = 0u32;
            let mut i = start;
            while i < end {
                if rank::key(q[i]) >= trial {
                    above += 1;
                }
                i += 32;
            }
            if plane_sum(above) >= k {
                prefix = trial;
            }
        }
        rank::score(prefix)
    }
}

// The cutoff is the highest score for epsilon exploration and
// the last eligible score retained by a top-k decision.
#[cube]
fn share(x: f64, cutoff: f64, uniform: f64, extra: f64, #[comptime] mode: u32) -> f64 {
    let mut p = 0.0_f64;
    if x >= -f64::MAX {
        if comptime![mode == 1] {
            p = uniform;
            if x == cutoff {
                p += extra;
            }
        } else if x > cutoff {
            p = uniform;
        } else if x == cutoff {
            p = extra;
        }
    }
    p
}

// Tied maxima have the same payoff on a single table. With a separate
// critic, only first-maximum selection can skip the expectation pass.
#[cube(launch)]
pub(super) fn maximum(
    width: u32,
    masked: f64,
    q: &[f64],
    critic: &[f64],
    order: &[u32],
    value: &mut [f64],
    policy: ComptimeOption<&mut [f64]>,
    #[comptime] select: bool,
    #[comptime] indexed: bool,
) {
    let row = ABSOLUTE_POS / 32;
    if row < value.len() {
        let base = row * width as usize;
        let mut i = base + UNIT_POS_PLANE as usize;
        let end = base + width as usize;
        let mut best = masked;
        let mut first = width;
        while i < end {
            let x = q[i];
            if select && x > best {
                first = if indexed { order[i] } else { (i - base) as u32 };
            }
            best = f64::max(best, x);
            i += 32;
        }
        let result = plane_max(best);
        if select {
            if best != result {
                first = 0xffff_ffff_u32;
            }
            first = plane_min(first);
            // Compaction preserves the original slot modulo the packed width.
            // Break ties before mapping the winning slot back to its lane.
            if indexed {
                first &= width - 1;
            }
        }
        // A one-hot policy needs only the first slot. Do not scan Q
        // again or average payoffs on the other tied slots.
        #[comptime]
        if let ComptimeOption::Some(p) = policy {
            i = base + UNIT_POS_PLANE as usize;
            while i < end {
                p[i] = if i == base + first as usize { 1. } else { 0. };
                i += 32;
            }
        }
        if UNIT_POS_PLANE == 0 {
            // Every row has a finite eligible score. Padding is negative
            // infinity, strictly below even the least finite input.
            value[row] = if select {
                critic[base + first as usize]
            } else {
                let mut v = result;
                if v == 0. {
                    // The warp reduction can keep either sign of a zero tie.
                    i = base;
                    while i < end {
                        if q[i] == 0. {
                            v = q[i];
                            break;
                        }
                        i += 1;
                    }
                }
                v
            };
        }
    }
}

mod accurate;
mod means;
pub(super) mod ordered;
mod peaks;
mod short;
mod stripes;
pub(super) use means::average;
pub(super) use peaks::weighted;
pub(super) use short::{blocks, narrow, reprice};
pub(super) use stripes::{tiled, wide_soft};

#[cube(launch)]
pub(super) fn reduce(
    width: u32,
    parameter: f64,
    k: u32,
    limit: f64,
    full: u32,
    q: &[f64],
    critic: &[f64],
    policy: &mut [f64],
    value: &mut [f64],
    #[comptime] paired: bool,
    #[comptime] mode: u32,
) {
    let row = ABSOLUTE_POS / 32;
    if row < value.len() {
        let start = row * width as usize + UNIT_POS_PLANE as usize;
        let end = (row + 1) * width as usize;
        let mut i = start;
        let mut peak = -limit;
        let mut live = 0u32;
        while i < end {
            let x = q[i];
            peak = f64::max(peak, x);
            if comptime![mode == 1] && x >= -limit {
                live += 1;
            }
            i += 32;
        }
        let best = plane_max(peak);
        let eligible = plane_sum(live) as f64;
        let cutoff = if comptime![mode == 3] {
            threshold(q, start, end, best, k, limit)
        } else {
            best
        };
        let mut ties = 0u32;
        let mut better = 0u32;
        i = start;
        while i < end {
            let x = q[i];
            if x == cutoff {
                ties += 1;
            }
            if x > cutoff {
                better += 1;
            }
            i += 32;
        }
        let tied = plane_sum(ties) as f64;
        let above = plane_sum(better);
        let mut uniform = 0.0_f64;
        let mut exploit = 0.0_f64;
        if comptime![mode == 1] {
            uniform = parameter / eligible;
            exploit = (1.0 - parameter) / tied;
        } else if comptime![mode == 3] {
            uniform = 1.0 / k as f64;
            exploit = (k - above) as f64 / tied / k as f64;
        }
        let mut expected = 0.0_f64;
        let mut low = limit;
        let mut high = -limit;
        i = start;
        while i < end {
            let x = q[i];
            let p = share(x, cutoff, uniform, exploit, mode);
            if p > 0. {
                let payoff = if paired { critic[i] } else { x };
                low = f64::min(low, payoff);
                high = f64::max(high, payoff);
                expected += p * payoff;
            }
            if full != 0 {
                policy[i] = p;
            }
            i += 32;
        }
        let mut mean = plane_sum(expected);
        let minimum = plane_min(low);
        let maximum = plane_max(high);
        if accurate::needed(mean, minimum, maximum, width) {
            let mut sum = accurate::start();
            while accurate::more(sum) {
                i = start;
                while i < end {
                    let x = q[i];
                    let p = share(x, cutoff, uniform, exploit, mode);
                    if p > 0. {
                        let payoff = if paired { critic[i] } else { x };
                        accurate::add(&mut sum, p, payoff);
                    }
                    i += 32;
                }
                accurate::advance(&mut sum);
            }
            mean = accurate::result(sum);
        }
        if UNIT_POS_PLANE == 0 {
            let mut result = if minimum == maximum { minimum } else { mean };
            if minimum == 0. && maximum == 0. {
                i = start;
                while i < end {
                    let x = q[i];
                    if share(x, cutoff, uniform, exploit, mode) > 0. {
                        result = if paired { critic[i] } else { x };
                        break;
                    }
                    i += 1;
                }
            }
            value[row] = result;
        }
    }
}

// Apply an independent critic to a fixed policy, using the same numerical range as reduce. Masked critic slots contain negative infinity.
#[cube(launch)]
pub(super) fn evaluate(
    width: u32,
    limit: f64,
    policy: &[f64],
    scores: &[f64],
    value: &mut [f64],
    status: &mut [u32],
    #[comptime] repair: bool,
) {
    let (base, mut pending) = short::pending(&*value, limit, repair);
    while pending != 0 {
        let row = base + pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let start = row * width as usize + UNIT_POS_PLANE as usize;
        let end = (row + 1) * width as usize;
        let mut total = 0.0_f64;
        let mut low = limit;
        let mut high = -limit;
        let mut invalid = 0u32;
        let mut expected = 0.0_f64;
        let mut i = start;
        while i < end {
            let p = policy[i];
            if p > 0. {
                total += p;
                let q = scores[i];
                if q.abs() <= limit {
                    low = f64::min(low, q);
                    high = f64::max(high, q);
                    expected += p * q;
                } else {
                    invalid = 1;
                }
            }
            i += 32;
        }
        let mut mass = plane_sum(total);
        let missing = plane_max(invalid);
        let minimum = plane_min(low);
        let maximum = plane_max(high);
        let dot = plane_sum(expected);
        let mut mean = if mass != 1. { dot / mass } else { dot };
        let sensitive = accurate::needed(mean, minimum, maximum, width);
        if missing == 0 && (sensitive || ordered::verify(mass, width)) {
            // Use the same divisor for the acceptance check and the backup.
            mass = ordered::sum(policy, row * width as usize, end);
            mean = dot / mass;
        }
        if missing == 0 && (mass - 1.).abs() <= 1e-10 && sensitive {
            let mut sum = accurate::start();
            while accurate::more(sum) {
                i = start;
                while i < end {
                    let p = policy[i];
                    if p > 0. {
                        accurate::add(&mut sum, p / mass, scores[i]);
                    }
                    i += 32;
                }
                accurate::advance(&mut sum);
            }
            mean = accurate::result(sum);
        }
        if UNIT_POS_PLANE == 0 {
            let mut result = if minimum == maximum { minimum } else { mean };
            if minimum == 0. && maximum == 0. {
                i = start;
                while i < end {
                    if policy[i] > 0. {
                        result = scores[i];
                        break;
                    }
                    i += 1;
                }
            }
            value[row] = result;
            if missing > 0 || (mass - 1.).abs() > 1e-10 {
                status[row] = 0;
            } else if result.abs() <= limit {
                status[row] = 1;
            } else {
                status[row] = u32::MAX;
            }
        }
    }
}
