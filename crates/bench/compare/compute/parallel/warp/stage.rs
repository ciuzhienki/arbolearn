//! Reverse each credit tree in local slot order. Stage the incoming weights once and keep the arithmetic from segments/kernel.rs.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// Store up to 129 credits, 32767 prior units, and 32 actions in 8, 15, and 5 bits. The root ignores the last two fields.
#[cfg_attr(feature = "cuda", cube)]
pub fn pack(count: u32, prior: u32, action: u32) -> u32 {
    count | (prior << 8u32) | (action << 23u32)
}

#[cfg_attr(feature = "cuda", cube)]
pub fn size(word: u32) -> usize {
    (word & 255u32) as usize
}

#[cfg_attr(feature = "cuda", cube)]
pub fn weight(word: u32) -> u32 {
    (word >> 8u32) & 32767u32
}

#[cfg_attr(feature = "cuda", cube)]
pub fn action(word: u32) -> usize {
    (word >> 23u32) as usize
}

#[cfg_attr(feature = "cuda", cube)]
fn solve(start: usize, end: usize, direction: f64, penalty: f64, meta: &[u32], q: &[f64]) -> f64 {
    let mut best = direction * q[start];
    let mut winners = 0u32;
    let mut total = 0u32;
    let mut i = start;
    while i < end {
        let v = direction * q[i];
        let w = weight(meta[i]);
        if v > best {
            best = v;
            winners = 0u32;
        }
        if v == best {
            winners += w;
        }
        total += w;
        i += size(meta[i]);
    }
    let mut d = winners as f64 / total as f64;
    let mut steps = 0u32;
    while d < 1.0_f64 && steps < 48u32 {
        let mut mass = 0.0_f64;
        let mut slope = 0.0_f64;
        let mut x = start;
        while x < end {
            let gap = (best - direction * q[x]) / penalty;
            let p = weight(meta[x]) as f64 / (d + gap);
            mass += p;
            slope += p / (d + gap);
            x += size(meta[x]);
        }
        if mass <= (1.0_f64 + 2e-14_f64) * total as f64 {
            break;
        }
        d = (d + (mass - total as f64) / slope).min(1.0_f64);
        steps += 1u32;
    }
    d
}

// The caller clears the root policy before the first level. One extra word stores the expectation.
#[cfg_attr(feature = "cuda", cube)]
pub fn propagate(
    slot: usize,
    c: f64,
    direction: f64,
    estimate: f64,
    reward: f64,
    meta: &[u32],
    q: &mut [f64],
    policy: &mut [f64],
) -> f64 {
    let count = size(meta[slot]);
    let width = policy.len() - 1;
    let mut v = estimate;
    let mut error = 0.0_f64;
    if count > 1 {
        let start = slot + 1;
        let end = slot + count;
        let penalty = c / ((count - 1) as f64).sqrt();
        let mut i = start;
        let mut best = direction * q[start];
        while i < end {
            best = best.max(direction * q[i]);
            i += size(meta[i]);
        }
        let d = solve(start, end, direction, penalty, meta, &*q);
        let mut total = 0u32;
        let mut weighted = 0.0_f64;
        let mut mass = 0.0_f64;
        let mut child = start;
        while child < end {
            let w = weight(meta[child]);
            let gap = (best - direction * q[child]) / penalty;
            let p = w as f64 / (d + gap);
            mass += p;
            total += w;
            weighted += p * q[child];
            if slot == 0 {
                policy[action(meta[child])] = p;
            }
            child += size(meta[child]);
        }
        error = (mass / total as f64 - 1.0_f64).abs();
        let expected = weighted / mass;
        v = (v + (count - 1) as f64 * expected) / count as f64;
        if slot == 0 {
            for a in 0..width {
                policy[a] /= mass;
            }
            policy[width] = expected;
        }
    }
    if slot > 0 {
        v += reward;
    }
    q[slot] = v;
    error
}
