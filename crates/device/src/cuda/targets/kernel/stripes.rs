//! Resident Boltzmann policies. Retain the selector and then the
//! unnormalized weights in the same per-lane array. Each lane sees
//! exactly the same entries in the same order as the general reduction.

use super::{accurate, peaks, rank};
use cubecl::prelude::*;

// Match the general reduction, including exact signed zeros and
// rechecking the support after normalizing a subnormal weight.
#[cube]
fn decision(mean: f64, minimum: f64, maximum: f64, sparse: u32, width: u32) -> (bool, f64) {
    let retry = sparse != 0
        || (minimum == 0. && maximum == 0.)
        || accurate::needed(mean, minimum, maximum, width);
    let result = if minimum == maximum {
        minimum
    } else {
        f64::min(maximum, f64::max(minimum, mean))
    };
    (retry, result)
}

// We only need to know if the clamp changes a normal mean. For
// each end of the range one lane suffices. The lane with the largest
// absolute payoff must still test the cancellation bound. Fall back to
// the exact kernel if any mass is subnormal, or on a zero, an extreme
// value, a nonfinite mean or a possible clamp. All lanes participate.
#[cube]
fn retry(mean: f64, low: f64, high: f64, sparse: u32, width: u32) -> bool {
    let paid = low <= high;
    let risk = paid && accurate::sensitive(mean, f64::max(low.abs(), high.abs()), width);
    let lower = plane_ballot(paid && low <= mean);
    let upper = plane_ballot(paid && high >= mean);
    let bad = plane_ballot(risk || sparse != 0);
    lower.extract(0usize) == 0 || upper.extract(0usize) == 0 || bad.extract(0usize) != 0
}

#[cube(launch)]
pub(in crate::cuda::targets) fn tiled(
    width: u32,
    temperature: f64,
    inverse: f64,
    limit: f64,
    q: &[f64],
    critic: &[f64],
    policy: &mut [f64],
    value: &mut [f64],
    #[comptime] stripes: usize,
    #[comptime] direct: bool,
) {
    let row = ABSOLUTE_POS / 32;
    if row < value.len() {
        let first = row * width as usize;
        let mut cache = Array::<f64>::new(stripes);
        let mut peak = rank::key(-limit);
        #[unroll]
        for k in 0..stripes {
            let slot = UNIT_POS_PLANE as usize + k * 32;
            let mut x = -limit;
            if slot < width as usize {
                x = q[first + slot];
            }
            peak = peak.max(rank::key(x));
            cache[k] = x;
        }
        let best = rank::score(plane_max(peak));
        let mut total = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut low = limit;
        let mut high = -limit;
        let mut tiny = 0u32;
        #[unroll]
        for k in 0..stripes {
            let slot = UNIT_POS_PLANE as usize + k * 32;
            let x = cache[k];
            let mut mass = 0.0_f64;
            // Validated resident selectors mark padding as -infinity.
            // A live score can equal the lowest finite number.
            if slot < width as usize && x >= -limit {
                mass = peaks::soft(x, best, temperature, inverse, direct);
                if mass > 0. {
                    let y = critic[first + slot];
                    if mass < f64::MIN_POSITIVE {
                        tiny = 1;
                    }
                    low = f64::min(low, y);
                    high = f64::max(high, y);
                    total += mass;
                    dot += fma(mass, y, 0.);
                }
            }
            cache[k] = mass;
        }
        let sum = plane_sum(total);
        let mean = plane_sum(dot) / sum;
        let redo = retry(mean, low, high, tiny, width);
        if !redo {
            #[unroll]
            for k in 0..stripes {
                let slot = UNIT_POS_PLANE as usize + k * 32;
                if slot < width as usize {
                    policy[first + slot] = cache[k] / sum;
                }
            }
        }
        if UNIT_POS_PLANE == 0 {
            value[row] = if redo { limit } else { mean };
        }
    }
}

// For very few wide rows a single warp per row cannot hide the
// exponential latency. Let eight warps prepare the masses in parallel,
// then fold in the original lane order before parallel normalization.
// A single block owns every slot of one row, including the retry flag.
#[cube(launch)]
pub(in crate::cuda::targets) fn wide_soft(
    width: u32,
    temperature: f64,
    inverse: f64,
    limit: f64,
    q: &[f64],
    critic: &[f64],
    policy: &mut [f64],
    value: &mut [f64],
    #[comptime] stripes: usize,
    #[comptime] direct: bool,
) {
    let row = ABSOLUTE_POS / 256;
    let first = row * width as usize;
    let thread = ABSOLUTE_POS % 256;
    let lane = UNIT_POS_PLANE as usize;
    let mut peaks_per_warp: Shared<[u64]> = Shared::new_slice(8usize);
    let mut masses: Shared<[f64]> = Shared::new_slice(stripes * 256);
    let mut values: Shared<[f64]> = Shared::new_slice(stripes * 256);
    let mut scale: Shared<[f64]> = Shared::new_slice(1usize);
    let mut cache = Array::<f64>::new(stripes);
    let mut peak = rank::key(-limit);
    #[unroll]
    for k in 0..stripes {
        let slot = thread + 256 * k;
        let x = if slot < width as usize {
            q[first + slot]
        } else {
            -limit
        };
        peak = peak.max(rank::key(x));
        cache[k] = x;
    }
    let partial = plane_max(peak);
    if lane == 0 {
        peaks_per_warp[thread / 32] = partial;
    }
    sync_cube();
    let key = if lane < 8 {
        peaks_per_warp[lane]
    } else {
        rank::key(-limit)
    };
    let best = rank::score(plane_max(key));
    #[unroll]
    for k in 0..stripes {
        let slot = thread + 256 * k;
        let x = cache[k];
        let mut mass = 0.0_f64;
        let mut y = 0.0_f64;
        if slot < width as usize && x >= -limit {
            mass = peaks::soft(x, best, temperature, inverse, direct);
            y = critic[first + slot];
        }
        cache[k] = mass;
        masses[slot] = mass;
        values[slot] = y;
    }
    sync_cube();
    if thread < 32 {
        let mut total = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut low = rank::key(limit);
        let mut high = rank::key(-limit);
        let mut tiny = 0u32;
        let mut slot = lane;
        while slot < width as usize {
            let mass = masses[slot];
            if mass > 0. {
                let y = values[slot];
                if mass < f64::MIN_POSITIVE {
                    tiny = 1;
                }
                let key = rank::key(y);
                low = low.min(key);
                high = high.max(key);
                total += mass;
                dot += fma(mass, y, 0.);
            }
            slot += 32;
        }
        let sum = plane_sum(total);
        let minimum = rank::score(plane_min(low));
        let maximum = rank::score(plane_max(high));
        let mean = plane_sum(dot) / sum;
        let sparse = plane_max(tiny);
        if lane == 0 {
            let (retry, result) = decision(mean, minimum, maximum, sparse, width);
            scale[0] = if retry { 0. } else { sum };
            value[row] = if retry { limit } else { result };
        }
    }
    sync_cube();
    let sum = scale[0];
    if sum > 0. {
        #[unroll]
        for k in 0..stripes {
            let slot = thread + 256 * k;
            if slot < width as usize {
                policy[first + slot] = cache[k] / sum;
            }
        }
    }
}
