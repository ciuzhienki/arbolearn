//! Temperature zero selects the tied maxima. Positive temperatures
//! weight slots by a shifted exponential. Both use two passes for
//! ordinary value reads and keep padding out of the expectation.

use super::{accurate, means::active, rank, short};
use cubecl::prelude::*;

#[cube]
pub(super) fn weight(x: f64, peak: f64, t: f64, inverse: f64, #[comptime] greedy: bool) -> f64 {
    if greedy {
        if x == peak { 1.0 } else { 0.0 }
    } else {
        rank::boltzmann_scaled(x, peak, t, inverse)
    }
}

// When the *exact* reciprocal is at least one, an overflowing
// negative difference stays at negative infinity after scaling.
// The two-division fallback would also yield negative infinity.
// Specialize only the register-resident passes so ordinary temperatures
// and very large denominators keep the full recovery path.
#[cube]
pub(super) fn soft(
    x: f64,
    best: f64,
    temperature: f64,
    inverse: f64,
    #[comptime] direct: bool,
) -> f64 {
    if direct {
        ((x - best) * inverse).exp()
    } else {
        rank::boltzmann_scaled(x, best, temperature, inverse)
    }
}

#[cube(launch)]
pub(in crate::cuda::targets) fn weighted(
    width: u32,
    temperature: f64,
    inverse: f64,
    limit: f64,
    q: &[f64],
    critic: &[f64],
    policy: &mut [f64],
    value: &mut [f64],
    mask: ComptimeOption<&[u8]>,
    mut status: ComptimeOption<&mut [u32]>,
    #[comptime] repair: bool,
    #[comptime] paired: bool,
    #[comptime] greedy: bool,
    #[comptime] full: bool,
) {
    let (base, mut pending) = short::pending(&*value, limit, repair);
    while pending != 0 {
        let row = base + pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let start = row * width as usize + UNIT_POS_PLANE as usize;
        let end = (row + 1) * width as usize;
        // Rank keys keep extrema off the FP64 arithmetic pipeline.
        // Convert back before comparing ties so both zeros agree.
        let mut peak = rank::key(-limit);
        let mut first = 0xffff_ffff_u32;
        let mut winners = 0u32;
        let mut invalid = 0u32;
        let mut live = 0u32;
        let mut i = start;
        while i < end {
            let x = q[i];
            if active(mask, i) {
                if greedy {
                    let previous = rank::score(peak);
                    if x > previous {
                        first = i as u32;
                        winners = 1;
                    } else if x == previous {
                        // Includes the first occurrence of -f64::MAX.
                        first = first.min(i as u32);
                        winners += 1;
                    }
                }
                peak = peak.max(rank::key(x));
                #[comptime]
                if let ComptimeOption::Some(_) = status {
                    let payoff = if paired { critic[i] } else { x };
                    live = 1;
                    if !(x.abs() <= limit && payoff.abs() <= limit) {
                        invalid = 1;
                    }
                }
            }
            i += 32;
        }
        let mut done = false;
        #[comptime]
        if let ComptimeOption::Some(ref mut errors) = status {
            let bad = plane_max(invalid);
            let any = plane_max(live);
            let code = if bad != 0 {
                1u32
            } else if any == 0 {
                2u32
            } else {
                0u32
            };
            if UNIT_POS_PLANE == 0 {
                errors[row] = code;
            }
            if code != 0 {
                // Both buffers are transferred along with the status.
                // Initialize even the rows the caller will discard.
                if full {
                    i = start;
                    while i < end {
                        policy[i] = 0.;
                        i += 32;
                    }
                }
                if UNIT_POS_PLANE == 0 {
                    value[row] = 0.;
                }
                done = true;
            }
        }
        let best = rank::score(plane_max(peak));
        // A unique winner uses the critic directly. With a single
        // model, ties also have identical payoffs. Read the first
        // supported slot to preserve the sign of an exact zero.
        if greedy && !done {
            if rank::score(peak) != best {
                winners = 0;
                first = 0xffff_ffff_u32;
            }
            let count = plane_sum(winners);
            if !paired || count == 1 {
                let winner = plane_min(first) as usize;
                if full {
                    i = start;
                    while i < end {
                        let keep = if paired {
                            i == winner
                        } else {
                            active(mask, i) && q[i] == best
                        };
                        policy[i] = if keep { 1.0_f64 / count as f64 } else { 0. };
                        i += 32;
                    }
                }
                if UNIT_POS_PLANE == 0 {
                    value[row] = if paired { critic[winner] } else { q[winner] };
                }
                done = true;
            }
        }
        if !done {
            let mut total = 0.0_f64;
            let mut dot = 0.0_f64;
            let mut low = rank::key(limit);
            let mut high = rank::key(-limit);
            let mut subnormal = 0u32;
            i = start;
            while i < end {
                let x = q[i];
                let mut mass = 0.0_f64;
                if active(mask, i) && x >= -limit {
                    mass = weight(x, best, temperature, inverse, greedy);
                }
                if mass > 0. {
                    let y = if paired { critic[i] } else { x };
                    if !greedy && mass < f64::MIN_POSITIVE {
                        subnormal = 1;
                    }
                    total += mass;
                    dot += fma(mass, y, 0.);
                    let key = rank::key(y);
                    low = low.min(key);
                    high = high.max(key);
                }
                if full {
                    policy[i] = mass;
                }
                i += 32;
            }
            let sum = plane_sum(total);
            // A positive weight can round to zero on division by the
            // total. Only subnormal weights can disappear since the sum
            // is bounded by the u32 row width. Recheck the actual support
            // before choosing a scale or preserving an exact constant.
            let sparse = plane_max(subnormal) != 0;
            if sparse {
                low = rank::key(limit);
                high = rank::key(-limit);
                i = start;
                while i < end {
                    let x = q[i];
                    if active(mask, i) && x >= -limit {
                        let mass = weight(x, best, temperature, inverse, greedy);
                        if mass / sum > 0. {
                            let y = if paired { critic[i] } else { x };
                            let key = rank::key(y);
                            low = low.min(key);
                            high = high.max(key);
                        }
                    }
                    i += 32;
                }
            }
            let minimum = rank::score(plane_min(low));
            let maximum = rank::score(plane_max(high));
            let mut mean = plane_sum(dot) / sum;
            // Use the same normalized probabilities for value-only and
            // full output, including weights rounded all the way to zero.
            let redo =
                (sparse && minimum != maximum) || accurate::needed(mean, minimum, maximum, width);
            if full || redo {
                let mut exact = accurate::start();
                let mut again = true;
                while again {
                    i = start;
                    while i < end {
                        let mut p = 0.0_f64;
                        if full {
                            p = policy[i];
                            if exact.bit == 0 {
                                p /= sum;
                                policy[i] = p;
                            }
                        } else {
                            let x = q[i];
                            if active(mask, i) && x >= -limit {
                                p = weight(x, best, temperature, inverse, greedy) / sum;
                            }
                        }
                        if redo && p > 0. {
                            let y = if paired { critic[i] } else { q[i] };
                            accurate::add(&mut exact, p, y);
                        }
                        i += 32;
                    }
                    again = false;
                    if redo {
                        accurate::advance(&mut exact);
                        again = accurate::more(exact);
                    }
                }
                if redo {
                    mean = accurate::result(exact);
                }
            }
            if UNIT_POS_PLANE == 0 {
                let mut result = if minimum == maximum { minimum } else { mean };
                if minimum == 0. && maximum == 0. {
                    // Preserve the sign of the first positive-mass payoff.
                    // Only lane zero reaches this serial tie break.
                    i = start;
                    while i < end {
                        let x = q[i];
                        let mut supported = false;
                        if active(mask, i) && x >= -limit {
                            supported = weight(x, best, temperature, inverse, greedy) / sum > 0.;
                        }
                        if supported {
                            result = if paired { critic[i] } else { q[i] };
                            break;
                        }
                        i += 1;
                    }
                } else if result.abs() <= limit {
                    result = f64::min(maximum, f64::max(minimum, result));
                }
                value[row] = result;
            }
        }
    }
}
