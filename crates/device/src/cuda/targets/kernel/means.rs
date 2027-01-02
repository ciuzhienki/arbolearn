//! Compute means and check fresh inputs in the same pass.

use super::{accurate, rank, short};
use crate::kernel::precise;
use cubecl::prelude::*;

#[cube]
pub(super) fn active(mask: ComptimeOption<&[u8]>, i: usize) -> bool {
    #[comptime]
    match mask {
        ComptimeOption::Some(m) => m[i] != 0u8,
        ComptimeOption::None => true,
    }
}

#[cube]
pub(super) fn exploration(x: f64, top: f64, uniform: f64, exploit: f64) -> f64 {
    if x == top { uniform + exploit } else { uniform }
}

// Visits and epsilon exploration both admit a ratio of unnormalized sums.
// A paired epsilon read first finds the selector peak. An extra pass writes
// a requested policy or recomputes a difficult row with bounded factors.
#[cube(launch)]
pub(in crate::cuda::targets) fn average(
    width: u32,
    epsilon: f64,
    limit: f64,
    q: &[f64],
    critic: &[f64],
    visits: &[u32],
    policy: &mut [f64],
    value: &mut [f64],
    mask: ComptimeOption<&[u8]>,
    mut status: ComptimeOption<&mut [u32]>,
    #[comptime] repair: bool,
    #[comptime] counted: bool,
    #[comptime] paired: bool,
    #[comptime] full: bool,
) {
    let (base, mut pending) = short::pending(&*value, limit, repair);
    while pending != 0 {
        let row = base + pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let start = row * width as usize + UNIT_POS_PLANE as usize;
        let end = (row + 1) * width as usize;
        let mut invalid = 0u32;
        let mut visits_sum = 0u64;
        let mut eligible = 0u32;
        let mut dot = 0.0_f64;
        let mut best = rank::key(-limit);
        let mut ties = 0u32;
        let mut winners = 0.0_f64;
        // The integer order retains every finite bit, including
        // subnormals. Keep the range scan off the FP64 pipeline.
        let mut low = rank::key(limit);
        let mut high = rank::key(-limit);
        let mut i = start;
        // Reduce the selector before accumulating a paired critic. Then
        // each lane only needs an equality test, with no running maximum
        // or conditional reset of the accumulated winners.
        if !counted && (paired || full) {
            while i < end {
                if active(mask, i) {
                    best = best.max(rank::key(q[i]));
                }
                i += 32;
            }
            best = plane_max(best);
            i = start;
        }
        let selector = rank::score(best);
        while i < end {
            let x = q[i];
            let mut n = 1u32;
            if counted {
                n = visits[i];
            }
            let payoff = if paired { critic[i] } else { x };
            let enabled = active(mask, i);
            // Validation includes unvisited eligible slots. With prepared
            // tables the status output is absent and padding is -infinity.
            let mut include = enabled && n > 0;
            #[comptime]
            if let ComptimeOption::Some(_) = status {
                let finite = x.abs() <= limit && payoff.abs() <= limit;
                if enabled && !finite {
                    invalid = 1;
                }
            } else {
                include = include && x >= -limit;
            }
            if include {
                let key = rank::key(payoff);
                low = low.min(key);
                high = high.max(key);
                if counted {
                    visits_sum += n as u64;
                    // Round both products independently. Contracting only
                    // the second term into the sum leaves a residual for
                    // symmetric payoffs that share a lane.
                    dot += fma(n as f64, payoff, 0.);
                } else {
                    eligible += 1;
                    dot += payoff;
                    if (paired || full) && x == selector {
                        ties += 1;
                        winners += payoff;
                    }
                }
            }
            i += 32;
        }
        // Both counts fit exactly because the width and every visit
        // count fit in u32. Round once after the cross-lane reduction.
        let mut mass = 0u64;
        if counted {
            mass = plane_sum(visits_sum);
        }
        let total = if counted {
            mass as f64
        } else {
            plane_sum(eligible) as f64
        };
        let mut done = false;
        #[comptime]
        if let ComptimeOption::Some(ref mut errors) = status {
            let bad = plane_max(invalid);
            let code = if bad != 0 {
                1u32
            } else if total == 0. {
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
        if !done {
            let minimum = rank::score(plane_min(low));
            let maximum = rank::score(plane_max(high));
            let mut mean = plane_sum(dot) / total;
            let mut top = -limit;
            let mut tied = 1.0_f64;
            if !counted {
                // A single-table value only needs the largest payoff. Reuse
                // the range check and leave ties to the rare recovery pass.
                top = maximum;
                if paired || full {
                    top = selector;
                    tied = plane_sum(ties) as f64;
                }
                let exploit = if paired {
                    plane_sum(winners) / tied
                } else {
                    top
                };
                mean = epsilon * mean + (1. - epsilon) * exploit;
            }
            // When the ratio is ill-conditioned, preserve integer visit
            // weights through cancellation. Exploration uses the actual
            // probabilities returned to the caller.
            let redo = accurate::needed(mean, minimum, maximum, width);
            if full || redo {
                if !counted && !paired && !full {
                    i = start;
                    while i < end {
                        if active(mask, i) && q[i] == top {
                            ties += 1;
                        }
                        i += 32;
                    }
                    tied = plane_sum(ties) as f64;
                }
                let mut uniform = 0.0_f64;
                let mut exploit = 0.0_f64;
                if !counted {
                    uniform = epsilon / total;
                    exploit = (1. - epsilon) / tied;
                }
                // Write a complete row once. Keep the ordinary path out of
                // the multi-pass integer reduction, including its loop state.
                if full {
                    // Even the largest u32 row of u32 counts rounds below 2^64.
                    let wide = total as u64 != mass;
                    i = start;
                    while i < end {
                        let x = q[i];
                        let mut p = 0.0_f64;
                        if active(mask, i) && x >= -limit {
                            p = if counted {
                                if wide {
                                    precise::visit_probability(visits[i], mass)
                                } else {
                                    visits[i] as f64 / total
                                }
                            } else {
                                exploration(x, top, uniform, exploit)
                            };
                        }
                        policy[i] = p;
                        i += 32;
                    }
                }
                if redo {
                    // The denominator of a visit policy is common to every
                    // term. Use the original integer count, even on value-only
                    // reads, and divide the exact numerator only at the end.
                    let mut sum = accurate::start();
                    while accurate::more(sum) {
                        i = start;
                        while i < end {
                            let x = q[i];
                            if active(mask, i) && x >= -limit {
                                let factor = if counted {
                                    visits[i] as f64
                                } else {
                                    exploration(x, top, uniform, exploit)
                                };
                                if factor > 0. {
                                    let payoff = if paired { critic[i] } else { x };
                                    accurate::add(&mut sum, factor, payoff);
                                }
                            }
                            i += 32;
                        }
                        accurate::advance(&mut sum);
                    }
                    mean = if counted {
                        accurate::ratio(sum, mass)
                    } else {
                        accurate::result(sum)
                    };
                }
            }
            if UNIT_POS_PLANE == 0 {
                let mut result = if minimum == maximum { minimum } else { mean };
                if minimum == 0. && maximum == 0. {
                    // Preserve the sign of the first positive-mass payoff.
                    // Only lane zero reaches this serial tie break.
                    i = start;
                    while i < end {
                        let mut supported = active(mask, i) && q[i] >= -limit;
                        if counted {
                            supported = supported && visits[i] != 0;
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
