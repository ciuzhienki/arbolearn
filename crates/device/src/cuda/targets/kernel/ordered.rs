//! Validation follows arbolearn::root::decision_mass_with_tolerance, including
//! the 2^16 slot boundaries. Uncertain parallel sums use the same order.

use cubecl::prelude::*;

const BLOCK: usize = 1 << (u32::BITS / 2);

#[cube]
pub(in crate::cuda::targets) fn end(first: usize, limit: usize) -> usize {
    first + (limit - first).min(BLOCK)
}

// Even for a short row, summing by lane can cross the tolerance when
// adding the same probabilities in slot order would not, or vice versa.
// Cover both reductions' rounding errors near unit mass. Very wide rows
// also need the canonical divisor when computing the policy value.
#[cube]
pub(super) fn verify(total: f64, width: u32) -> bool {
    let distance = (total - 1.).abs();
    let error = (width as f64 + 1.) * (2. * f64::EPSILON);
    width as usize > BLOCK || (distance - 1e-10).abs() <= error
}

// All lanes participate. Each lane reads one contiguous group. Share
// the partials in increasing order, preserving the CPU's final rounding.
#[cube]
pub(super) fn sum(policy: &[f64], first: usize, limit: usize) -> f64 {
    let lane = UNIT_POS_PLANE as usize;
    let mut start = first;
    let mut mass = 0.0_f64;
    while start < limit {
        let count = ((limit - start - 1) / BLOCK + 1).min(32);
        let mut part = 0.0_f64;
        if lane < count {
            let begin = start + lane * BLOCK;
            let stop = end(begin, limit);
            let mut i = begin;
            while i < stop {
                part += policy[i];
                i += 1;
            }
        }
        for i in 0..count {
            mass += plane_shuffle(part, i as u32);
        }
        start += (limit - start).min(32 * BLOCK);
    }
    mass
}
