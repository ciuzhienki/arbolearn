//! Reproducible leaf simulations for [compiled models](crate::Dynamics)
//! and [batched callbacks](crate::BatchedModel). These functions run
//! both in ordinary Rust and in a CUDA model. Each draw returns the
//! **sample first** and the updated state second.
//!
//! `stream` keys a leaf by its original batch row and visit. On a bounded
//! search the library supplies the global [`Request::row`](crate::Request::row).
//! When submitting separate searches yourself, use a stable application
//! row ID if the results should survive reordering. Pass a fresh
//! [`crate::Config::rollout_seed`] per search to draw different samples
//! with the same model. Root Gumbel noise has its own configuration.
//!
//! ```
//! use arbolearn_device::rollout::{stream, index, unit};
//! let state = stream(7, 124, 32);
//! let (slot, state) = index(state, 3);
//! let (u, _) = unit(state);
//! assert!(slot < 3 && u > 0. && u < 1.);
//! ```
//!
//! Search stores one prediction per expanded edge. Reusing a random
//! value estimate on that edge is different from averaging stochastic
//! transitions. Represent distinct outcomes by a [chance node](crate::Recurrent::with_chance).
//! A 32-bit state is intended for short simulations. Different keys can
//! collide and do not guarantee disjoint sequences.

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

#[cfg_attr(feature = "cuda", cube)]
fn advance(state: u32) -> u32 {
    (state as u64 * 747796405u64 + 2891336453u64) as u32
}

// PCG RXS-M-XS, with explicit narrowing for matching arithmetic in debug CPU builds and CUDA.
#[cfg_attr(feature = "cuda", cube)]
fn permute(state: u32) -> u32 {
    let x = (state >> ((state >> 28u32) + 4u32)) ^ state;
    let word = (x as u64 * 277803737u64) as u32;
    (word >> 22u32) ^ word
}

/// Per-row Gumbel seed for an indexed search. Set [`crate::Root::seed`]
/// to this value to reproduce the random words of the corresponding
/// device decision. Index every turn, even on a lane with no actions.
#[must_use]
pub const fn root_seed(seed: u64, turn: u32, row: u32) -> u64 {
    seed ^ ((turn as u64) << 32) ^ (row as u64)
}

/// Per-decision simulation seed. Pass as [`crate::Config::rollout_seed`]
/// before creating streams for that turn's rows and visits.
#[must_use]
pub const fn turn_seed(seed: u32, turn: u32) -> u32 {
    seed ^ turn
}

/// Initial state for one expansion. The row must fit in 32 bits, as
/// required for a device search. Use `u32::MAX` as the visit index for
/// a prediction made before the first search visit.
#[cfg_attr(feature = "cuda", cube)]
pub fn stream(seed: u32, row: usize, visit: u32) -> u32 {
    let key = permute(advance(seed ^ permute(advance(row as u32))));
    permute(advance(key ^ visit))
}

/// Draw one [PCG RXS-M-XS](https://www.pcg-random.org/paper.html) word.
#[cfg_attr(feature = "cuda", cube)]
pub fn word(state: u32) -> (u32, u32) {
    let next = advance(state);
    (permute(next), next)
}

/// A uniform draw at the midpoint of one of 2^32 equal bins in (0, 1).
/// The half and the power-of-two scale are both exact in double precision.
#[cfg_attr(feature = "cuda", cube)]
pub fn unit(state: u32) -> (f64, u32) {
    let (sample, next) = word(state);
    ((sample as f64 + 0.5_f64) / 4294967296.0_f64, next)
}

/// Uniform index below `count` using [multiply-high with rejection](https://lemire.me/en/publication/arxiv1805/).
/// For an empty set, return the sentinel `0` and the unchanged state.
/// Check for an empty set before using the result as an array index.
#[cfg_attr(feature = "cuda", cube)]
pub fn index(state: u32, count: u32) -> (u32, u32) {
    let n = count as u64;
    let mut next = state;
    let mut product = 0u64;
    if count != 0 {
        next = advance(next);
        product = permute(next) as u64 * n;
        if (product as u32) < count {
            let threshold = (1u64 << 32u64) % n;
            while (product as u32) < threshold as u32 {
                next = advance(next);
                product = permute(next) as u64 * n;
            }
        }
    }
    ((product >> 32u64) as u32, next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_streams_preserve_the_original_playout_sequences() {
        assert_eq!(word(0), (129708002, 2891336453));
        assert_eq!(word(u32::MAX), (3861530882, 2143540048));
        assert_eq!(stream(7, 124, 32), 115494324);
        assert_eq!(stream(987, 1511, u32::MAX), 2311369642);
        assert_eq!(word(449710063), (0, 0));
        assert_eq!(unit(449710063), (0.5 / 4294967296., 0));
        assert_eq!(index(449710063, 3), index(0, 3));
        assert_eq!(index(449710063, 8), (0, 0));
        assert_eq!(index(123, 0), (0, 123));
    }

    #[test]
    fn wide_intervals_consume_exactly_the_accepted_words() {
        for n in [1, 3, 63, 128, 65537, (1 << 31) + 1, u32::MAX] {
            let threshold = n.wrapping_neg() % n;
            let mut seed = 0u32;
            for _ in 0..1024 {
                let (actual, after) = index(seed, n);
                let (u, _) = unit(seed);
                assert!(u > 0. && u < 1.);
                loop {
                    let (draw, next) = word(seed);
                    seed = next;
                    let product = u64::from(n) * u64::from(draw);
                    if (product as u32) >= threshold {
                        assert_eq!(actual, (product >> 32) as u32);
                        assert!(actual < n);
                        assert_eq!(after, seed);
                        break;
                    }
                }
            }
        }
    }
}
