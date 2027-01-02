//! Allocation of a packet of visits among the edges of one node.
//!
//! An allocator turns per-edge marginal scores into integer increments that sum to the packet size, as `docs/design/details/water-filling.md` derives. When the marginals of each edge do not increase with the units it already received in the packet, and do not depend on other edges, the greedy rule that gives each unit to the largest next marginal assigns the `k` largest marginals overall; [`Waterfill::assign`] uses a tournament tree, a direct split for two edges, or a threshold search for large packets. Ties go to the lower edge index, which favors the higher prior because edges are sorted by prior.

// Common progressive widening budget before support limits, retries, and outstanding requests. Only completed selections count here.
#[inline]
pub(crate) fn sqrt_width(completed: u64) -> u64 {
    1 + completed.isqrt()
}

mod _gumbel;
mod _halving;
mod _index;
mod _noise;
#[cfg(test)]
mod _reference;
mod _regularized;
mod _tracker;
mod _waterfill;

pub(crate) use _gumbel::{
    Extrema, Mixture, improve_touched, mixed_value_wide, rescaler, scaled_difference,
    track_improved_wide, track_pair,
};
pub use _gumbel::{Sigma, Touched, improved_policy, mixed_value, rescale, track_improved};
pub(crate) use _halving::{Passes, Rounds, eliminate, full_rounds, phases};
pub use _halving::{candidate_limit, considered_visits, phases as halving_phases};
pub(crate) use _index::Index;
pub use _index::{puct_marginal, uct_marginal};
pub use _noise::PairedExploration;
pub(crate) use _noise::Residuals;
pub(crate) use _regularized::regularize;
pub use _tracker::{deficits, track, track_threshold};
pub use _waterfill::Waterfill;
