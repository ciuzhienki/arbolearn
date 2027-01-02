//! Control the allocation and simulator draws at a generated root independently.

use super::{Error, Rng, Widening};
use crate::rng::mix64;
use crate::root::SampleTotal;

mod halving;
pub(crate) use halving::Halving;
pub use halving::{Finalists, HalvingBudget, HalvingRequest, HalvingRoot};

/// Exact root sums for repeated rounds. The first observation already
/// lives in the arm. Grow only on revisits, never from the requested width.
#[derive(Default)]
pub(crate) struct RoundSums(Vec<Option<SampleTotal>>);

impl RoundSums {
    /// Summarize a scheduled draw. Between comparisons the arm holds
    /// the first sample or last cached mean. A read during a round must
    /// consult the total too. Constant arms need no additional storage.
    #[inline]
    pub(crate) fn observe(
        &mut self,
        slot: usize,
        visits: &mut u32,
        mean: &mut f64,
        sample: f64,
        cache: bool,
    ) {
        let n = *visits;
        *visits += 1;
        if n == 0 {
            *mean = sample + 0.;
            return;
        }
        let sum = match self.0.get_mut(slot) {
            Some(Some(sum)) => sum,
            _ if *mean == sample => return,
            _ => self.start(slot, *mean),
        };
        sum.add(u64::from(n), sample);
        if cache {
            *mean = sum.mean(u64::from(*visits));
        }
    }

    // First deviation from a constant prefix. This path grows only to
    // a slot that has already been materialized by the caller.
    #[inline(never)]
    #[allow(
        clippy::indexing_slicing,
        reason = "grown through this observed slot below"
    )]
    fn start(&mut self, slot: usize, initial: f64) -> &mut SampleTotal {
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        self.0[slot].insert(SampleTotal::Repeated(initial))
    }

    #[cfg(feature = "rl")]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub(crate) fn read(&self, slot: usize, visits: u32, cached: f64) -> f64 {
        self.0
            .get(slot)
            .and_then(Option::as_ref)
            .map_or(cached, |x| x.mean(u64::from(visits)))
    }
}

/// How to seed fresh outcomes of a root action. Other decisions always sample
/// in request order. This setting leaves the proposal stream alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scenarios {
    /// Advance one stream per tree for each new simulator request.
    #[default]
    Sequential,
    /// The kth fresh outcome of a slot gets the same seed across runs, even
    /// when another allocation visits the slots in a different order.
    BySlot,
    /// All root slots share their kth simulator seed. Useful for comparing
    /// policies on the same initial states. Noise may cancel or reinforce
    /// depending on how the simulator uses its draws. Adaptive selection may
    /// still leave unequal sample counts.
    Shared,
}

/// Initial coverage and simulation seeds for [`TreeConfig`](super::TreeConfig).
/// The default preserves the original UCT order and random streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootSchedule {
    /// Visit slots in order for this many rounds before UCT takes over.
    /// Values above one require [`Widening::Fixed`] on actions for UCT.
    /// A [halving root](super::TreeConfig::check_halving) can also freeze
    /// a [`Widening::Sqrt`] menu before the first round. A smaller UCT
    /// budget stops partway through the schedule. Extending the tree resumes
    /// in place. Use [`Widening::Always`] on outcomes for a fresh sample on
    /// every visit. A cached transition counts as a visit too.
    pub initial_rounds: u32,
    pub scenarios: Scenarios,
}

impl Default for RootSchedule {
    fn default() -> Self {
        Self {
            initial_rounds: 1,
            scenarios: Scenarios::Sequential,
        }
    }
}

impl RootSchedule {
    pub(crate) fn check(self, actions: Widening) -> Result<(), Error> {
        match self.initial_rounds {
            0 => Err(Error::InvalidConfig),
            1 => Ok(()),
            _ if matches!(actions, Widening::Fixed(_)) => Ok(()),
            _ => Err(Error::InvalidConfig),
        }
    }

    pub(super) fn slot(self, visits: u32, width: usize) -> Option<usize> {
        // With more than one round width is fixed and fits in u32.
        if self.initial_rounds <= 1 {
            return None;
        }
        let pass = crate::alloc::Passes::new(visits, width as u32);
        (pass.full < self.initial_rounds).then_some(pass.extra as usize)
    }
}

// Keep the default stream and at most one key per tree. A schedule never
// needs a table proportional to the visit budget or the action width.
pub(crate) struct Worlds {
    stream: Rng,
    key: u64,
}

impl Worlds {
    pub(crate) fn new(rng: &mut Rng, scenarios: Scenarios) -> Self {
        let mut stream = rng.fork();
        let key = if scenarios == Scenarios::Sequential {
            0
        } else {
            stream.next_u64()
        };
        Self { stream, key }
    }

    fn indexed(key: u64, slot: u64, draw: u32) -> u64 {
        // For a fixed key, distinct pairs have distinct seeds. Both
        // indices fit in the u32 simulation budget.
        mix64(key ^ ((slot << 32) | u64::from(draw)))
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.stream.next_u64()
    }

    pub(crate) fn root(&mut self, scenarios: Scenarios, slot: usize, draw: u32) -> u64 {
        let slot = match scenarios {
            Scenarios::Sequential => return self.next(),
            Scenarios::BySlot => slot as u64,
            Scenarios::Shared => 0,
        };
        Self::indexed(self.key, slot, draw)
    }
}

#[cfg(test)]
mod tests;
