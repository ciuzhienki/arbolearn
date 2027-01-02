//! Sample which experiences survive, separately from drawing a training batch.

use super::{NonZeroUsize, Replay, Rng};
use crate::root::Tournament;
use std::num::NonZeroU64;

#[cfg(test)]
mod _tests;

/// Result of offering an experience to a [`Reservoir`]. Other slots remain unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Admission<T> {
    /// The slot contains the offered item. A full buffer returns the displaced one.
    Kept { slot: usize, evicted: Option<T> },
    /// The offered item lost the draw. All stored experiences are unchanged.
    Rejected(T),
}

/// A bounded sample without replacement from all offers. Use [`Self::offer`] for uniform retention or [`Self::offer_weighted`] with positive counts. Both consume exactly one random draw. Give training its own random stream.
///
/// Slots are stable until replaced. They have no temporal order. For recurrent training store complete episodes or contiguous blocks as separate items, for example `Reservoir<Replay<Transition<...>>>`. Only the inner replay supplies [`Replay::sequence`].
///
/// ```
/// use arbolearn::{rl::Reservoir, rng::Rng};
/// use std::num::NonZeroUsize;
///
/// let mut memory = Reservoir::new(NonZeroUsize::new(16).unwrap());
/// let mut retention = Rng::new(91);
/// let mut training = retention.fork();
/// for row in 0..1000 {
///     memory.offer(row, &mut retention);
/// }
/// assert_eq!(memory.len(), 16);
/// let batch = memory.sample_distinct(&mut training, 8).unwrap();
/// assert_eq!(batch.len(), 8);
/// ```
#[derive(Clone, Debug)]
pub struct Reservoir<T> {
    rows: Replay<T>,
    times: Vec<f64>,
    latest: Tournament,
    offered: u64,
}

impl<T> Reservoir<T> {
    /// Storage grows with retained items up to the capacity.
    pub fn new(capacity: NonZeroUsize) -> Self {
        Self {
            rows: Replay::new(capacity),
            times: Vec::new(),
            latest: Tournament::default(),
            offered: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.rows.capacity()
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Total offers, including rejections, saturating at `u64::MAX`. Save this count with the entries when checkpointing.
    pub fn offered(&self) -> u64 {
        self.offered
    }

    /// Look up a stable slot returned by [`Admission::Kept`].
    pub fn get(&self, slot: usize) -> Option<&T> {
        self.rows.get(slot)
    }

    /// Slot order, independent of the original temporal order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + DoubleEndedIterator + Clone {
        self.rows.iter()
    }

    /// Save each row and its arrival time in slot order, along with the capacity, [offer count](Self::offered), and states of the caller's random streams. Preserve the exact `f64` bits. The rows alone cannot reproduce later admissions.
    pub fn entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (&T, f64)> + DoubleEndedIterator + Clone {
        self.iter().zip(self.times.iter().copied())
    }

    /// Restore the original slot order and eviction candidates without consuming randomness. Requires the saved capacity and offer count. Rejects any size other than `min(capacity, offered)` and times that are not finite and positive. Growing the buffer after discarding offers would make later items more likely to survive.
    pub fn from_entries(
        capacity: NonZeroUsize,
        offered: u64,
        entries: impl IntoIterator<Item = (T, f64)>,
    ) -> Option<Self> {
        let mut memory = Self::new(capacity);
        let expected = usize::try_from(offered)
            .unwrap_or(usize::MAX)
            .min(capacity.get());
        for (row, time) in entries {
            if memory.len() == expected || !time.is_finite() || time <= 0. {
                return None;
            }
            memory.admit(row, time);
        }
        memory.offered = offered;
        (memory.len() == expected).then_some(memory)
    }

    /// Offer an item with unit weight. If all offers have unit weight, every subset of the retained size is equally likely under continuous random draws.
    pub fn offer(&mut self, row: T, rng: &mut Rng) -> Admission<T> {
        self.offer_weighted(row, NonZeroU64::MIN, rng)
    }

    /// Offer a row with a positive retention weight such as a visit count. The surviving set follows successive draws proportional to the remaining weights. The count is converted to `f64`. Rejections take constant time. Replacements take logarithmic time.
    ///
    /// Equivalent to keeping the highest `ln(count) + Gumbel` scores. A tied arrival keeps the resident. Among residents tied for eviction, the lowest slot goes first. Retention weights do not change subsequent sample probabilities within the stored set.
    pub fn offer_weighted(&mut self, row: T, count: NonZeroU64, rng: &mut Rng) -> Admission<T> {
        self.offered = self.offered.saturating_add(1);
        // Applying -ln to this time recovers the perturbed log weight used by search. The smallest times win, so the root tournament gives the eviction candidate directly.
        let draw = rng.open01();
        let weight = count.get() as f64;
        // -ln(u) >= 1-u. On a long stream most offers miss even this lower bound. Keep equality for the full comparison.
        if let Some(slot) = self.latest.winner()
            && let Some(&latest) = self.times.get(slot)
            && 1. - draw > latest * weight
        {
            return Admission::Rejected(row);
        }
        self.admit(row, -draw.ln() / weight)
    }

    fn admit(&mut self, row: T, time: f64) -> Admission<T> {
        if self.len() < self.capacity() {
            let slot = self.len();
            self.rows.push(row);
            self.times.push(time);
            if self.len() == self.capacity() {
                self.latest.reset(self.times.iter().copied().map(Some));
            }
            return Admission::Kept {
                slot,
                evicted: None,
            };
        }
        if let Some(slot) = self.latest.winner()
            && let Some(stored) = self.times.get_mut(slot)
            && time < *stored
            && let Some(old) = self.rows.data.get_mut(slot)
        {
            *stored = time;
            self.latest.replace(slot, Some(time));
            Admission::Kept {
                slot,
                evicted: Some(std::mem::replace(old, row)),
            }
        } else {
            Admission::Rejected(row)
        }
    }

    /// Uniform training draws with replacement over the retained slots.
    pub fn sample(&self, rng: &mut Rng, count: usize) -> Option<Vec<&T>> {
        self.rows.sample(rng, count)
    }

    /// Uniform training draws without replacement over the retained slots.
    pub fn sample_distinct(&self, rng: &mut Rng, count: usize) -> Option<Vec<&T>> {
        self.rows.sample_distinct(rng, count)
    }
}
