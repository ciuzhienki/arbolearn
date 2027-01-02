//! Mutable visit frequencies for repeated sampling of the same decision.

use crate::{RandomBits, count_ratio, rank};

#[cfg(test)]
mod tests;

/// Sample slots in proportion to their counts. Zero counts are allowed.
///
/// A binary indexed tree stores one integer subtotal per slot. Building from an iterator takes linear time. Changing a count takes logarithmic time. Drawing a slot takes logarithmic time in expectation.
///
/// ```
/// use arbolearn_sampling::VisitSampler;
///
/// let mut visits: VisitSampler = [3, 0, 1].into_iter().collect();
/// assert_eq!(visits.probability(2), Some(0.25));
/// assert_eq!(visits.set(0, 0), Some(3));
/// assert_eq!(visits.draw(&mut || 42), Some(2));
/// ```
///
/// Use [`Self::posterior`] to plan a single batch of requests for bounded integer factors.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VisitSampler {
    tree: Vec<u128>,
    total: u128,
    // Sum of squared counts modulo 2^128. Used only when the total fits in u64, so the true sum is then at most total² and fits in u128.
    // Modular updates recover the exact sum after crossing back down.
    squares: u128,
}

impl FromIterator<u64> for VisitSampler {
    fn from_iter<I: IntoIterator<Item = u64>>(counts: I) -> Self {
        let counts = counts.into_iter();
        let mut result = Self::default();
        result.tree.reserve(counts.size_hint().0);
        for n in counts {
            result.push(n);
        }
        result
    }
}

impl VisitSampler {
    /// Number of slots, including those with no visits.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    /// Whether the row contains no slots. A row of zero counts still has slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Exact number of visits. Even a row of `u64::MAX` counts fits.
    #[must_use]
    pub fn total(&self) -> u128 {
        self.total
    }

    // Each step clears one bit, visiting a disjoint predecessor subtree.
    // With start = end & (end + 1), these are exactly the lower subtrees of the node at end. Their number equals the trailing ones in end.
    #[inline]
    #[allow(clippy::indexing_slicing)]
    fn range_sum(&self, start: usize, mut end: usize) -> u128 {
        debug_assert!(end <= self.len());
        let mut sum = 0;
        while end > start {
            sum += self.tree[end - 1];
            end &= end - 1;
        }
        sum
    }

    /// Count for one action slot. Returns `None` for an unknown slot.
    #[inline]
    #[must_use]
    pub fn count(&self, slot: usize) -> Option<u64> {
        let n = self.tree.get(slot)?;
        Some((n - self.range_sum(slot & (slot + 1), slot)) as u64)
    }

    /// Probability for one slot, rounded once by [`count_ratio`]. Returns `None` for an unknown slot or a row with no completed visits.
    #[inline]
    #[must_use]
    pub fn probability(&self, slot: usize) -> Option<f64> {
        let n = self.count(slot)?;
        count_ratio(u128::from(n), self.total)
    }

    /// Append a slot in amortized constant time. All earlier indices stay fixed.
    pub fn push(&mut self, count: u64) {
        let slot = self.len();
        let earlier = self.range_sum(slot & (slot + 1), slot);
        let add = u128::from(count);
        self.tree.push(earlier + add);
        self.total += add;
        self.squares = self.squares.wrapping_add(add * add);
    }

    /// Replace a count. Returns the previous count or `None` without changing the row if the slot is out of range.
    #[inline]
    pub fn set(&mut self, slot: usize, count: u64) -> Option<u64> {
        let previous = self.count(slot)?;
        if previous != count {
            self.replace(slot, previous, count);
        }
        Some(previous)
    }

    pub(super) fn restore(&mut self, slot: usize, count: u64) {
        debug_assert_eq!(self.count(slot), Some(0));
        self.replace(slot, 0, count);
    }

    #[inline]
    fn replace(&mut self, mut slot: usize, old: u64, new: u64) {
        let (old, new) = (u128::from(old), u128::from(new));
        self.total = self.total - old + new;
        self.squares = self.squares.wrapping_sub(old * old).wrapping_add(new * new);
        while let Some(sum) = self.tree.get_mut(slot) {
            *sum = *sum - old + new;
            slot |= slot + 1;
        }
    }

    /// Map a zero-based visit rank to the slot that owns it, in input order. Returns `None` at or beyond the total, including an all-zero row.
    #[inline]
    #[must_use]
    pub fn select(&self, rank: u128) -> Option<usize> {
        if rank >= self.total {
            return None;
        }
        if self.len() <= 2 {
            return Some(usize::from(rank >= *self.tree.first()?));
        }
        // Every subtree and the remaining rank fit when the total does.
        // Prefer the full-width path when two draws are more likely to agree than differ. A predictable search can beat narrow arithmetic.
        Some(
            if self.total <= u128::from(u64::MAX) && self.squares <= (self.total * self.total) / 2 {
                self.find(rank as u64, |r, n| r.checked_sub(n as u64))
            } else {
                self.find(rank, u128::checked_sub)
            },
        )
    }

    #[inline]
    fn find<T: Copy>(&self, mut rank: T, skip: impl Fn(T, u128) -> Option<T>) -> usize {
        // A valid rank can skip at most `len - 1` slots. In particular the top node of a power-of-two row is never needed.
        let mut step = 1usize << (self.len() - 1).ilog2();
        let mut skipped = 0;
        while step != 0 {
            // The prefix uses only higher bits, so end = skipped + step.
            let end = skipped | step;
            if let Some(&mass) = self.tree.get(end - 1)
                && let Some(rest) = skip(rank, mass)
            {
                rank = rest;
                skipped = end;
            }
            step >>= 1;
        }
        skipped
    }

    /// Independently draw one slot. The integer rank preserves one-visit intervals even above 2^53. With no visits the stream is unchanged.
    pub fn draw(&self, rng: &mut impl RandomBits) -> Option<usize> {
        self.draw_after(0, rng)
    }

    /// Sum the counts of slots in `0..end`. Returns `None` when `end` exceeds [`Self::len`].
    #[inline]
    #[must_use]
    pub fn prefix(&self, end: usize) -> Option<u128> {
        (end <= self.len()).then(|| self.range_sum(0, end))
    }

    /// Draw after rotating the visit ranks to start at `offset`. Ranks wrap at [`Self::total`].
    ///
    /// For a circular buffer use [`Self::prefix`] with the oldest slot to preserve the draw order across storage rotations. The offset counts visits. An offset at or beyond the total returns `None` without consuming randomness.
    ///
    /// ```
    /// use arbolearn_sampling::VisitSampler;
    ///
    /// let row: VisitSampler = [3, 1, 4].into_iter().collect();
    /// let offset = row.prefix(2).unwrap();
    /// assert_eq!(offset, 4);
    /// assert_eq!(row.draw_after(offset, &mut || 0), Some(2));
    /// assert_eq!(row.draw_after(offset, &mut || u64::MAX), Some(1));
    /// ```
    pub fn draw_after(&self, offset: u128, rng: &mut impl RandomBits) -> Option<usize> {
        let n = self.total;
        if n == 0 || offset >= n {
            return None;
        }
        let rank = rank(n, rng);
        let tail = n - offset;
        self.select(if rank < tail {
            rank + offset
        } else {
            rank - tail
        })
    }
}
