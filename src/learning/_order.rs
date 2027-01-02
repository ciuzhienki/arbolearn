//! Sampling without replacement from flat rows or from children grouped by parent.

use crate::rng::Rng;
use std::{collections::TryReserveError, ops::Range};

mod cursor;
pub use cursor::{BatchCursor, BatchState};

/// Reusable ordering of a fixed training pool. Supply the random stream explicitly so a second pool can use a different stream.
///
/// A flat pool can hold transitions or policy targets. For a value pool containing one row per edge, [`Self::branches`] draws one remaining child per active parent in each round. Every child appears once per epoch. This spreads siblings across the early batches. A parent with more children still contributes more rows in a complete epoch.
///
/// ```
/// use arbolearn::{learning::EpochOrder, rng::Rng};
/// let mut rng = Rng::new(7);
/// // The first root has two children, the next none, the last three.
/// let mut pool = EpochOrder::branches([2, 0, 3])?;
/// let order = pool.shuffle(&mut rng);
/// for round in order.chunks_exact(2) {
///     assert_eq!(round.iter().filter(|&&row| row < 2).count(), 1);
/// }
/// assert!(order[4] >= 2);
/// # Ok::<(), std::collections::TryReserveError>(())
/// ```
#[derive(Debug)]
pub struct EpochOrder {
    order: Vec<usize>,
    branches: Option<Branches>,
}

#[derive(Debug)]
struct Branches {
    bounds: Vec<Range<usize>>,
    active: Vec<Range<usize>>,
    rows: Vec<usize>,
}

impl EpochOrder {
    /// Shuffle all rows as one pool.
    ///
    /// Each shuffle starts from the previous permutation. Save both [`Self::order`] and [`Rng::state`] to continue after a restart.
    ///
    /// # Errors
    ///
    /// Returns an error if the index storage cannot be reserved.
    pub fn flat(rows: usize) -> Result<Self, TryReserveError> {
        let mut order = Vec::new();
        order.try_reserve_exact(rows)?;
        order.extend(0..rows);
        Ok(Self {
            order,
            branches: None,
        })
    }

    /// Give the number of contiguous child rows for each parent in order.
    /// Terminal parents with zero rows consume no draws.
    ///
    /// # Errors
    ///
    /// Returns an error if the total overflows or storage cannot be reserved.
    pub fn branches(widths: impl IntoIterator<Item = usize>) -> Result<Self, TryReserveError> {
        let mut bounds = Vec::new();
        let mut rows = 0usize;
        for n in widths.into_iter().filter(|&n| n != 0) {
            // A saturated length exceeds the largest allocatable index vector, so `try_reserve_exact` below also rejects overflow.
            let end = rows.saturating_add(n);
            bounds.try_reserve(1)?;
            bounds.push(rows..end);
            rows = end;
        }
        let mut order = Self::flat(rows)?;
        let mut active = Vec::new();
        active.try_reserve_exact(bounds.len())?;
        let mut scratch = Vec::new();
        scratch.try_reserve_exact(rows)?;
        order.branches = Some(Branches {
            bounds,
            active,
            rows: scratch,
        });
        Ok(order)
    }

    /// The current row indices, initially in input order. Save the full permutation even if only part of the epoch remains.
    #[must_use]
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// Restore a saved permutation and return it without consuming a draw. Recreate the same pool with the original row numbering and branch widths. Only the row count and permutation can be checked here.
    ///
    /// Returns `None` without changing the current order if a row is missing, repeated, or out of range, or if validation storage cannot be reserved.
    ///
    /// ```
    /// use arbolearn::{learning::EpochOrder, rng::Rng};
    /// let mut pool = EpochOrder::flat(11)?;
    /// let mut rng = Rng::new(7);
    /// pool.shuffle(&mut rng);
    /// let saved = pool.order().to_vec();
    /// let words = rng.state();
    ///
    /// let mut resumed = EpochOrder::flat(11)?;
    /// resumed.restore_order(&saved).ok_or("invalid row order")?;
    /// let mut stream = Rng::from_state(words).ok_or("invalid stream")?;
    /// assert_eq!(pool.shuffle(&mut rng), resumed.shuffle(&mut stream));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn restore_order(&mut self, saved: &[usize]) -> Option<&[usize]> {
        if saved.len() != self.order.len() {
            return None;
        }
        let mut seen = Vec::new();
        seen.try_reserve_exact(saved.len()).ok()?;
        seen.resize(saved.len(), false);
        for &row in saved {
            if std::mem::replace(seen.get_mut(row)?, true) {
                return None;
            }
        }
        self.order.copy_from_slice(saved);
        Some(self.order())
    }

    /// Return the next permutation of all row indices. Storage is reused.
    /// Split the slice with `chunks` for batches that end at epoch boundaries.
    pub fn shuffle(&mut self, rng: &mut Rng) -> &[usize] {
        let Some(groups) = &mut self.branches else {
            rng.shuffle(&mut self.order);
            return &self.order;
        };
        groups.rows.clear();
        groups.rows.extend(0..self.order.len());
        groups.active.clone_from(&groups.bounds);
        let mut rest = groups.rows.as_mut_slice();
        for range in &groups.bounds {
            let (group, tail) = rest.split_at_mut(range.len());
            rng.shuffle(group);
            rest = tail;
        }
        self.order.clear();
        while !groups.active.is_empty() {
            rng.shuffle(&mut groups.active);
            self.order.extend(
                groups
                    .active
                    .iter_mut()
                    .filter_map(DoubleEndedIterator::next_back)
                    .filter_map(|i| groups.rows.get(i)),
            );
            groups.active.retain(|r| !r.is_empty());
        }
        debug_assert_eq!(self.order.len(), groups.rows.len());
        &self.order
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_is_a_seeded_in_place_shuffle() -> Result<(), TryReserveError> {
        let mut a = Rng::new(45);
        let mut b = a.clone();
        let mut expected = (0..67).collect::<Vec<_>>();
        let mut order = EpochOrder::flat(expected.len())?;
        for _ in 0..10 {
            a.shuffle(&mut expected);
            assert_eq!(expected, order.shuffle(&mut b));
        }
        assert_eq!(a.state(), b.state());
        Ok(())
    }

    #[test]
    fn restoring_only_the_stream_changes_flat_batches() -> Result<(), TryReserveError> {
        let mut pool = EpochOrder::flat(67)?;
        let mut rng = Rng::new(7);
        pool.shuffle(&mut rng);
        let mut fresh = EpochOrder::flat(67)?;
        let mut stream = Rng::from_state(rng.state()).unwrap();
        assert_ne!(pool.shuffle(&mut rng), fresh.shuffle(&mut stream));
        assert_eq!(rng.state(), stream.state());
        Ok(())
    }

    #[test]
    fn resume_the_unfinished_epoch_and_the_next_three() -> Result<(), TryReserveError> {
        let widths = [2, 0, 5, 4];
        for (mut pool, mut resumed) in [
            (EpochOrder::flat(11)?, EpochOrder::flat(11)?),
            (EpochOrder::branches(widths)?, EpochOrder::branches(widths)?),
        ] {
            let mut rng = Rng::new(19);
            for _ in 0..4 {
                pool.shuffle(&mut rng);
            }
            let saved = pool.order().to_vec();
            let mut stream = Rng::from_state(rng.state()).unwrap();
            let order = resumed.restore_order(&saved).unwrap();
            assert!(order[4..].chunks(4).eq(pool.order()[4..].chunks(4)));
            for _ in 0..3 {
                assert_eq!(pool.shuffle(&mut rng), resumed.shuffle(&mut stream));
                assert_eq!(rng.state(), stream.state());
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_orders_leave_the_last_valid_permutation_intact() -> Result<(), TryReserveError> {
        let mut pool = EpochOrder::flat(3)?;
        let valid = [2, 0, 1];
        assert_eq!(pool.restore_order(&valid), Some(valid.as_slice()));
        for bad in [
            &[1, 0][..],
            &[1, 0, 3, 2],
            &[0, 1, 0],
            &[0, 1, 3],
            &[0, 1, usize::MAX],
        ] {
            assert!(pool.restore_order(bad).is_none());
            assert_eq!(pool.order(), valid);
        }
        Ok(())
    }

    #[test]
    fn rounds_reproduce_independent_stacks_with_no_empty_parent_draws()
    -> Result<(), TryReserveError> {
        let mut a = Rng::new(9);
        let mut b = a.clone();
        let mut order = EpochOrder::branches([0, 4, 0, 2, 1, 5, 0])?;
        for _ in 0..10 {
            let mut expected = Vec::new();
            let mut groups = [0..4, 4..6, 6..7, 7..12]
                .map(|r| r.collect::<Vec<_>>())
                .to_vec();
            for group in &mut groups {
                a.shuffle(group);
            }
            while !groups.is_empty() {
                a.shuffle(&mut groups);
                expected.extend(groups.iter_mut().filter_map(Vec::pop));
                groups.retain(|g| !g.is_empty());
            }
            assert_eq!(expected, order.shuffle(&mut b));
            assert_eq!(a.state(), b.state());
        }
        Ok(())
    }

    #[test]
    fn empty_and_impossible_shapes() -> Result<(), TryReserveError> {
        let mut rng = Rng::new(23);
        let seed = rng.state();
        for mut pool in [EpochOrder::flat(0)?, EpochOrder::branches([0, 0])?] {
            assert!(pool.restore_order(&[]).unwrap().is_empty());
            assert!(pool.shuffle(&mut rng).is_empty());
        }
        assert_eq!(seed, rng.state());
        assert!(EpochOrder::flat(usize::MAX).is_err());
        assert!(EpochOrder::branches([1, usize::MAX]).is_err());
        Ok(())
    }
}
