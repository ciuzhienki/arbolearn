//! Keep the next row, order and random stream together at a batch boundary.

use super::{EpochOrder, Rng};
use std::num::NonZeroUsize;

/// A snapshot of a fixed training pool's position.
///
/// Save this next to the learner checkpoint after a successful batch.
/// The rows, preprocessing, learning schedule and other random streams
/// remain with the caller. Keep the original row numbering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchState {
    /// Current permutation of the complete pool.
    pub order: Vec<usize>,
    /// Nonempty sibling counts in order, or `None` for a flat pool.
    pub branches: Option<Vec<usize>>,
    /// First unread position. The pool length marks a completed epoch.
    pub next: usize,
    /// Shuffle stream after drawing the current permutation.
    pub sampling: [u64; 4],
    /// Committed batches. A learner can take several optimizer steps per batch.
    pub batches: u64,
    /// Completed passes over the pool.
    pub epochs: u64,
}

/// Shuffle a fixed pool and resume at a batch boundary.
///
/// Use [`super::super::train_batches`] for a stream of borrowed examples.
/// With a cursor, the callback can gather rows from separate arrays, run
/// search on the selected rows, or update a learner on resident data.
/// Save the cursor with the other state of the same training iteration.
///
/// ```
/// use arbolearn::{learning::{BatchCursor, EpochOrder, Learner}, rng::Rng};
/// let data = [2., 4., 6.];
/// let mut total = 0.;
/// let mut add = |batch: &[&f64]| {
///     total += batch.iter().copied().sum::<f64>();
///     Ok::<_, &'static str>(())
/// };
/// let mut rows = Vec::new();
/// let mut fit = |indices: &[usize]| {
///     rows.clear();
///     rows.extend(indices.iter().map(|&i| &data[i]));
///     add.update(&rows)
/// };
/// let mut cursor = EpochOrder::flat(data.len())?
///     .cursor(Rng::new(4)).ok_or("empty pool")?;
/// let size = 2.try_into()?;
/// cursor.try_step(size, &mut fit)?;
/// let mut next = BatchCursor::from_state(&cursor.state()).ok_or("bad cursor")?;
/// next.try_step(size, &mut fit)?;
/// assert_eq!((next.epochs(), next.batches(), total), (1, 2, 12.));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct BatchCursor {
    pool: EpochOrder,
    sampling: Rng,
    next: usize,
    batches: u64,
    epochs: u64,
}

impl EpochOrder {
    /// Shuffle once and take ownership of this pool and its stream.
    /// Returns `None` for an empty pool.
    pub fn cursor(mut self, mut sampling: Rng) -> Option<BatchCursor> {
        if self.order.is_empty() {
            return None;
        }
        self.shuffle(&mut sampling);
        Some(BatchCursor {
            pool: self,
            sampling,
            next: 0,
            batches: 0,
            epochs: 0,
        })
    }
}

impl super::Branches {
    // A cursor always starts with a shuffle. Unlike a raw EpochOrder, its saved order must draw one child per live parent in each round.
    fn check_rounds(&mut self, order: &[usize]) -> Option<()> {
        // Reuse the two scratch buffers reserved for the next shuffle.
        self.active.clear();
        self.rows.clear();
        for (parent, children) in self.bounds.iter().enumerate() {
            self.rows
                .extend(std::iter::repeat_n(parent, children.len()));
            self.active.push(0..children.len());
        }
        let mut pending = self.active.len();
        let mut round = 0;
        let mut rows = order.iter();
        while pending != 0 {
            let width = pending;
            for _ in 0..width {
                let parent = *self.rows.get(*rows.next()?)?;
                let remaining = self.active.get_mut(parent)?;
                if remaining.next()? != round {
                    return None;
                }
                pending -= usize::from(remaining.start == remaining.end);
            }
            round += 1;
        }
        rows.next().is_none().then_some(())
    }
}

impl BatchCursor {
    /// Apply one nonempty batch of at most `size` rows. The final batch
    /// stops at the epoch boundary. The next call starts a new permutation.
    ///
    /// # Errors
    ///
    /// On a callback error, retrying at the same size yields the same row
    /// indices. A newly drawn permutation is retained. The cursor cannot
    /// roll back mutations inside the callback. Use an atomic learner update
    /// or restore the learner before retrying.
    pub fn try_step<R, E>(
        &mut self,
        size: NonZeroUsize,
        apply: impl FnOnce(&[usize]) -> Result<R, E>,
    ) -> Result<R, E> {
        if self.next == self.pool.order.len() {
            self.pool.shuffle(&mut self.sampling);
            self.next = 0;
        }
        let (_, rest) = self.pool.order.split_at(self.next);
        let (indices, _) = rest.split_at(size.get().min(rest.len()));
        let result = apply(indices)?;
        self.next += indices.len();
        self.batches = self.batches.saturating_add(1);
        if self.next == self.pool.order.len() {
            self.epochs = self.epochs.saturating_add(1);
        }
        Ok(result)
    }

    /// Number of successful callbacks, saturating at `u64::MAX`.
    #[must_use]
    pub fn batches(&self) -> u64 {
        self.batches
    }

    /// Number of complete epochs, saturating at `u64::MAX`.
    #[must_use]
    pub fn epochs(&self) -> u64 {
        self.epochs
    }

    /// Copy the current permutation and sampling position.
    #[must_use]
    pub fn state(&self) -> BatchState {
        BatchState {
            order: self.pool.order.clone(),
            branches: self
                .pool
                .branches
                .as_ref()
                .map(|b| b.bounds.iter().map(|r| r.len()).collect()),
            next: self.next,
            sampling: self.sampling.state(),
            batches: self.batches,
            epochs: self.epochs,
        }
    }

    /// Rebuild without a draw. Check the permutation, parent rounds, sizes, counters, and random stream. Only the caller can check the identities of the data and the learner. Returns `None` on invalid state or insufficient storage.
    #[must_use]
    pub fn from_state(state: &BatchState) -> Option<Self> {
        let sampling = Rng::from_state(state.sampling)?;
        let n = state.order.len();
        let BatchState {
            next,
            batches,
            epochs,
            ..
        } = *state;
        if n == 0 || next > n || (next == n && epochs == 0) {
            return None;
        }
        // A complete epoch has between one and n successful batches.
        // An incomplete epoch with k consumed rows has between one and k.
        let partial = if next == n { 0 } else { next };
        let least = epochs.saturating_add(u64::from(partial != 0));
        let most = u128::from(epochs) * n as u128 + partial as u128;
        if batches < least || u128::from(batches) > most {
            return None;
        }
        let mut pool = match &state.branches {
            None => EpochOrder::flat(n).ok()?,
            Some(widths) => {
                if widths.contains(&0)
                    || widths
                        .iter()
                        .copied()
                        .try_fold(0usize, usize::checked_add)?
                        != n
                {
                    return None;
                }
                EpochOrder::branches(widths.iter().copied()).ok()?
            }
        };
        pool.restore_order(&state.order)?;
        if let Some(groups) = &mut pool.branches {
            groups.check_rounds(&state.order)?;
        }
        Some(Self {
            pool,
            sampling,
            next,
            batches,
            epochs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    fn consume(cursor: &mut BatchCursor, size: usize) -> Vec<usize> {
        cursor
            .try_step(size.try_into().unwrap(), |ids| {
                Ok::<_, Infallible>(ids.to_vec())
            })
            .unwrap()
    }

    #[test]
    fn next_batch_is_the_same_after_every_possible_restart() {
        let branches = [3, 0, 5, 0, 3];
        for flat in [true, false] {
            let pool = || {
                if flat {
                    EpochOrder::flat(11)
                } else {
                    EpochOrder::branches(branches)
                }
                .unwrap()
            };
            let mut reference = pool();
            let mut stream = Rng::new(77);
            let mut resumed = pool().cursor(stream.clone()).unwrap();
            let mut count = 0;
            for epoch in 1..=6 {
                let mut expected = reference.shuffle(&mut stream);
                for size in [4, 1, 3, usize::MAX] {
                    let (head, tail) = expected.split_at(size.min(expected.len()));
                    let saved = resumed.state();
                    assert_eq!(saved.batches, count);
                    resumed = BatchCursor::from_state(&saved).unwrap();
                    assert_eq!(saved, resumed.state());
                    assert_eq!(consume(&mut resumed, size), head);
                    expected = tail;
                    count += 1;
                }
                assert!(expected.is_empty());
                assert_eq!(resumed.epochs(), epoch);
                assert_eq!(resumed.state().sampling, stream.state());
            }
        }
    }

    #[test]
    fn failure_retains_the_pending_batch_even_after_a_new_shuffle() {
        let mut stream = Rng::new(4);
        let pool = || EpochOrder::flat(7).unwrap();
        let mut a = pool().cursor(stream.clone()).unwrap();
        let mut reference = pool();
        let size = 3.try_into().unwrap();
        for epoch in 0..4 {
            let rows = reference.shuffle(&mut stream);
            for chunk in rows.chunks(3) {
                let before = (a.batches(), a.epochs());
                assert_eq!(
                    a.try_step(size, |indices| Err::<(), _>(indices.to_vec())),
                    Err(chunk.to_vec())
                );
                assert_eq!((a.batches(), a.epochs()), before);
                assert_eq!(a.epochs(), epoch);
                let pending = a.state();
                assert_eq!(pending.sampling, stream.state());
                a = BatchCursor::from_state(&pending).unwrap();
                assert_eq!(consume(&mut a, 3), chunk);
            }
        }
    }

    #[test]
    fn a_restored_cursor_requires_one_child_per_active_parent_in_every_round() {
        let mut state = EpochOrder::branches([3, 1, 2])
            .unwrap()
            .cursor(Rng::new(7))
            .unwrap()
            .state();
        // Rows 0..3, 3, 4..6 belong to three different parents.
        for invalid in [[0, 1, 3, 2, 4, 5], [5, 0, 3, 1, 2, 4]] {
            state.order = invalid.to_vec();
            assert!(BatchCursor::from_state(&state).is_none());
        }
        state.order = vec![5, 0, 3, 1, 4, 2];
        let mut restored = BatchCursor::from_state(&state).unwrap();
        assert_eq!(consume(&mut restored, 6), state.order);
        assert_eq!(consume(&mut restored, 6).len(), 6);
    }

    #[test]
    fn reject_inconsistent_positions_before_allocating_branch_storage() {
        assert!(EpochOrder::flat(0).unwrap().cursor(Rng::new(1)).is_none());
        let mut c = EpochOrder::branches([1, 0, 2])
            .unwrap()
            .cursor(Rng::new(9))
            .unwrap();
        assert_eq!(c.state().branches, Some(vec![1, 2]));
        consume(&mut c, 1);
        let initial = c.state();
        let invalid: [fn(&mut BatchState); 10] = [
            |s| s.next = 4,
            |s| s.next = 3,
            |s| s.batches = 0,
            |s| s.batches = 2,
            |s| s.epochs = 1,
            |s| s.order = vec![0, 1, 3],
            |s| s.order = vec![0, 0, 2],
            |s| s.sampling = [0; 4],
            |s| s.branches = Some(vec![usize::MAX, 4]),
            |s| s.branches = Some(vec![0, 3]),
        ];
        for change in invalid {
            let mut s = initial.clone();
            change(&mut s);
            assert!(BatchCursor::from_state(&s).is_none());
        }
        let mut saturated = initial;
        saturated.batches = u64::MAX;
        saturated.epochs = u64::MAX;
        let mut c = BatchCursor::from_state(&saturated).unwrap();
        assert_eq!(consume(&mut c, 3).len(), 2);
        assert_eq!((c.batches(), c.epochs()), (u64::MAX, u64::MAX));
    }
}
