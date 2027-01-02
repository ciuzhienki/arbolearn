//! Bounded experience replay. The buffer owns no random stream or training schedule.

use super::Transition;
use crate::rng::Rng;
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::ops::Range;

mod _retention;
pub use _retention::{Admission, Reservoir};

/// A bounded FIFO buffer. Draws borrow stored items so an observation can hold a large tensor or image.
#[derive(Clone, Debug)]
pub struct Replay<T> {
    capacity: NonZeroUsize,
    data: VecDeque<T>,
}

impl<T> Replay<T> {
    /// Storage grows on demand up to `capacity`.
    pub fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            data: VecDeque::new(),
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity.get()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Append one experience. Return the evicted item when full.
    pub fn push(&mut self, row: T) -> Option<T> {
        let old = if self.len() == self.capacity() {
            self.data.pop_front()
        } else {
            None
        };
        self.data.push_back(row);
        old
    }

    /// Borrow a row by its current index in [`Self::iter`] order.
    /// An eviction shifts every surviving row one position toward zero.
    pub fn get(&self, index: usize) -> Option<&T> {
        self.data.get(index)
    }

    /// Oldest to newest, including after wraparound. Cloning the iterator copies only its position, so a multi-pass fit can borrow the rows.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + DoubleEndedIterator + Clone {
        self.data.iter()
    }

    /// Draw a uniform batch with replacement. Returns `None` for a positive request on an empty buffer.
    pub fn sample(&self, rng: &mut Rng, count: usize) -> Option<Vec<&T>> {
        if count != 0 && self.is_empty() {
            return None;
        }
        (0..count)
            .map(|_| self.data.get(rng.index(self.len())?))
            .collect()
    }

    /// Draw a uniform batch without replacement, using memory proportional to the batch size. A request larger than the buffer returns `None` before drawing.
    pub fn sample_distinct(&self, rng: &mut Rng, count: usize) -> Option<Vec<&T>> {
        if count > self.len() {
            return None;
        }
        // Fisher-Yates on implicit indices. Only displaced entries need storage.
        let mut moved = HashMap::with_capacity(count);
        let mut batch = Vec::with_capacity(count);
        for drawn in 0..count {
            let left = self.len() - drawn;
            let at = rng.index(left)?;
            let last = left - 1;
            let victim = moved.remove(&at).unwrap_or(at);
            if at != last {
                let replacement = moved.remove(&last).unwrap_or(last);
                moved.insert(at, replacement);
            }
            batch.push(self.data.get(victim)?);
        }
        Some(batch)
    }
}

/// Borrowed context and training steps around a start in chronological replay.
/// Neither part crosses a reset. Both parts can span the ring's physical wrap.
/// The oldest retained item may be in the middle of an episode.
#[derive(Debug)]
pub struct Sequence<'a, T> {
    data: &'a VecDeque<T>,
    row: &'a T,
    first: usize,
    start: usize,
    end: usize,
}

impl<'a, T> Sequence<'a, T> {
    /// Preceding transitions, oldest first. Use these to reconstruct recurrent state.
    pub fn history(
        &self,
    ) -> impl ExactSizeIterator<Item = &'a T> + DoubleEndedIterator + Clone + use<'a, T> {
        self.data.range(self.first..self.start)
    }

    /// At least one training transition. Includes the last step before a reset.
    pub fn steps(
        &self,
    ) -> impl ExactSizeIterator<Item = &'a T> + DoubleEndedIterator + Clone + use<'a, T> {
        self.data.range(self.start..self.end)
    }

    /// First learning transition, even if its episode ends here.
    pub fn first_step(&self) -> &'a T {
        self.row
    }

    pub(super) fn same_buffer(&self, other: &Self) -> bool {
        std::ptr::eq(self.data, other.data)
    }

    /// Offset of the first training step from the oldest retained row.
    pub fn start(&self) -> usize {
        self.start
    }
}

// All windows must refer to one immutable stream. Visit the union
// once in replay order, retaining a slice for each draw. Disjoint
// windows that happen to touch stay separate. Only an overlap can
// establish a sampled link from one transition to the next.
pub(super) fn visit_windows<'a, T: 'a>(
    windows: impl ExactSizeIterator<Item = &'a Sequence<'a, T>>,
    length: impl Fn(&Sequence<'a, T>) -> usize,
    mut visit: impl FnMut(usize, &'a T, Option<&'a T>),
) -> Vec<(usize, Range<usize>)> {
    let mut draws = vec![(0, 0..0); windows.len()];
    let mut order = draws.iter_mut().zip(windows).collect::<Vec<_>>();
    order.sort_unstable_by_key(|(_, w)| w.start);
    let mut span = 0..0;
    let mut offset = 0;
    let mut iter = order.into_iter().peekable();
    while let Some(((start, range), window)) = iter.next() {
        if span.is_empty() {
            span.start = window.start;
        }
        *start = window.start;
        let count = length(window);
        debug_assert!(count > 0 && count <= window.steps().len());
        let pos = offset + (window.start - span.start);
        *range = pos..pos + count;
        span.end = span.end.max(window.start + count);
        if let Some((_, next)) = iter.peek() {
            debug_assert!(window.same_buffer(next));
            if next.start < span.end {
                continue;
            }
        }
        offset += span.len();
        for (i, row) in span.clone().zip(window.data.range(span.clone())) {
            let later = if i + 1 < span.end {
                window.data.get(i + 1)
            } else {
                None
            };
            visit(i, row, later);
        }
        span = 0..0;
    }
    draws
}

type WindowBatch<'a, T> = Vec<Sequence<'a, T>>;

impl<O, A, R, I> Sequence<'_, Transition<O, A, R, I>> {
    // Sorted starts make both requested limits monotone. The previous
    // window is known to contain no reset except possibly at its last
    // row. Skip that known interval in both directions, rechecking the
    // last row when it could still separate the two starts.
    #[inline(always)]
    fn clip(&mut self, known: Range<usize>) {
        let from = self.first.max(known.end.min(self.start));
        self.first = self
            .data
            .range(from..self.start)
            .rposition(|r| r.next.end.done())
            .map_or(self.first.max(known.start), |i| from + i + 1);

        let from = self.start.max(known.end);
        self.end = self
            .data
            .range(from..self.end - 1)
            .position(|r| r.next.end.done())
            .map_or(self.end, |i| from + i + 1);
    }
}

impl<O, A, R, I> Replay<Transition<O, A, R, I>> {
    fn unclipped(
        &self,
        start: usize,
        history: usize,
        length: NonZeroUsize,
    ) -> Option<Sequence<'_, Transition<O, A, R, I>>> {
        Some(Sequence {
            data: &self.data,
            row: self.data.get(start)?,
            first: start.saturating_sub(history),
            start,
            end: start.saturating_add(length.get()).min(self.len()),
        })
    }

    /// Take up to `history` rows before `start` and up to `length` from it.
    /// Stops at termination, truncation, or the end of retained data. Zero discount alone does not reset a recurrent state. Returns `None` outside the buffer. No rows are copied or allocated.
    ///
    /// Append one stream in temporal order. Rows from successive calls to [`crate::rl::step_batch`] interleave environments. Keep a buffer per lane or append whole episodes from one lane at a time. Shuffled rows lose adjacency.
    ///
    /// A failed environment step resets the runner on the next call without recording a boundary. If you keep the interrupted episode, mark its last successful step as [`crate::rl::End::Truncated`] before insertion. For streaming collection you can hold back one row per lane until the next step succeeds. A rejected policy decision can be retried on the same observation.
    pub fn sequence(
        &self,
        start: usize,
        history: usize,
        length: NonZeroUsize,
    ) -> Option<Sequence<'_, Transition<O, A, R, I>>> {
        let mut window = self.unclipped(start, history, length)?;
        window.clip(0..0);
        Some(window)
    }

    // Both trainers sample in learner order. Only the temporary references
    // used for sharing boundary checks may be reordered.
    pub(super) fn sequences(
        &self,
        mut starts: impl ExactSizeIterator<Item = Option<usize>>,
        history: usize,
        length: NonZeroUsize,
    ) -> Option<WindowBatch<'_, Transition<O, A, R, I>>> {
        let n = starts.len();
        let mut windows = Vec::with_capacity(n);
        // Divide one scan and the cost of sorting among all draws.
        // Only a window still wide after clipping can trigger sorting.
        // Even with one overshoot, total work is O(len + n log n).
        let draws = n.max(1);
        let direct = self.len() / draws + draws.ilog2() as usize;
        for start in starts.by_ref() {
            let window = self.sequence(start?, history, length)?;
            let width = window.end - window.first - 1;
            windows.push(window);
            if width > direct {
                break;
            }
        }
        if windows.len() < n {
            let ready = windows.len();
            for start in starts {
                windows.push(self.unclipped(start?, history, length)?);
            }
            let mut order = windows.get_mut(ready..)?.iter_mut().collect::<Vec<_>>();
            order.sort_unstable_by_key(|w| w.start);
            let mut known = 0..0;
            for window in order {
                window.clip(known);
                known = window.first..window.end - 1;
            }
        }
        Some(windows)
    }

    /// Uniformly sample a retained starting step, including short episode tails.
    /// Returns `None` only on empty replay. See [`Self::sequence`] for ordering.
    pub fn sample_sequence(
        &self,
        rng: &mut Rng,
        history: usize,
        length: NonZeroUsize,
    ) -> Option<Sequence<'_, Transition<O, A, R, I>>> {
        self.sequence(rng.index(self.len())?, history, length)
    }
}

impl<T> Extend<T> for Replay<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, rows: I) {
        for row in rows {
            self.push(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapping_retains_the_last_entries_and_samples_only_those() {
        let mut replay = Replay::new(NonZeroUsize::new(7).unwrap());
        let mut rng = Rng::new(496);
        let before = rng.clone();
        assert!(replay.sample(&mut rng, 1).is_none());
        assert!(replay.sample_distinct(&mut rng, 1).is_none());
        assert_eq!(replay.sample(&mut rng, 0), Some(vec![]));
        assert_eq!(replay.sample_distinct(&mut rng, 0), Some(vec![]));
        assert_eq!(rng, before);
        replay.extend(0..19);
        assert_eq!(replay.push(19), Some(12));
        assert!(replay.iter().copied().eq(13..20));
        assert_eq!(replay.len(), replay.capacity());
        let copy = replay.clone();
        let mut other = rng.clone();
        let first = replay.sample(&mut rng, 256).unwrap();
        assert!(first.iter().all(|x| (13..20).contains(*x)));
        assert_eq!(first, copy.sample(&mut other, 256).unwrap());
        for count in 0..=7 {
            let mut batch = replay.sample_distinct(&mut rng, count).unwrap();
            assert_eq!(batch, copy.sample_distinct(&mut other, count).unwrap());
            batch.sort_unstable();
            batch.dedup();
            assert_eq!(batch.len(), count);
        }
    }

    #[test]
    fn unrolls_borrow_one_episode_across_wrap_eviction_and_time_limits() {
        use crate::rl::{End, Step};
        let mut replay = Replay::new(NonZeroUsize::new(7).unwrap());
        let mut rng = Rng::new(1);
        let original = rng.clone();
        assert!(
            replay
                .sample_sequence(&mut rng, 4, NonZeroUsize::MIN)
                .is_none()
        );
        assert_eq!(rng, original);
        replay.extend((0..10).map(|i| Transition {
            observation: i,
            action: (),
            info: (),
            next: Step {
                observation: i + 1,
                reward: 1.,
                discount: if i == 6 { 0. } else { 1. },
                end: match i {
                    4 => End::Terminated,
                    7 => End::Truncated,
                    _ => End::Continuing,
                },
            },
        }));
        assert!(replay.sequence(7, 3, NonZeroUsize::MIN).is_none());
        let parts = |start, history, length| {
            let s = replay
                .sequence(start, history, NonZeroUsize::new(length).unwrap())
                .unwrap();
            assert_eq!(s.start(), start);
            (
                s.history().map(|r| r.observation).collect::<Vec<_>>(),
                s.steps().map(|r| r.observation).collect::<Vec<_>>(),
            )
        };
        assert_eq!(parts(0, 5, 9), (vec![], vec![3, 4]));
        assert_eq!(parts(1, 5, 9), (vec![3], vec![4]));
        assert_eq!(parts(2, 5, 9), (vec![], vec![5, 6, 7]));
        assert_eq!(parts(3, 0, 1), (vec![], vec![6]));
        assert_eq!(parts(4, 1, 3), (vec![6], vec![7]));
        assert_eq!(parts(5, usize::MAX, usize::MAX), (vec![], vec![8, 9]));
        let mut other = rng.clone();
        for _ in 0..24 {
            let s = replay
                .sample_sequence(&mut rng, 1, NonZeroUsize::MIN)
                .unwrap();
            assert_eq!(s.start(), other.index(7).unwrap());
            assert_eq!(s.steps().len(), 1);
            assert!(std::ptr::eq(
                s.steps().next().unwrap(),
                replay.iter().nth(s.start()).unwrap()
            ));
        }
    }

    #[test]
    fn shared_boundary_scans_match_independent_draws_across_resets_and_gaps() {
        use crate::rl::{End, Step};
        let mut replay = Replay::new(NonZeroUsize::new(73).unwrap());
        replay.extend((0usize..161).map(|i| {
            let mut next = Step::new(i + 1, 1.);
            // The retained rows begin at 88. The first long episode has
            // an internal zero discount, which leaves the history intact.
            match i {
                91 | 129 | 153 => next.end = End::Truncated,
                92 | 152 => next.end = End::Terminated,
                105 | 155 => next.discount = 0.,
                _ => {}
            }
            Transition {
                observation: i,
                action: (),
                info: (),
                next,
            }
        }));
        // The hot prefix forces sharing before the remaining scattered
        // starts. Include repeated starts and both sides of every reset.
        let mut starts = vec![23; 128];
        starts.extend(0..replay.len());
        starts.extend([0, 3, 4, 5, 40, 41, 42, 64, 65, 66, 72, 72]);
        Rng::new(41).shuffle(&mut starts[128..]);
        for (history, length) in [
            (0, 1),
            (3, 7),
            (17, 13),
            (usize::MAX, 1),
            (0, usize::MAX),
            (usize::MAX, usize::MAX),
        ] {
            let length = NonZeroUsize::new(length).unwrap();
            let windows = replay
                .sequences(starts.iter().copied().map(Some), history, length)
                .unwrap();
            assert_eq!(windows.len(), starts.len());
            for (&start, w) in starts.iter().zip(&windows) {
                let first = start
                    - (0..start)
                        .rev()
                        .take(history)
                        .take_while(|&i| !replay.get(i).unwrap().next.end.done())
                        .count();
                let last = (start..replay.len())
                    .take(length.get())
                    .find(|&i| replay.get(i).unwrap().next.end.done())
                    .map_or(start.saturating_add(length.get()).min(replay.len()), |i| {
                        i + 1
                    });
                assert_eq!(w.start(), start);
                assert!(std::ptr::eq(w.first_step(), replay.get(start).unwrap()));
                assert!(
                    w.history()
                        .map(|r| r.observation)
                        .eq(88 + first..88 + start)
                );
                assert!(w.steps().map(|r| r.observation).eq(88 + start..88 + last));
            }
        }
    }

    #[test]
    fn ordered_pairs_have_equal_probability_without_replacement() {
        let mut rng = Rng::new(1111);
        let mut replay = Replay::new(NonZeroUsize::new(3).unwrap());
        replay.extend(0..3);
        let mut counts = [[0_i32; 3]; 3];
        for _ in 0..12_000 {
            let pair = replay.sample_distinct(&mut rng, 2).unwrap();
            counts[*pair[0]][*pair[1]] += 1;
        }
        for (i, row) in counts.iter().enumerate() {
            for (j, n) in row.iter().enumerate() {
                let expected = if i == j { 0 } else { 2_000 };
                assert!((n - expected).abs() < 156);
            }
        }
    }
}
