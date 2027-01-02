//! Allocate data augmentation views without changing replay order.

use std::collections::HashMap;

const NONE: usize = usize::MAX;

/// Cycle through all views of each sample independently. The first
/// appearance uses the batch index plus the slot index, modulo `views`.
/// Later appearances advance by `stride`. The order of a prefix never
/// depends on future batches. Regenerate the plan after resampling IDs.
///
/// Use this for arbitrary batch sizes or view counts. For exact balance
/// within each batch as well, see [`balanced_views`].
///
/// Returns `None` for an empty batch width, a zero number of views,
/// or a stride that cannot visit every view from its initial phase.
///
/// ```
/// use arbolearn::learning::cyclic_views;
/// let ids = [[7, 7, 8], [8, 7, 7]];
/// assert_eq!(cyclic_views(&ids, 5, 2), Some(vec![[0, 2, 2], [4, 4, 1]]));
/// ```
#[must_use]
pub fn cyclic_views<const N: usize>(
    batches: &[[usize; N]],
    views: usize,
    stride: usize,
) -> Option<Vec<[usize; N]>> {
    cycle::<N, false>(batches, views, stride)
}

/// Alternate the original sample (view zero) with transformed samples.
/// Every ID starts with the original, including an ID first seen late in
/// a batch. The transformed occurrences cycle over `1..views`, starting
/// at one plus the first (batch index + slot) modulo `views - 1`.
///
/// Use this for a short replay schedule where the model should encounter
/// the original input at least once. A longer schedule gives half the
/// weight to the original. For equal exposure to every orientation, use
/// [`cyclic_views`]. Regenerate the plan if the sample order changes.
///
/// Returns `None` for zero batch width, fewer than two views, or a stride
/// that does not cycle through every transformed view.
///
/// ```
/// use arbolearn::learning::alternating_views;
/// let ids = [[7, 7, 8], [8, 7, 7]];
/// assert_eq!(alternating_views(&ids, 4, 2), Some(vec![[0, 1, 0], [3, 0, 3]]));
/// ```
#[must_use]
pub fn alternating_views<const N: usize>(
    batches: &[[usize; N]],
    views: usize,
    stride: usize,
) -> Option<Vec<[usize; N]>> {
    cycle::<N, true>(batches, views.checked_sub(1)?, stride)
}

fn cycle<const N: usize, const ALTERNATE: bool>(
    batches: &[[usize; N]],
    views: usize,
    stride: usize,
) -> Option<Vec<[usize; N]>> {
    let (mut x, mut y) = (views, stride);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    if N == 0 || views == 0 || x != 1 {
        return None;
    }
    let step = stride % views;
    let add = |a, b| {
        if a >= views - b {
            a - (views - b)
        } else {
            a + b
        }
    };
    let mut next = HashMap::new();
    let mut result = Vec::with_capacity(batches.len());
    for (row, ids) in batches.iter().enumerate() {
        let mut j = 0;
        result.push(ids.map(|id| {
            let (code, original) = next
                .entry(id)
                .or_insert_with(|| (add(row % views, j % views), ALTERNATE));
            j += 1;
            if ALTERNATE && *original {
                *original = false;
                return 0;
            }
            let current = *code;
            *code = add(current, step);
            *original = ALTERNATE;
            current + usize::from(ALTERNATE)
        }));
    }
    Some(result)
}

/// Assign one view number to each occurrence in a fixed schedule.
/// Each batch uses every view equally often. For each sample ID, every
/// block of `views` appearances visits all views before a new block starts.
/// A partial final block has no duplicates. Sample IDs may be sparse or
/// repeated even within the same batch.
///
/// Use the assigned view to transform an observation and its action
/// targets together. For independently shuffled heads, call this function
/// separately. An assignment can depend on later batches. Retain the full
/// schedule when resuming a run. Sample IDs and positions stay untouched.
///
/// Returns `None` unless the number of views is a power of two dividing
/// the positive batch size. For `n` slots, expected time is
/// `O(n log(views))` for multiple views and storage is `O(n)`.
///
/// ```
/// use arbolearn::learning::balanced_views;
/// let order = [[7, 0, 7, 2], [7, 2, 0, 7]];
/// let views = balanced_views(&order, 4).unwrap();
/// let mut example = order.as_flattened().iter().zip(views.as_flattened())
///     .filter_map(|(&id, &view)| (id == 7).then_some(view))
///     .collect::<Vec<_>>();
/// example.sort_unstable();
/// assert_eq!(example, [0, 1, 2, 3]);
/// ```
#[must_use]
pub fn balanced_views<const N: usize>(
    batches: &[[usize; N]],
    views: usize,
) -> Option<Vec<[usize; N]>> {
    if N == 0 || !views.is_power_of_two() || !N.is_multiple_of(views) {
        return None;
    }
    let ids = batches.as_flattened();
    let mut result = vec![[0; N]; batches.len()];
    if views == 1 || ids.is_empty() {
        return Some(result);
    }
    let codes = result.as_flattened_mut();
    let mut links = vec![[NONE; 2]; ids.len()];
    let mut samples = HashMap::new();
    let mut batch = vec![NONE; views / 2];
    let mut bit = 1;
    while bit < views {
        // With `bit` low-bit patterns, each occurs exactly once in each
        // aligned block of `bit` slots and once per block of that many
        // appearances of an ID. Pair consecutive copies of each pattern
        // on both sides. Giving partners opposite next bits doubles both
        // block sizes. Each complete batch exhausts all its waiting slots.
        samples.clear();
        links.fill([NONE; 2]);
        for (i, (&id, &code)) in ids.iter().zip(&*codes).enumerate() {
            let left = batch.get_mut(code)?;
            let right = samples.entry((id, code)).or_insert(NONE);
            for (side, pending) in [left, right].into_iter().enumerate() {
                if *pending == NONE {
                    *pending = i;
                } else {
                    let j = std::mem::replace(pending, NONE);
                    *links.get_mut(j)?.get_mut(side)? = i;
                    *links.get_mut(i)?.get_mut(side)? = j;
                }
            }
        }
        // Every slot has a batch partner and at most one sample partner.
        // Start paths at unmatched sample ends, then cover the even
        // cycles. Starting in schedule order makes the choice deterministic
        // even though the hash table uses randomized keys.
        for paths in [true, false] {
            for start in 0..ids.len() {
                let &[left, right] = links.get(start)?;
                if left == NONE || paths != (right == NONE) {
                    continue;
                }
                let mut flag = (start / N + start % N) & bit;
                let mut side = 0;
                let mut at = start;
                while let Some(link) = links.get_mut(at) {
                    let [left, right] = std::mem::replace(link, [NONE; 2]);
                    if left == NONE {
                        break;
                    }
                    *codes.get_mut(at)? |= flag;
                    at = if side == 0 { left } else { right };
                    side ^= 1;
                    flag ^= bit;
                }
            }
        }
        bit *= 2;
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn verify<const N: usize>(rows: &[[usize; N]], k: usize) {
        let assigned = balanced_views(rows, k).unwrap();
        assert_eq!(assigned.len(), rows.len());
        assert_eq!(assigned, balanced_views(rows, k).unwrap());
        let mut by_id = HashMap::<usize, Vec<_>>::new();
        for (ids, views) in rows.iter().zip(&assigned) {
            for (&id, &view) in ids.iter().zip(views) {
                by_id.entry(id).or_default().push(view);
                assert!(view < k);
            }
            for view in 0..k {
                assert_eq!(views.iter().filter(|&&i| i == view).count(), N / k);
            }
        }
        for history in by_id.values() {
            for group in history.chunks(k) {
                let mut seen = vec![false; k];
                for &i in group {
                    assert!(!std::mem::replace(&mut seen[i], true));
                }
            }
        }
    }

    #[test]
    fn originals_alternate_per_id_even_with_replacement_and_sparse_keys() {
        let batches = [[usize::MAX, 7, 7, 7, usize::MAX, 7, 7, 7, 7, 7]; 5];
        let plan = alternating_views(&batches, 5, 3).unwrap();
        for prefix in 0..=batches.len() {
            assert_eq!(
                alternating_views(&batches[..prefix], 5, 3).unwrap(),
                plan[..prefix]
            );
        }
        for id in [7, usize::MAX] {
            let rows = batches
                .as_flattened()
                .iter()
                .zip(plan.as_flattened())
                .filter_map(|(&s, &v)| (s == id).then_some(v))
                .collect::<Vec<_>>();
            assert!(rows.iter().step_by(2).all(|&v| v == 0));
            let other: Vec<_> = rows.iter().skip(1).step_by(2).copied().collect();
            for group in other.as_chunks::<4>().0 {
                let mut sorted = *group;
                sorted.sort_unstable();
                assert_eq!(sorted, [1, 2, 3, 4]);
            }
        }
        assert_eq!(alternating_views(&[[5; 4]], 2, 0), Some(vec![[0, 1, 0, 1]]));
        assert!(alternating_views(&batches, 5, 2).is_none());
        assert!(alternating_views(&batches, 0, 1).is_none());
        assert!(alternating_views(&batches, 1, 1).is_none());
        assert!(alternating_views(&[[]], 3, 1).is_none());
        assert_eq!(alternating_views::<4>(&[], usize::MAX, 1), Some(vec![]));
    }

    #[test]
    fn invalid_counts_and_empty_schedules() {
        for k in [0, 3, 8, usize::MAX] {
            assert!(balanced_views(&[[0; 6]], k).is_none());
        }
        assert!(balanced_views(&[[]], 1).is_none());
        assert_eq!(balanced_views::<8>(&[], 8), Some(Vec::new()));
        verify(&[[usize::MAX; 1]], 1);
    }

    #[test]
    fn balance_survives_repeats_partial_groups_and_sparse_ids() {
        let mut rng = Rng::new(72173);
        for n in [1, 2, 3, 7, 19, 32, 79, 570] {
            let rows = (0..29)
                .map(|_| std::array::from_fn::<_, 32, _>(|_| usize::MAX - rng.index(n).unwrap()))
                .collect::<Vec<_>>();
            for k in [1, 2, 4, 8, 16, 32] {
                verify(&rows, k);
            }
            verify(&[[n; 24]; 3], 8);
        }
    }

    #[test]
    fn balanced_schedule_matches_the_record_decoder() {
        let ids = [
            [4, 1, 0, 2, 3, 4, 1, 2],
            [1, 0, 2, 1, 4, 1, 0, 3],
            [3, 2, 0, 3, 4, 2, 3, 0],
            [0, 0, 0, 0, 2, 4, 2, 1],
        ];
        assert_eq!(
            balanced_views(&ids, 8).unwrap(),
            [
                [4, 1, 3, 2, 0, 5, 6, 7],
                [3, 2, 5, 4, 6, 7, 0, 1],
                [3, 0, 5, 2, 7, 6, 4, 1],
                [6, 7, 4, 5, 3, 0, 1, 2],
            ]
        );
    }

    #[test]
    fn small_schedules_cover_paths_and_cycles() {
        for n in 0..3_usize.pow(8) {
            let ids = std::array::from_fn::<_, 8, _>(|i| (n / 3_usize.pow(i as u32)) % 3);
            let (rows, _) = ids.as_chunks::<4>();
            verify(rows, 4);
        }
    }

    #[test]
    fn unique_samples_keep_the_rotating_slot_schedule() {
        let rows =
            std::array::from_fn::<_, 19, _>(|i| std::array::from_fn::<_, 24, _>(|j| i * 24 + j));
        let plan = balanced_views(&rows, 8).unwrap();
        for (i, row) in plan.iter().enumerate() {
            for (j, &code) in row.iter().enumerate() {
                assert_eq!(code, (i + j) % 8);
            }
        }
    }
}

#[cfg(test)]
mod cycle_tests {
    use super::*;

    #[test]
    fn every_sample_visits_each_view_once_including_duplicates_and_sparse_ids() {
        let batches = (0..73)
            .map(|i| [usize::MAX, i % 3, i % 2, 0, 1])
            .collect::<Vec<_>>();
        for (count, stride) in [(1, 0), (3, 8), (5, 3), (6, 5), (8, 3), (11, 1)] {
            let plan = cyclic_views(&batches, count, stride).unwrap();
            let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
            for (&id, &view) in batches.as_flattened().iter().zip(plan.as_flattened()) {
                groups.entry(id).or_default().push(view);
            }
            for values in groups.values() {
                for chunk in values.chunks(count) {
                    assert!(chunk.iter().all(|&x| x < count));
                    let mut unique = chunk.to_vec();
                    unique.sort_unstable();
                    unique.dedup();
                    assert_eq!(chunk.len(), unique.len());
                }
            }
            assert_eq!(
                cyclic_views(batches.get(..9).unwrap(), count, stride).unwrap(),
                plan.get(..9).unwrap()
            );
        }
    }

    #[test]
    fn only_a_full_cycle_is_accepted_and_large_strides_do_not_overflow() {
        for (n, stride) in [(0, 0), (0, 1), (2, 0), (12, 9), (usize::MAX, usize::MAX)] {
            assert!(cyclic_views(&[[0]], n, stride).is_none());
        }
        assert_eq!(
            cyclic_views(&[[1, 1, 1, 1]], usize::MAX, usize::MAX - 1),
            Some(vec![[0, usize::MAX - 1, usize::MAX - 2, usize::MAX - 3]])
        );
        assert_eq!(cyclic_views::<1>(&[], 4, 3), Some(Vec::new()));
        assert!(cyclic_views(&[[]], 4, 3).is_none());
    }
}
