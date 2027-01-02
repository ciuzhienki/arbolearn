//! Pool the evidence for a physical action before applying a root rule.

use super::{Branch, Error, Samples, Utility, finite};
use std::collections::HashMap;
use std::hash::Hash;
use std::num::NonZeroUsize;

/// How to treat several slots for the same action. Both variants give the weighted mean over all visits, including zero returns. Neither changes which branches were searched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// Keep the labels, counts, and order of the original proposals. A repeated action still gets multiple slots under a score rule.
    ShareMeans,
    /// Return one slot per distinct key, in order of first appearance. Its label is the first proposal and its visits are summed. Score rules now count each distinct action once.
    Merge,
}

impl<A, U: Utility> Branch<A, U> {
    /// Combine observed returns for the same action before applying a [root rule](super::Rule). Calls `key` once per branch in input order. An empty input gives an empty result.
    ///
    /// Each utility coordinate uses `sum(visits * value) / sum(visits)`, rounded once from the supplied means. To retain all the precision of the original returns across workers, merge [branch samples](super::BranchSamples) before computing means.
    ///
    /// Combine disjoint visits to the same decision with comparable returns. Keep different information sets separate and count inherited visits only once. Adaptive search can allocate visits differently in each tree. The pooled mean describes the visits made and need not be an unbiased estimate of the result of a single larger search.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoVisits`] for any unvisited branch, [`Error::NonFinite`] for a non-finite coordinate and [`Error::Dimensions`] for a utility with no players or a total visit count above `u64::MAX`.
    ///
    /// ```
    /// use arbolearn::root::{Branch, Pooling, Rule};
    /// let draws = vec![Branch::new('a', 1.), Branch::new('b', 2.), Branch::new('a', 0.)];
    /// let actions = Branch::pooled_by(draws, Pooling::Merge, |&a| a)?;
    /// assert_eq!(actions[0], Branch { action: 'a', value: 0.5, visits: 2 });
    /// assert_eq!(Rule::GREEDY.targets(0, actions)?.policy, [('a', 0.), ('b', 1.)]);
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    pub fn pooled_by<K: Eq + Hash>(
        mut branches: Vec<Self>,
        mode: Pooling,
        mut key: impl FnMut(&A) -> K,
    ) -> Result<Vec<Self>, Error> {
        mode.apply(
            &mut branches,
            u64::MAX,
            |b| key(&b.action),
            |b| (b.visits, b.value),
            |b, visits, value, _| {
                b.visits = visits;
                b.value = value;
            },
        )?;
        Ok(branches)
    }
}

struct Group {
    first: usize,
    visits: u64,
}

impl Group {
    fn slots(&self, next: &[Option<NonZeroUsize>]) -> impl Iterator<Item = usize> {
        std::iter::successors(Some(self.first), move |&i| {
            next.get(i)?.map(NonZeroUsize::get)
        })
    }

    // Each link came from enumerating these rows. Keep one exact accumulator live at a time, independent of the number of groups or players.
    #[allow(clippy::indexing_slicing)]
    fn mean<T, U: Utility>(
        &self,
        rows: &[T],
        next: &[Option<NonZeroUsize>],
        read: &impl Fn(&T) -> (u64, U),
    ) -> U {
        if next.get(self.first).is_none_or(Option::is_none) {
            return read(&rows[self.first]).1;
        }
        U::from_coordinates(|player| {
            Samples::counted(self.slots(next).map(|i| {
                let (visits, value) = read(&rows[i]);
                (visits, value.of(player))
            }))
        })
    }
}

impl Pooling {
    // Keep each caller's labels and storage. The total is checked against its count type before any slot is changed.
    pub(crate) fn apply<T, K: Eq + Hash, U: Utility>(
        self,
        rows: &mut Vec<T>,
        limit: u64,
        mut key: impl FnMut(&T) -> K,
        read: impl Fn(&T) -> (u64, U),
        write: impl Fn(&mut T, u64, U, u64),
    ) -> Result<(), Error> {
        if U::PLAYERS == 0 {
            return Err(Error::Dimensions);
        }
        let mut ids = HashMap::new();
        let mut groups = Vec::new();
        let mut next = Vec::new();
        let mut total = 0u64;
        for (i, row) in rows.iter().enumerate() {
            let (visits, value) = read(row);
            if visits == 0 {
                return Err(Error::NoVisits);
            }
            if !finite(value) {
                return Err(Error::NonFinite);
            }
            total = total
                .checked_add(visits)
                .filter(|&n| n <= limit)
                .ok_or(Error::Dimensions)?;
            let id = *ids.entry(key(row)).or_insert_with(|| {
                groups.push(Group {
                    first: i,
                    visits: 0,
                });
                groups.len() - 1
            });
            let group = groups.get_mut(id).ok_or(Error::Dimensions)?;
            group.visits += visits;
            if group.first != i {
                // Insert duplicates after the first slot. Exact sums are independent of link order. Every duplicate has a positive index.
                if next.is_empty() {
                    next.resize(rows.len(), None);
                }
                let head = next.get_mut(group.first).ok_or(Error::Dimensions)?;
                let tail = std::mem::replace(head, NonZeroUsize::new(i));
                *next.get_mut(i).ok_or(Error::Dimensions)? = tail;
            }
        }
        drop(ids);
        for (id, group) in groups.iter().enumerate() {
            let mean = group.mean(rows, &next, &read);
            match self {
                Self::Merge => {
                    // First appearances increase, so both slots precede every unread group. Move the first label without cloning it.
                    if id != group.first {
                        rows.swap(id, group.first);
                    }
                    let row = rows.get_mut(id).ok_or(Error::Dimensions)?;
                    write(row, group.visits, mean, total);
                }
                Self::ShareMeans => {
                    for i in group.slots(&next) {
                        let row = rows.get_mut(i).ok_or(Error::Dimensions)?;
                        let visits = read(row).0;
                        write(row, visits, mean, total);
                    }
                }
            }
        }
        if self == Self::Merge {
            rows.truncate(groups.len());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{BranchSamples, Rule};
    use crate::utility::GeneralSum;

    #[test]
    fn merge_moves_the_first_label_and_preserves_every_players_score() {
        #[derive(Debug, PartialEq)]
        struct Label(char, usize);

        let rows: Vec<_> = [
            ('a', 2, [4., -2.]),
            ('a', 4, [1., 1.]),
            ('b', 1, [1., 1.]),
            ('c', 2, [1.5, 3.]),
            ('a', 3, [0., 5.]),
            ('b', 1, [3., -1.]),
            ('d', 1, [0., 1.]),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (action, visits, value))| Branch {
            action: Label(action, i),
            visits,
            value: GeneralSum(value),
        })
        .collect();
        let storage = rows.as_ptr();
        let mut calls = Vec::new();
        let merged = Branch::pooled_by(rows, Pooling::Merge, |a| {
            calls.push(a.1);
            a.0
        })
        .unwrap();
        assert_eq!(calls, [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(merged.as_ptr(), storage);
        assert_eq!(
            merged,
            [
                ('a', 0, 9, [12. / 9., 15. / 9.]),
                ('b', 2, 2, [2., 0.]),
                ('c', 3, 2, [1.5, 3.]),
                ('d', 6, 1, [0., 1.]),
            ]
            .map(|(action, i, visits, value)| Branch {
                action: Label(action, i),
                visits,
                value: GeneralSum(value),
            })
        );
        let target = Rule::GREEDY.targets(1, merged).unwrap();
        assert_eq!(target.value, Some(GeneralSum([1.5, 3.])));
    }

    #[test]
    fn counts_above_float_precision_keep_the_last_visit() {
        let n = u64::MAX / 2;
        let rows = [
            Branch {
                action: 'a',
                visits: n,
                value: GeneralSum([-1., 4.]),
            },
            Branch {
                action: 'b',
                visits: n + 1,
                value: GeneralSum([1., 4.]),
            },
        ];
        let mut stream = BranchSamples::new();
        for row in rows {
            stream.observe_n(row.value, row.visits).unwrap();
        }
        let expected = stream.branch('a').unwrap();
        assert_eq!(expected.visits, u64::MAX);
        assert_eq!(expected.value, GeneralSum([1. / u64::MAX as f64, 4.]));
        let merged = Branch::pooled_by(rows.to_vec(), Pooling::Merge, |_| ()).unwrap();
        assert_eq!(merged, [expected]);
        let shared = Branch::pooled_by(rows.to_vec(), Pooling::ShareMeans, |_| ()).unwrap();
        assert_eq!(
            shared,
            rows.map(|b| Branch {
                value: expected.value,
                ..b
            })
        );
    }

    #[test]
    fn invalid_slots_are_rejected_before_combining() {
        let first = Branch::new('a', GeneralSum([1., 0.]));
        for mode in [Pooling::Merge, Pooling::ShareMeans] {
            let pool = |rows| Branch::pooled_by(rows, mode, |&a| a);
            assert_eq!(pool(vec![]), Ok(vec![]));
            assert_eq!(pool(vec![first]), Ok(vec![first]));
            assert_eq!(
                pool(vec![first, Branch { visits: 0, ..first }]),
                Err(Error::NoVisits)
            );
            assert_eq!(
                pool(vec![first, Branch::new('a', GeneralSum([0., f64::NAN]))]),
                Err(Error::NonFinite)
            );
            for action in ['a', 'b'] {
                let last = Branch {
                    action,
                    visits: u64::MAX,
                    ..first
                };
                assert_eq!(pool(vec![first, last]), Err(Error::Dimensions));
            }
        }
    }
}
