//! Keep shared observations on the same side of a validation split.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::{fmt, hash::Hash};

/// There must be at least two folds, each holding a whole group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldError {
    TooFewFolds,
    TooFewGroups { available: usize, requested: usize },
}

impl fmt::Display for FoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewFolds => f.write_str("expected at least two folds"),
            Self::TooFewGroups {
                available,
                requested,
            } => write!(
                f,
                "only {available} independent groups for {requested} folds"
            ),
        }
    }
}
impl std::error::Error for FoldError {}

/// Assign each row to one of `count` folds, keeping rows with a shared
/// key together. Keys can represent episode IDs or canonical observations
/// at a root and the successors used to fit its value function. Overlap
/// is transitive. A row without keys forms a group of its own.
///
/// Groups are assigned largest first to the least populated fold. Break
/// ties by first occurrence and fold index. Fold numbering is stable
/// across hash seeds and permutations of the keys within a row. Order
/// independent rows randomly before splitting if their order carries
/// information. The grouping only protects the keys supplied by the caller.
///
/// ```
/// use arbolearn::learning::grouped_folds;
/// // Each training pair includes both endpoints of a transition.
/// let folds = grouped_folds(2, [[1, 2], [3, 4], [2, 5], [6, 4]])?;
/// assert_eq!(folds, [0, 1, 0, 1]);
/// # Ok::<(), arbolearn::learning::FoldError>(())
/// ```
///
/// # Errors
///
/// Returns [`FoldError`] for fewer than two folds or fewer disjoint
/// groups than folds. Every successful fold is nonempty.
#[allow(clippy::indexing_slicing)]
pub fn grouped_folds<K: Eq + Hash>(
    count: usize,
    rows: impl IntoIterator<Item = impl IntoIterator<Item = K>>,
) -> Result<Vec<usize>, FoldError> {
    if count < 2 {
        return Err(FoldError::TooFewFolds);
    }
    let mut owner = HashMap::new();
    let mut sets = Vec::new();
    for keys in rows {
        let row = sets.len();
        sets.push(Group {
            parent: row,
            first: row,
            size: 1,
        });
        for key in keys {
            // Both endpoints are assigned here, never by an input key.
            let prior = *owner.entry(key).or_insert(row);
            if row != prior {
                join(&mut sets, row, prior);
            }
        }
    }
    drop(owner);
    let mut groups = sets
        .iter()
        .enumerate()
        .filter_map(|(i, group)| {
            (group.parent == i).then_some((Reverse(group.size), group.first, i))
        })
        .collect::<Vec<_>>();
    if groups.len() < count {
        return Err(FoldError::TooFewGroups {
            available: groups.len(),
            requested: count,
        });
    }
    groups.sort_unstable();
    let mut load = (0..count)
        .map(|i| Reverse((0, i)))
        .collect::<BinaryHeap<_>>();
    let mut assigned = vec![0; sets.len()];
    for (Reverse(size), _, root) in groups {
        let mut least = load.peek_mut().ok_or(FoldError::TooFewFolds)?;
        let Reverse((rows, id)) = *least;
        assigned[root] = id;
        *least = Reverse((rows + size, id));
    }
    for i in 0..sets.len() {
        assigned[i] = assigned[find(&mut sets, i)];
    }
    Ok(assigned)
}

struct Group {
    parent: usize,
    first: usize,
    size: usize,
}

// Every parent is an existing row. Compress paths while walking them.
#[allow(clippy::indexing_slicing)]
fn find(groups: &mut [Group], mut i: usize) -> usize {
    while groups[i].parent != i {
        groups[i].parent = groups[groups[i].parent].parent;
        i = groups[i].parent;
    }
    i
}

#[allow(clippy::indexing_slicing)]
fn join(groups: &mut [Group], a: usize, b: usize) {
    let (mut i, mut j) = (find(groups, a), find(groups, b));
    if i == j {
        return;
    }
    if groups[i].size < groups[j].size {
        std::mem::swap(&mut i, &mut j);
    }
    groups[j].parent = i;
    groups[i].first = groups[i].first.min(groups[j].first);
    groups[i].size += groups[j].size;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_children_and_transitive_aliases_stay_together() -> Result<(), FoldError> {
        let rows = [
            vec![1, 2],
            vec![3],
            vec![4],
            vec![2, 4, 4],
            vec![5],
            vec![],
            vec![6, 3],
        ];
        let first = grouped_folds(3, &rows)?;
        assert_eq!(first, [0, 1, 0, 0, 2, 2, 1]);
        let again = grouped_folds(3, rows.iter().map(|keys| keys.iter().rev()))?;
        assert_eq!(again, first);
        assert_eq!(grouped_folds(1, &rows), Err(FoldError::TooFewFolds));
        assert_eq!(
            grouped_folds(5, &rows),
            Err(FoldError::TooFewGroups {
                available: 4,
                requested: 5
            })
        );
        Ok(())
    }

    #[test]
    fn every_connected_chain_is_indivisible() {
        let chain = (0..10_000).map(|i| [i, i + 1]);
        assert_eq!(
            grouped_folds(2, chain),
            Err(FoldError::TooFewGroups {
                available: 1,
                requested: 2
            })
        );
        let distinct = (0..7).map(|i| [i, i]);
        assert_eq!(grouped_folds(3, distinct), Ok(vec![0, 1, 2, 0, 1, 2, 0]));
    }
}
