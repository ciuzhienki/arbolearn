use std::cmp::Reverse;

/// Comparing these keys follows total floating-point order, with ties going to the lower edge index.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Entry {
    score: u64,
    edge: Reverse<usize>,
}

impl Entry {
    /// Even a score with the smallest possible rank beats this entry at any real index.
    const EMPTY: Self = Self {
        score: 0,
        edge: Reverse(usize::MAX),
    };

    fn new(edge: usize, score: f64) -> Self {
        Self {
            score: rank(score),
            edge: Reverse(edge),
        }
    }
}

/// One current score per edge. Replacing a score can move it in either
/// direction, without leaving obsolete entries in a queue. A missing score
/// drops the edge from consideration. Ties prefer the lower index.
#[derive(Clone, Debug, Default)]
pub(crate) struct Tournament {
    nodes: Vec<Entry>,
}

impl Tournament {
    #[cfg(feature = "search")]
    #[inline]
    pub(crate) fn best(scores: impl Iterator<Item = (usize, f64)>) -> Option<usize> {
        scores
            .map(|(edge, x)| Entry::new(edge, x))
            .max()
            .map(|top| top.edge.0)
    }

    #[cfg(feature = "search")]
    #[inline]
    pub(crate) fn decrease_winner(&mut self, edge: usize, score: Option<f64>) {
        debug_assert_eq!(Some(edge), self.winner());
        debug_assert!(
            score.is_none_or(|x| self
                .nodes
                .get(1)
                .is_some_and(|&top| Entry::new(edge, x) <= top)),
            "marginals must not increase"
        );
        self.replace(edge, score);
    }

    pub(crate) fn reset(&mut self, scores: impl ExactSizeIterator<Item = Option<f64>>) {
        // Leaves occupy n..2*n and winners 1..n, also for non-power-of-two widths.
        let n = scores.len();
        let tree = &mut self.nodes;
        tree.clear();
        tree.reserve(2 * n);
        tree.resize(n, Entry::EMPTY);
        tree.extend(
            scores
                .enumerate()
                .map(|(edge, score)| score.map_or(Entry::EMPTY, |x| Entry::new(edge, x))),
        );
        for i in (1..n).rev() {
            let Some(&[a, b]) = tree.get(2 * i..2 * i + 2) else {
                return;
            };
            if let Some(parent) = tree.get_mut(i) {
                *parent = a.max(b);
            }
        }
    }

    #[inline]
    pub(crate) fn winner(&self) -> Option<usize> {
        let edge = self.nodes.get(1)?.edge.0;
        (edge != usize::MAX).then_some(edge)
    }

    #[inline]
    pub(crate) fn replace(&mut self, edge: usize, score: Option<f64>) {
        let tree = &mut self.nodes;
        let n = tree.len() / 2;
        if edge >= n {
            return;
        }
        let mut next = score.map_or(Entry::EMPTY, |x| Entry::new(edge, x));
        let mut i = n + edge;
        while i > 1 {
            if let Some(slot) = tree.get_mut(i) {
                *slot = next;
            }
            if let Some(&peer) = tree.get(i ^ 1) {
                next = next.max(peer);
            }
            i /= 2;
        }
        if let Some(root) = tree.get_mut(1) {
            *root = next;
        }
    }
}

/// Unsigned keys in the order of `f64::total_cmp`. Negative magnitudes run backwards, including the two zeros at the join.
pub(crate) fn rank(score: f64) -> u64 {
    let bits = score.to_bits();
    let sign = 1 << 63;
    if bits & sign == 0 { bits | sign } else { !bits }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn tournament_updates_can_move_non_winners_in_either_direction() {
        let mut tournament = Tournament::default();
        let mut rng = Rng::new(71);
        for n in [0, 1, 3, 31, 64, 90, 5, 0] {
            let mut scores = vec![None; n];
            tournament.reset(scores.iter().copied());
            assert_eq!(tournament.winner(), None);
            for _ in 0..n * 12 {
                let edge = rng.index(n).unwrap();
                let score = rng.index(8).unwrap();
                scores[edge] = (score != 0).then_some(score as f64);
                tournament.replace(edge, scores[edge]);
                let winner = scores
                    .iter()
                    .enumerate()
                    .filter_map(|(e, x)| x.map(|s| Entry::new(e, s)))
                    .max()
                    .map(|e| e.edge.0);
                assert_eq!(tournament.winner(), winner);
            }
        }
    }
}
