//! Dots and Boxes for `P` players with constant-sum box scores and extra turns (Elwyn Berlekamp, *The Dots and Boxes Game*, 2000).
//!
//! Players draw unclaimed unit segments on a `rows` by `cols` grid of boxes. Completing one or two boxes scores them for the mover and grants an extra turn; otherwise the turn advances cyclically. When all segments are drawn the game ends, and the utilities sum to `rows * cols`, declared through [`Game::constant_sum`].

use std::collections::HashMap;

use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, GeneralSum, Player};
use crate::rng::Rng;

/// Maximum grid side in boxes; `3` by `3` has 24 edges, fitting in a `u32` mask.
pub const MAX_BOXES: u8 = 3;

/// A position of `P`-player Dots and Boxes on a `rows` by `cols` grid of boxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dots<const P: usize> {
    /// Bitmask of claimed edges: horizontal edges first, then vertical edges.
    pub edges: u32,
    /// Boxes claimed by each player.
    pub scores: [u8; P],
    /// Number of box rows, in `1..=3`.
    pub rows: u8,
    /// Number of box columns, in `1..=3`.
    pub cols: u8,
    /// The player to move, in `0..P`.
    pub mover: u8,
}

impl<const P: usize> Dots<P> {
    /// Creates an empty `rows` by `cols` grid of boxes with player 0 to move.
    #[must_use]
    pub fn new(rows: u8, cols: u8) -> Self {
        assert!((2..=4).contains(&P), "expected two to four players");
        assert!((1..=MAX_BOXES).contains(&rows), "rows out of range");
        assert!((1..=MAX_BOXES).contains(&cols), "cols out of range");
        Self {
            edges: 0,
            scores: [0; P],
            rows,
            cols,
            mover: 0,
        }
    }

    /// Reaches a position with `remaining` unclaimed edges by seeded random legal play.
    #[must_use]
    pub fn random_position(rows: u8, cols: u8, remaining: u32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut state = Self::new(rows, cols);
        let mut actions = Vec::new();
        while state.remaining_edges() > remaining {
            actions.clear();
            state.legal_actions(&mut actions);
            let pick = (rng.next_u64() % actions.len() as u64) as usize;
            state.play(actions[pick]);
        }
        state
    }

    /// Total number of horizontal edges.
    const fn horiz_count(&self) -> u32 {
        (self.rows as u32 + 1) * self.cols as u32
    }

    /// Total number of edges on the grid.
    #[must_use]
    pub const fn edge_count(&self) -> u32 {
        self.horiz_count() + self.rows as u32 * (self.cols as u32 + 1)
    }

    /// Number of edges still unclaimed.
    #[must_use]
    pub const fn remaining_edges(&self) -> u32 {
        self.edge_count() - self.edges.count_ones()
    }

    /// Bitmask of the four edges enclosing box `(r, c)`.
    const fn box_mask(&self, r: u32, c: u32) -> u32 {
        let cols = self.cols as u32;
        let top = r * cols + c;
        let bottom = (r + 1) * cols + c;
        let left = self.horiz_count() + r * (cols + 1) + c;
        let right = left + 1;
        (1 << top) | (1 << bottom) | (1 << left) | (1 << right)
    }

    /// Counts how many boxes were just completed by claiming edge `edge`.
    fn completed_by(&self, edge: u32) -> u8 {
        let h = self.horiz_count();
        let rows = u32::from(self.rows);
        let cols = u32::from(self.cols);
        let mut gained = 0;
        let mut check = |r: u32, c: u32| {
            let mask = self.box_mask(r, c);
            if self.edges & mask == mask {
                gained += 1;
            }
        };
        if edge < h {
            let (r, c) = (edge / cols, edge % cols);
            if r > 0 {
                check(r - 1, c);
            }
            if r < rows {
                check(r, c);
            }
        } else {
            let v = edge - h;
            let (r, c) = (v / (cols + 1), v % (cols + 1));
            if c > 0 {
                check(r, c - 1);
            }
            if c < cols {
                check(r, c);
            }
        }
        gained
    }
}

impl<const P: usize> Game for Dots<P> {
    type Action = u8;
    type Utility = GeneralSum<P>;

    fn to_move(&self) -> Player {
        self.mover
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        let count = self.edge_count();
        out.extend(
            (0..count)
                .filter(|&e| self.edges & (1 << e) == 0)
                .map(|e| e as u8),
        );
    }

    fn play(&mut self, action: u8) {
        let edge = u32::from(action);
        self.edges |= 1 << edge;
        let gained = self.completed_by(edge);
        if gained > 0 {
            self.scores[usize::from(self.mover)] += gained;
        } else {
            self.mover = (self.mover + 1) % P as u8;
        }
    }

    fn outcome(&self) -> Option<GeneralSum<P>> {
        (self.remaining_edges() == 0).then(|| GeneralSum(self.scores.map(f64::from)))
    }

    fn key(&self) -> Option<u128> {
        let mut packed = u128::from(self.edges);
        for &s in &self.scores {
            packed = (packed << 4) | u128::from(s);
        }
        Some(
            (packed << 9)
                | (u128::from(self.rows) << 6)
                | (u128::from(self.cols) << 3)
                | u128::from(self.mover),
        )
    }

    fn utility_range(&self) -> Option<(GeneralSum<P>, GeneralSum<P>)> {
        let total = f64::from(self.rows) * f64::from(self.cols);
        Some((GeneralSum([0.0; P]), GeneralSum([total; P])))
    }

    fn constant_sum(&self) -> Option<f64> {
        Some(f64::from(self.rows) * f64::from(self.cols))
    }
}

/// Uniform priors and zero values for [`Dots`].
pub struct DotsUniform;

impl<const P: usize> Evaluator<Dots<P>> for DotsUniform {
    fn evaluate(&mut self, batch: &[&Dots<P>], out: &mut Vec<Evaluated<u8, GeneralSum<P>>>) {
        let mut actions = Vec::new();
        for state in batch {
            actions.clear();
            state.legal_actions(&mut actions);
            let n = actions.len().max(1) as f32;
            out.push(Evaluated {
                value: GeneralSum([0.0; P]),
                actions: actions.clone(),
                priors: vec![1.0 / n; actions.len()],
            });
        }
    }
}

/// Sorted, deduplicated set of `max^n` value vectors of `state` over all tie-breaks, memoized by [`Game::key`].
#[must_use]
pub fn maxn_values<const P: usize>(
    state: &Dots<P>,
    memo: &mut HashMap<u128, Vec<[f64; P]>>,
) -> Vec<[f64; P]> {
    let key = state.key().unwrap_or(0);
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }
    if let Some(u) = state.outcome() {
        memo.insert(key, vec![u.0]);
        return vec![u.0];
    }
    let mover = usize::from(state.mover);
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    let mut best = f64::NEG_INFINITY;
    let mut out = Vec::new();
    for action in actions {
        let mut next = *state;
        next.play(action);
        for v in maxn_values(&next, memo) {
            if v[mover] > best {
                best = v[mover];
                out.clear();
                out.push(v);
            } else if v[mover] == best {
                out.push(v);
            }
        }
    }
    out.sort_by(|a, b| {
        a.iter()
            .zip(b)
            .fold(std::cmp::Ordering::Equal, |ord, (x, y)| {
                ord.then_with(|| x.total_cmp(y))
            })
    });
    out.dedup();
    memo.insert(key, out.clone());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_box_capture_scores_two_and_keeps_turn() {
        // On a 1 by 2 grid, horizontal edges are 0..4 and vertical edges are 4..7; edge 5 divides the two boxes.
        let mut g = Dots::<3>::new(1, 2);
        for e in [0, 1, 2, 3, 4] {
            g.play(e);
        }
        g.play(6);
        let mover = g.mover;
        g.play(5);
        assert_eq!(g.mover, mover);
        assert_eq!(g.scores[usize::from(mover)], 2);
        assert_eq!(g.outcome().map(|u| u.0.iter().sum::<f64>()), Some(2.0));
    }

    #[test]
    fn one_by_one_constant_sum_matches_grid_size() {
        let mut memo = HashMap::new();
        let vals = maxn_values(&Dots::<3>::new(1, 1), &mut memo);
        assert_eq!(vals, vec![[1.0, 0.0, 0.0]]);
        assert_eq!(Dots::<3>::new(2, 2).constant_sum(), Some(4.0));
    }
}
