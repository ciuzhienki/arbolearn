//! Hex, the two-player connection game without draws (Piet Hein, 1942; John Nash, 1947).
//!
//! Players alternate placing stones on an `n` by `n` rhombus without a swap rule. Player 0 connects the top edge (`row == 0`) to the bottom edge (`row == n - 1`), and player 1 connects the left edge (`col == 0`) to the right edge (`col == n - 1`). Every full board yields a unique winner, so outcomes lie in `{-1, 1}`.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::game::{Game, Player, ZeroSum};

/// Maximum board side supported by [`Hex`].
pub const MAX_SIDE: u8 = 8;

/// The six axial neighbors on the Hex grid, giving acute corners at `(0, 0)` and `(n - 1, n - 1)`.
const NEIGHBORS: [(i8, i8); 6] = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)];

/// A position of Hex on an `n` by `n` board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hex {
    /// Squares in row-major order: 0 empty, 1 player 0, 2 player 1.
    pub cells: [u8; 64],
    /// Side length of the board, in `1..=8`.
    pub n: u8,
    /// The player to move (0 or 1).
    pub to_move: u8,
    /// Winning player (1 or 2), or 0 while the game continues.
    pub winner: u8,
}

impl Hex {
    /// Creates an empty `n` by `n` Hex board with player 0 to move.
    #[must_use]
    pub fn new(n: u8) -> Self {
        assert!((1..=MAX_SIDE).contains(&n), "side out of range");
        Self {
            cells: [0; 64],
            n,
            to_move: 0,
            winner: 0,
        }
    }

    /// Whether `stone` (1 for player 0, 2 for player 1) connects its two opposite edges.
    fn connects(&self, stone: u8) -> bool {
        let n = usize::from(self.n);
        let mut seen = [false; 64];
        let mut stack = [0_usize; 64];
        let mut top = 0;
        for i in 0..n {
            let start = if stone == 1 { i } else { i * n };
            if self.cells[start] == stone {
                seen[start] = true;
                stack[top] = start;
                top += 1;
            }
        }
        let side = i16::from(self.n);
        while top > 0 {
            top -= 1;
            let sq = stack[top];
            let (r, c) = (sq / n, sq % n);
            if (stone == 1 && r + 1 == n) || (stone == 2 && c + 1 == n) {
                return true;
            }
            for (dr, dc) in NEIGHBORS {
                let (nr, nc) = (r as i16 + i16::from(dr), c as i16 + i16::from(dc));
                if !(0..side).contains(&nr) || !(0..side).contains(&nc) {
                    continue;
                }
                let next = nr as usize * n + nc as usize;
                if !seen[next] && self.cells[next] == stone {
                    seen[next] = true;
                    stack[top] = next;
                    top += 1;
                }
            }
        }
        false
    }

    /// Exact outcome for player 0 (`1` or `-1`), by memoized alpha-beta search.
    #[must_use]
    pub fn solve(&self, memo: &mut HashMap<u128, i8>) -> i8 {
        if self.winner != 0 {
            return if self.winner == 1 { 1 } else { -1 };
        }
        let key = self.key().unwrap_or(0);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let target: i8 = if self.to_move == 0 { 1 } else { -1 };
        let count = usize::from(self.n) * usize::from(self.n);
        let mut best = -target;
        for sq in 0..count {
            if self.cells[sq] != 0 {
                continue;
            }
            let mut next = *self;
            next.play(sq as u8);
            if next.solve(memo) == target {
                best = target;
                break;
            }
        }
        memo.insert(key, best);
        best
    }
}

impl Game for Hex {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.winner != 0 {
            return;
        }
        let count = usize::from(self.n) * usize::from(self.n);
        out.extend((0..count).filter(|&i| self.cells[i] == 0).map(|i| i as u8));
    }

    fn play(&mut self, action: u8) {
        let stone = self.to_move + 1;
        self.cells[usize::from(action)] = stone;
        if self.connects(stone) {
            self.winner = stone;
        }
        self.to_move ^= 1;
    }

    fn outcome(&self) -> Option<ZeroSum> {
        match self.winner {
            1 => Some(ZeroSum(1.0)),
            2 => Some(ZeroSum(-1.0)),
            _ => None,
        }
    }

    fn key(&self) -> Option<u128> {
        let count = usize::from(self.n) * usize::from(self.n);
        if count * 2 + 5 <= 128 {
            let packed = self.cells[..count]
                .iter()
                .fold(0_u128, |acc, &c| (acc << 2) | u128::from(c));
            Some((packed << 5) | (u128::from(self.n) << 1) | u128::from(self.to_move))
        } else {
            let mut low = DefaultHasher::new();
            self.hash(&mut low);
            let mut high = DefaultHasher::new();
            (0x9e37_u64, self).hash(&mut high);
            Some((u128::from(high.finish()) << 64) | u128::from(low.finish()))
        }
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        Some((ZeroSum(-1.0), ZeroSum(1.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_player_wins_small_boards() {
        let mut memo = HashMap::new();
        for n in 1..=3 {
            memo.clear();
            assert_eq!(Hex::new(n).solve(&mut memo), 1, "side {n}");
        }
    }

    #[test]
    fn obtuse_diagonal_connects_and_acute_diagonal_does_not() {
        let mut g = Hex::new(2);
        // `(0, 1)` and `(1, 0)` are adjacent obtuse corners.
        g.cells[1] = 1;
        g.cells[2] = 1;
        assert!(g.connects(1));
        assert!(!g.connects(2));
        // `(0, 0)` and `(1, 1)` are acute corners and do not touch.
        let mut h = Hex::new(2);
        h.cells[0] = 1;
        h.cells[3] = 1;
        assert!(!h.connects(1));
    }

    #[test]
    fn three_by_three_acute_corner_loses_and_obtuse_corner_wins() {
        let mut memo = HashMap::new();
        for (sq, want) in [(0, -1), (2, 1), (4, 1), (6, 1), (8, -1)] {
            let mut g = Hex::new(3);
            g.play(sq);
            assert_eq!(g.solve(&mut memo), want, "opening {sq}");
        }
    }
}
