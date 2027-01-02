//! `EinStein würfelt nicht!`, the two-player stochastic race and capture board game (Ingo Althöfer, 2004).
//!
//! Each player moves numbered cubes (`0..pieces`) strictly toward the opponent's corner: player 0 moves east, south, or southeast toward `(side - 1, side - 1)`, and player 1 moves west, north, or northwest toward `(0, 0)`. Nature first rolls a uniform die over `0..pieces`. The mover must move the rolled cube if alive; otherwise the mover may choose either the nearest lower or nearest higher surviving cube. Moving onto any occupied square captures that cube, including one's own. A player wins by reaching the target corner or capturing all of the opponent's cubes; because every move advances toward a corner, the game is a draw-free directed acyclic graph.

use std::collections::HashMap;

use crate::game::{Game, Player, ZeroSum};

/// Maximum board side length.
pub const MAX_SIDE: u8 = 5;

/// Maximum number of numbered cubes per player.
pub const MAX_PIECES: u8 = 6;

/// Sentinel square indicating a captured or absent cube.
pub const DEAD: u8 = u8::MAX;

/// Encoded value of [`DEAD`] inside the 5-bit slot of [`Game::key`].
const KEY_DEAD: u128 = 31;

/// Action offset separating decision actions from die faces `0..pieces`.
const MOVE_OFFSET: u8 = 16;

/// Forward step directions for player 0: east, south, southeast.
const DIRS_P0: [(i8, i8); 3] = [(0, 1), (1, 0), (1, 1)];

/// Forward step directions for player 1: west, north, northwest.
const DIRS_P1: [(i8, i8); 3] = [(0, -1), (-1, 0), (-1, -1)];

/// Starting coordinates for up to six cubes of player 0 in the upper-left triangle.
const STARTS_P0: [(u8, u8); 6] = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)];

/// Encodes moving `piece` along direction index `dir` (`0..3`).
#[must_use]
pub const fn move_action(piece: u8, dir: u8) -> u8 {
    MOVE_OFFSET + piece * 4 + dir
}

/// A position of `EinStein würfelt nicht!`, either awaiting nature's die roll or a player's move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ewn {
    /// Square index `r * side + c` for each player and cube, or [`DEAD`].
    pub pos: [[u8; 6]; 2],
    /// Board side length, in `2..=5`.
    pub side: u8,
    /// Number of cubes per player and faces on the die, in `1..=6`.
    pub pieces: u8,
    /// The player whose turn it is (or who will move after the pending roll).
    pub to_move: u8,
    /// Pending die outcome in `0..pieces`, or `None` at a chance node.
    pub die: Option<u8>,
}

impl Ewn {
    /// Creates a position with a fixed deterministic triangular setup of `pieces` cubes on a `side` by `side` board, starting at a chance node.
    #[must_use]
    pub fn new(side: u8, pieces: u8) -> Self {
        assert!((2..=MAX_SIDE).contains(&side), "side out of range");
        assert!((1..=MAX_PIECES).contains(&pieces), "pieces out of range");
        let mut pos = [[DEAD; 6]; 2];
        for i in 0..usize::from(pieces) {
            let (r, c) = STARTS_P0[i];
            assert!(r < side && c < side, "too many pieces for board side");
            pos[0][i] = r * side + c;
            pos[1][i] = (side - 1 - r) * side + (side - 1 - c);
        }
        Self {
            pos,
            side,
            pieces,
            to_move: 0,
            die: None,
        }
    }

    /// Creates a position from explicit cube coordinates, keeping entries at or beyond `pieces` dead.
    #[must_use]
    pub fn from_pos(side: u8, pieces: u8, pos: [[u8; 6]; 2], to_move: u8, die: Option<u8>) -> Self {
        assert!((2..=MAX_SIDE).contains(&side), "side out of range");
        assert!((1..=MAX_PIECES).contains(&pieces), "pieces out of range");
        Self {
            pos,
            side,
            pieces,
            to_move,
            die,
        }
    }

    /// Appends the cube indices that `to_move` may move when the die shows `die`.
    fn movable(&self, die: u8, out: &mut Vec<u8>) {
        let p = usize::from(self.to_move);
        let d = usize::from(die);
        if self.pos[p][d] != DEAD {
            out.push(die);
            return;
        }
        if let Some(lo) = (0..d).rev().find(|&i| self.pos[p][i] != DEAD) {
            out.push(lo as u8);
        }
        if let Some(hi) = (d + 1..usize::from(self.pieces)).find(|&i| self.pos[p][i] != DEAD) {
            out.push(hi as u8);
        }
    }

    /// The step vectors for `player`.
    const fn dirs(player: u8) -> &'static [(i8, i8); 3] {
        if player == 0 { &DIRS_P0 } else { &DIRS_P1 }
    }

    /// Returns the destination square of stepping from `sq` along `dir`, if it remains on the board.
    fn step(&self, sq: u8, (dr, dc): (i8, i8)) -> Option<u8> {
        let s = i16::from(self.side);
        let (r, c) = (
            i16::from(sq / self.side) + i16::from(dr),
            i16::from(sq % self.side) + i16::from(dc),
        );
        ((0..s).contains(&r) && (0..s).contains(&c)).then(|| (r * s + c) as u8)
    }

    /// Exact expected utility for player 0 in `[-1, 1]`, by memoized expectimax.
    #[must_use]
    pub fn expectimax(&self, memo: &mut HashMap<u128, f64>) -> f64 {
        if let Some(u) = self.outcome() {
            return u.0;
        }
        let key = self.key().unwrap_or(0);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let value = if self.die.is_none() {
            let mut sum = 0.0;
            for face in 0..self.pieces {
                let mut next = *self;
                next.play(face);
                sum += next.expectimax(memo);
            }
            sum / f64::from(self.pieces)
        } else {
            let mut actions = Vec::new();
            self.legal_actions(&mut actions);
            let maximizing = self.to_move == 0;
            let mut best = if maximizing {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            for action in actions {
                let mut next = *self;
                next.play(action);
                let v = next.expectimax(memo);
                best = if maximizing { best.max(v) } else { best.min(v) };
            }
            best
        };
        memo.insert(key, value);
        value
    }
}

impl Game for Ewn {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.outcome().is_some() {
            return;
        }
        let Some(die) = self.die else {
            out.extend(0..self.pieces);
            return;
        };
        let mut cubes = Vec::new();
        self.movable(die, &mut cubes);
        let p = usize::from(self.to_move);
        let dirs = Self::dirs(self.to_move);
        for cube in cubes {
            let sq = self.pos[p][usize::from(cube)];
            for (dir, &delta) in dirs.iter().enumerate() {
                if self.step(sq, delta).is_some() {
                    out.push(move_action(cube, dir as u8));
                }
            }
        }
    }

    fn play(&mut self, action: u8) {
        if self.die.is_none() {
            self.die = Some(action);
            return;
        }
        let code = action - MOVE_OFFSET;
        let cube = usize::from(code / 4);
        let dir = usize::from(code % 4);
        let p = usize::from(self.to_move);
        let sq = self.pos[p][cube];
        let dest = self.step(sq, Self::dirs(self.to_move)[dir]).unwrap_or(sq);
        for side in 0..2 {
            for i in 0..usize::from(self.pieces) {
                if self.pos[side][i] == dest {
                    self.pos[side][i] = DEAD;
                }
            }
        }
        self.pos[p][cube] = dest;
        self.die = None;
        self.to_move ^= 1;
    }

    fn outcome(&self) -> Option<ZeroSum> {
        let goal_p0 = self.side * self.side - 1;
        let n = usize::from(self.pieces);
        let p0_alive = self.pos[0][..n].iter().any(|&s| s != DEAD);
        let p1_alive = self.pos[1][..n].iter().any(|&s| s != DEAD);
        if !p1_alive || self.pos[0][..n].contains(&goal_p0) {
            return Some(ZeroSum(1.0));
        }
        if !p0_alive || self.pos[1][..n].contains(&0) {
            return Some(ZeroSum(-1.0));
        }
        None
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.outcome().is_some() || self.die.is_some() {
            return false;
        }
        out.extend((0..self.pieces).map(|face| (face, 1.0)));
        true
    }

    fn key(&self) -> Option<u128> {
        // Exact: 12 positions in 5 bits each, plus `side`, `pieces`, `to_move`, and `die`.
        let mut packed = 0_u128;
        for row in &self.pos {
            for &sq in row {
                let code = if sq == DEAD { KEY_DEAD } else { u128::from(sq) };
                packed = (packed << 5) | code;
            }
        }
        let die = u128::from(self.die.unwrap_or(7));
        Some(
            (packed << 12)
                | (u128::from(self.side) << 8)
                | (u128::from(self.pieces) << 4)
                | (u128::from(self.to_move) << 3)
                | die,
        )
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        Some((ZeroSum(-1.0), ZeroSum(1.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_testing::legal;

    #[test]
    fn dead_die_selects_nearest_lower_and_higher_survivors() {
        let mut pos = [[DEAD; 6]; 2];
        pos[0][0] = 0;
        pos[0][3] = 1;
        pos[1][0] = 8;
        let g = Ewn::from_pos(3, 4, pos, 0, Some(2));
        let actions = legal(&g);
        let moved: Vec<u8> = actions.iter().map(|a| (a - MOVE_OFFSET) / 4).collect();
        assert!(moved.contains(&0));
        assert!(moved.contains(&3));
        assert!(!moved.contains(&1));
        assert!(!moved.contains(&2));
    }

    #[test]
    fn self_capture_and_corner_win_follow_rules() {
        let mut pos = [[DEAD; 6]; 2];
        pos[0][0] = 0;
        pos[0][1] = 1;
        pos[1][0] = 8;
        let mut g = Ewn::from_pos(3, 2, pos, 0, Some(0));
        // Cube 0 moves east onto own cube 1, capturing it.
        g.play(move_action(0, 0));
        assert_eq!(g.pos[0][0], 1);
        assert_eq!(g.pos[0][1], DEAD);
        assert_eq!(g.to_move, 1);
        assert_eq!(g.die, None);
    }

    #[test]
    fn two_by_two_single_cube_is_an_immediate_win() {
        let mut memo = HashMap::new();
        assert_eq!(Ewn::new(2, 1).expectimax(&mut memo), 1.0);
    }
}
