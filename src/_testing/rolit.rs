//! Rolit, the multi-player variant of Othello (Goliath, 1997) that multi-player search research uses: J. A. M. Nijssen, *Monte-Carlo Tree Search for Multi-Player Games*, PhD thesis, Maastricht University, 2013, section 3.3; M. P. D. Schadd and M. H. M. Winands, "Best Reply Search for Multiplayer Games", IEEE TCIAIG 3(1), 2011.
//!
//! Red, Yellow, Green, and Blue move in that order. The four center squares start with one piece of each color; the two sources draw them in different places, and this module follows Schadd and Winands, with Red and Blue on the upper row and Green and Yellow on the lower. With three players Blue does not play and its piece is neutral, with two Green and Blue. A move places a piece of the mover's color. If the mover can capture, the move must capture: a capture is a straight line in one of the eight directions from the placed square over one or more pieces that are not the mover's, of opponents or neutral, to a piece of the mover, and every such line flips to the mover's color. Otherwise the mover places on any empty square that touches a piece orthogonally or diagonally. Nobody passes, and the game ends when the board is full; each player scores its pieces.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, GeneralSum, Player};
use crate::rng::Rng;

/// The eight directions as row and column steps.
const DIRECTIONS: [(i8, i8); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

/// A position of Rolit for `P` players, two to four, on a square board of side `n`, four to eight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rolit<const P: usize> {
    /// The squares in row-major order: 0 empty, 1 Red, 2 Yellow, 3 Green, 4 Blue; colors above `P` are neutral.
    pub cells: [u8; 64],
    /// The side of the board.
    pub n: u8,
    /// The player to move, whose color is `mover + 1`.
    pub mover: u8,
}

impl<const P: usize> Rolit<P> {
    /// The starting position on a board of side `n`, which must be even and between four and eight.
    #[must_use]
    pub fn new(n: u8) -> Self {
        let mut cells = [0; 64];
        let (a, b) = (usize::from(n / 2 - 1), usize::from(n / 2));
        let side = usize::from(n);
        cells[a * side + a] = 1;
        cells[a * side + b] = 4;
        cells[b * side + a] = 3;
        cells[b * side + b] = 2;
        Self { cells, n, mover: 0 }
    }

    /// A position with `empties` empty squares, reached from the start by uniformly random legal moves drawn from `seed`.
    #[must_use]
    pub fn random_position(n: u8, empties: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut state = Self::new(n);
        let mut moves = Vec::new();
        while state.empties() > empties {
            moves.clear();
            state.legal_actions(&mut moves);
            let pick = (rng.next_u64() % moves.len() as u64) as usize;
            state.play(moves[pick]);
        }
        state
    }

    /// The number of empty squares.
    #[must_use]
    pub fn empties(&self) -> usize {
        self.squares().filter(|&s| self.cells[s] == 0).count()
    }

    /// The pieces of each playing color.
    #[must_use]
    pub fn counts(&self) -> [f64; P] {
        let mut counts = [0.0; P];
        for s in self.squares() {
            let c = usize::from(self.cells[s]);
            if (1..=P).contains(&c) {
                counts[c - 1] += 1.0;
            }
        }
        counts
    }

    /// The indices of the squares of the board.
    fn squares(&self) -> std::ops::Range<usize> {
        0..usize::from(self.n) * usize::from(self.n)
    }

    /// The square one step from `s` in direction `d`, if it is on the board.
    fn step(&self, s: usize, (dr, dc): (i8, i8)) -> Option<usize> {
        let n = i16::from(self.n);
        let (r, c) = (
            (s / usize::from(self.n)) as i16,
            (s % usize::from(self.n)) as i16,
        );
        let (r, c) = (r + i16::from(dr), c + i16::from(dc));
        ((0..n).contains(&r) && (0..n).contains(&c)).then(|| (r * n + c) as usize)
    }

    /// The pieces that placing color `color` on the empty square `s` flips along direction `d`: the run of pieces of other colors up to a piece of `color`, or nothing.
    fn line(&self, s: usize, d: (i8, i8), color: u8) -> (usize, usize) {
        let (mut at, mut run) = (s, 0);
        while let Some(next) = self.step(at, d) {
            match self.cells[next] {
                0 => return (s, 0),
                c if c == color => return (s, run),
                _ => {
                    run += 1;
                    at = next;
                }
            }
        }
        (s, 0)
    }

    /// Whether placing the mover's color on the empty square `s` captures.
    fn captures(&self, s: usize) -> bool {
        let color = self.mover + 1;
        DIRECTIONS.iter().any(|&d| self.line(s, d, color).1 > 0)
    }

    /// Whether the empty square `s` touches a piece.
    fn touches(&self, s: usize) -> bool {
        DIRECTIONS
            .iter()
            .any(|&d| self.step(s, d).is_some_and(|t| self.cells[t] != 0))
    }
}

impl<const P: usize> Game for Rolit<P> {
    type Action = u8;
    type Utility = GeneralSum<P>;

    fn to_move(&self) -> Player {
        self.mover
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        let start = out.len();
        for s in self.squares() {
            if self.cells[s] == 0 && self.captures(s) {
                out.push(s as u8);
            }
        }
        if out.len() == start {
            for s in self.squares() {
                if self.cells[s] == 0 && self.touches(s) {
                    out.push(s as u8);
                }
            }
        }
    }

    fn play(&mut self, action: u8) {
        let s = usize::from(action);
        let color = self.mover + 1;
        for d in DIRECTIONS {
            let (_, run) = self.line(s, d, color);
            let mut at = s;
            for _ in 0..run {
                if let Some(next) = self.step(at, d) {
                    self.cells[next] = color;
                    at = next;
                }
            }
        }
        self.cells[s] = color;
        self.mover = (self.mover + 1) % P as u8;
    }

    fn outcome(&self) -> Option<GeneralSum<P>> {
        (self.empties() == 0).then(|| GeneralSum(self.counts()))
    }

    fn key(&self) -> Option<u128> {
        let squares = usize::from(self.n) * usize::from(self.n);
        if squares * 3 + 8 <= 128 {
            let packed = self.cells[..squares]
                .iter()
                .fold(0_u128, |k, &c| (k << 3) | u128::from(c));
            Some((packed << 8) | u128::from(self.mover))
        } else {
            let mut low = DefaultHasher::new();
            self.hash(&mut low);
            let mut high = DefaultHasher::new();
            (0x5eed_u64, self).hash(&mut high);
            Some((u128::from(high.finish()) << 64) | u128::from(low.finish()))
        }
    }

    fn utility_range(&self) -> Option<(GeneralSum<P>, GeneralSum<P>)> {
        let all = f64::from(self.n) * f64::from(self.n);
        Some((GeneralSum([0.0; P]), GeneralSum([all; P])))
    }
}

/// The sorted, deduplicated set of `max^n` value vectors of `state` over all tie-breaks, memoized by state, as [`super::three::maxn_values`] computes it for three players.
pub fn maxn_values<const P: usize>(
    state: &Rolit<P>,
    memo: &mut HashMap<Rolit<P>, Vec<[f64; P]>>,
) -> Vec<[f64; P]> {
    if let Some(cached) = memo.get(state) {
        return cached.clone();
    }
    if let Some(u) = state.outcome() {
        memo.insert(*state, vec![u.0]);
        return vec![u.0];
    }
    let mover = usize::from(state.mover);
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    let sets: Vec<Vec<[f64; P]>> = actions
        .into_iter()
        .map(|a| {
            let mut child = *state;
            child.play(a);
            maxn_values(&child, memo)
        })
        .collect();
    // Each child can be made worth as little to the mover as its smallest value; a value of one child is reachable when it is at least that for every other child.
    let floors: Vec<f64> = sets
        .iter()
        .map(|set| set.iter().map(|v| v[mover]).fold(f64::INFINITY, f64::min))
        .collect();
    let mut values = Vec::new();
    for (i, set) in sets.iter().enumerate() {
        for &v in set {
            let reachable = floors
                .iter()
                .enumerate()
                .all(|(j, &floor)| j == i || floor <= v[mover]);
            if reachable {
                values.push(v);
            }
        }
    }
    values.sort_by(|a, b| {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.total_cmp(y))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    values.dedup();
    memo.insert(*state, values.clone());
    values
}

/// Uniform priors and the current pieces of each player as the value.
#[derive(Clone, Copy, Debug, Default)]
pub struct RolitUniform;

impl<const P: usize> Evaluator<Rolit<P>> for RolitUniform {
    fn evaluate(&mut self, batch: &[&Rolit<P>], out: &mut Vec<Evaluated<u8, GeneralSum<P>>>) {
        for state in batch {
            let mut actions = Vec::new();
            state.legal_actions(&mut actions);
            let prior = 1.0 / actions.len().max(1) as f32;
            out.push(Evaluated {
                value: GeneralSum(state.counts()),
                priors: vec![prior; actions.len()],
                actions,
            });
        }
    }
}

/// Pseudo-random values in `[0, n * n]` for every player and pseudo-random priors, from a hash of the state.
#[derive(Clone, Copy, Debug, Default)]
pub struct RolitHashed;

impl RolitHashed {
    /// A number in `[0, 1)` from the hash of a state and a salt.
    fn unit(hasher: &DefaultHasher, salt: u64) -> f64 {
        let mut h = hasher.clone();
        salt.hash(&mut h);
        (h.finish() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

impl<const P: usize> Evaluator<Rolit<P>> for RolitHashed {
    fn evaluate(&mut self, batch: &[&Rolit<P>], out: &mut Vec<Evaluated<u8, GeneralSum<P>>>) {
        for state in batch {
            let mut actions = Vec::new();
            state.legal_actions(&mut actions);
            let mut hasher = DefaultHasher::new();
            state.hash(&mut hasher);
            let all = f64::from(state.n) * f64::from(state.n);
            let value = GeneralSum(std::array::from_fn(|p| all * Self::unit(&hasher, p as u64)));
            let priors = (0..actions.len())
                .map(|i| (0.05 + Self::unit(&hasher, 16 + i as u64)) as f32)
                .collect();
            out.push(Evaluated {
                value,
                priors,
                actions,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The square of row `r` and column `c` on a board of side 4.
    const fn at(r: u8, c: u8) -> u8 {
        r * 4 + c
    }

    #[test]
    fn red_opens_with_the_captures_of_the_center() {
        // Center: Red (1,1), Blue (1,2), Green (2,1), Yellow (2,2). Red captures over Blue from (1,3), over Green from (3,1), and over Yellow from (3,3); every other square next to the center captures nothing.
        let start = Rolit::<3>::new(4);
        let mut moves = Vec::new();
        start.legal_actions(&mut moves);
        moves.sort_unstable();
        assert_eq!(moves, vec![at(1, 3), at(3, 1), at(3, 3)]);
    }

    #[test]
    fn a_capture_flips_neutral_pieces() {
        let mut state = Rolit::<3>::new(4);
        state.play(at(1, 3));
        // The neutral Blue piece at (1,2) is now Red.
        assert_eq!(state.cells[usize::from(at(1, 2))], 1);
        assert_eq!(state.counts(), [3.0, 1.0, 1.0]);
    }

    #[test]
    fn captures_are_forced_and_otherwise_any_square_next_to_a_piece_is_legal() {
        for seed in 0..200 {
            let state = Rolit::<3>::random_position(4, 1 + (seed % 11) as usize, seed);
            let mut moves = Vec::new();
            state.legal_actions(&mut moves);
            let empty: Vec<usize> = state.squares().filter(|&s| state.cells[s] == 0).collect();
            let capturing: Vec<u8> = empty
                .iter()
                .filter(|&&s| state.captures(s))
                .map(|&s| s as u8)
                .collect();
            let touching: Vec<u8> = empty
                .iter()
                .filter(|&&s| state.touches(s))
                .map(|&s| s as u8)
                .collect();
            if capturing.is_empty() {
                assert_eq!(moves, touching, "seed {seed}");
            } else {
                assert_eq!(moves, capturing, "seed {seed}");
            }
        }
    }

    #[test]
    fn every_game_fills_the_board() {
        for seed in 0..50 {
            let mut rng = Rng::new(seed);
            let mut state = Rolit::<3>::new(4);
            let mut plies = 0;
            let mut moves = Vec::new();
            while state.outcome().is_none() {
                moves.clear();
                state.legal_actions(&mut moves);
                assert!(!moves.is_empty(), "seed {seed}: a player had no move");
                state.play(moves[(rng.next_u64() % moves.len() as u64) as usize]);
                plies += 1;
            }
            assert_eq!(plies, 12);
            let neutral = state.cells[..16].iter().filter(|&&c| c == 4).count();
            let total: f64 = state.counts().iter().sum();
            assert_eq!(total, (16 - neutral) as f64);
        }
    }
}
