//! Kalah, the two-player sowing game with extra turns and score-difference utilities, solved by memoized minimax: G. Irving, J. Donkers, and J. W. H. M. Uiterwijk, "Solving Kalah", *ICGA Journal* 23(3), 2000.
//!
//! Each player owns `pits` houses and one store; the first player owns `0..pits` with store `pits`, and the second owns `pits + 1..2 * pits + 1` with store `2 * pits + 1`. A move lifts all seeds from a nonempty own house and sows them counterclockwise one per slot, skipping the opponent's store. Under standard empty-capture-off rules, landing the last seed in an empty own house whose opposite house holds seeds captures both houses into the mover's store. Landing in the mover's own store grants an extra turn. Whenever either side has no seeds left in its houses after a move, the remaining seeds on the other side move into that side's store and the game ends with utility equal to the first player's store minus the second's.

use std::collections::HashMap;

use crate::game::{Game, Player, ZeroSum};

/// Maximum number of houses per player.
pub const MAX_PITS: u8 = 6;

/// Maximum number of initial seeds per house.
pub const MAX_SEEDS: u8 = 6;

/// A position of `Kalah(pits, seeds)` with at most six houses per side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Kalah {
    /// Seeds in each slot; indices up to `2 * pits + 1` are active.
    pub board: [u8; 14],
    /// Houses per player, in `1..=6`.
    pub pits: u8,
    /// Total seeds on the board, preserved throughout play.
    pub total: u8,
    /// The player to move (0 or 1).
    pub to_move: u8,
}

impl Kalah {
    /// Creates the starting position with `pits` houses per side and `seeds` seeds in each house.
    #[must_use]
    pub fn new(pits: u8, seeds: u8) -> Self {
        assert!((1..=MAX_PITS).contains(&pits), "pits out of range");
        assert!((1..=MAX_SEEDS).contains(&seeds), "seeds out of range");
        let mut board = [0; 14];
        let p = usize::from(pits);
        for i in 0..p {
            board[i] = seeds;
            board[p + 1 + i] = seeds;
        }
        Self {
            board,
            pits,
            total: 2 * pits * seeds,
            to_move: 0,
        }
    }

    /// The store slot index of `player`.
    const fn store(self, player: u8) -> usize {
        if player == 0 {
            self.pits as usize
        } else {
            2 * self.pits as usize + 1
        }
    }

    /// The first house slot index of `player`.
    const fn base(self, player: u8) -> usize {
        if player == 0 {
            0
        } else {
            self.pits as usize + 1
        }
    }

    /// The total number of active slots across houses and stores.
    const fn slots(self) -> usize {
        2 * self.pits as usize + 2
    }

    /// Whether all houses on the board are empty, meaning the game is over.
    #[must_use]
    pub fn is_over(&self) -> bool {
        self.side_empty(0) && self.side_empty(1)
    }

    /// Whether `player` has no seeds in its houses.
    fn side_empty(&self, player: u8) -> bool {
        let base = self.base(player);
        let pits = usize::from(self.pits);
        self.board[base..base + pits].iter().all(|&s| s == 0)
    }

    /// Moves all seeds from `player`'s houses into `player`'s store.
    fn sweep(&mut self, player: u8) {
        let base = self.base(player);
        let pits = usize::from(self.pits);
        let store = self.store(player);
        let mut sum = 0;
        for slot in &mut self.board[base..base + pits] {
            sum += *slot;
            *slot = 0;
        }
        self.board[store] += sum;
    }

    /// The exact score difference (player 0 minus player 1) under optimal play, memoized by [`Game::key`].
    #[must_use]
    pub fn solve(&self, memo: &mut HashMap<u128, i32>) -> i32 {
        if self.is_over() {
            return i32::from(self.board[self.store(0)]) - i32::from(self.board[self.store(1)]);
        }
        let key = self.key().unwrap_or(0);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let mut actions = Vec::new();
        self.legal_actions(&mut actions);
        let maximizing = self.to_move == 0;
        let mut best = if maximizing { i32::MIN } else { i32::MAX };
        for action in actions {
            let mut next = *self;
            next.play(action);
            let value = next.solve(memo);
            best = if maximizing {
                best.max(value)
            } else {
                best.min(value)
            };
        }
        memo.insert(key, best);
        best
    }
}

impl Game for Kalah {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        let base = self.base(self.to_move);
        for i in 0..self.pits {
            if self.board[base + usize::from(i)] > 0 {
                out.push(i);
            }
        }
    }

    fn play(&mut self, action: u8) {
        let base = self.base(self.to_move);
        let own_store = self.store(self.to_move);
        let opp_store = self.store(self.to_move ^ 1);
        let slots = self.slots();
        let mut at = base + usize::from(action);
        let mut hand = self.board[at];
        self.board[at] = 0;
        while hand > 0 {
            at = (at + 1) % slots;
            if at == opp_store {
                continue;
            }
            self.board[at] += 1;
            hand -= 1;
        }
        let pits = usize::from(self.pits);
        if at >= base && at < base + pits && self.board[at] == 1 {
            let opposite = 2 * pits - at;
            if self.board[opposite] > 0 {
                self.board[own_store] += 1 + self.board[opposite];
                self.board[at] = 0;
                self.board[opposite] = 0;
            }
        }
        if at != own_store {
            self.to_move ^= 1;
        }
        if self.side_empty(0) {
            self.sweep(1);
        } else if self.side_empty(1) {
            self.sweep(0);
        }
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.is_over().then(|| {
            ZeroSum(f64::from(self.board[self.store(0)]) - f64::from(self.board[self.store(1)]))
        })
    }

    fn key(&self) -> Option<u128> {
        // Exact: 14 slots up to 72 (7 bits each), plus `pits` (3 bits) and `to_move` (1 bit).
        let packed = self
            .board
            .iter()
            .fold(0_u128, |acc, &s| (acc << 7) | u128::from(s));
        Some((packed << 4) | (u128::from(self.pits) << 1) | u128::from(self.to_move))
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        let limit = f64::from(self.total);
        Some((ZeroSum(-limit), ZeroSum(limit)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_kalah_values_match_exact_scores() {
        // Exact `Kalah(m, n)` score differences under empty-capture-off rules.
        let mut memo = HashMap::new();
        for (pits, seeds, want) in [
            (1, 1, 0),
            (2, 1, 2),
            (2, 2, -2),
            (3, 1, 0),
            (3, 2, 4),
            (4, 1, 2),
        ] {
            memo.clear();
            assert_eq!(
                Kalah::new(pits, seeds).solve(&mut memo),
                want,
                "Kalah({pits}, {seeds})"
            );
        }
    }

    #[test]
    fn extra_turn_capture_and_seed_conservation_hold() {
        let mut g = Kalah::new(2, 1);
        // Pit 1 lands in player 0's store, granting an extra turn.
        g.play(1);
        assert_eq!(g.to_move, 0);
        assert_eq!(g.board[2], 1);
        // Pit 0 lands in empty pit 1 and captures opposite pit 3, then sweeps player 1's pit 4.
        g.play(0);
        assert_eq!(g.outcome(), Some(ZeroSum(2.0)));
        assert_eq!(g.board.iter().map(|&s| u16::from(s)).sum::<u16>(), 4);
    }

    #[test]
    fn sowing_skips_the_opponents_store() {
        let mut g = Kalah::new(2, 1);
        g.board = [0; 14];
        g.board[0] = 1;
        g.board[1] = 4;
        g.board[3] = 1;
        g.total = 6;
        // Sows from pit 1 into 2, 3, 4, skips opponent store 5, and finishes in occupied pit 0 (no capture or sweep).
        g.play(1);
        assert_eq!(g.board[5], 0, "opponent store stays empty");
        assert_eq!(g.board[0], 2);
        assert_eq!(g.board.iter().map(|&s| u16::from(s)).sum::<u16>(), 6);
    }
}
