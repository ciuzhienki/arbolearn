//! Exact graph identity for the board, player, and pass count.

use super::{Move, Othello};
use arbolearn::game::{Game, Player, ZeroSum};

// Each square in the first rank has three states. The plane of the player to move contributes digit one. Their opponent contributes digit two.
const RANK: [u16; 256] = {
    let mut table = [0; 256];
    let mut bits = 1;
    while bits < 256 {
        table[bits] = 3 * table[bits >> 1] + (bits & 1) as u16;
        bits += 1;
    }
    table
};

impl Game for Othello {
    type Action = Move;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<Move>) {
        self.legal_moves(out);
    }

    fn play(&mut self, action: Move) {
        Othello::play(self, action);
    }

    fn key(&self) -> Option<u128> {
        debug_assert_eq!(self.own & self.opp, 0);
        debug_assert!(self.to_move <= 1 && self.passes <= 2);
        // Two unmodified planes of 56 bits leave 16 bits for 3^8 rank patterns, two players, and three pass counts.
        let rank = RANK[(self.own & 255) as usize] + 2 * RANK[(self.opp & 255) as usize];
        let flags = self.to_move | self.passes << 1;
        let tag = (rank << 3) | u16::from(flags);
        Some(
            (u128::from(tag) << 112)
                | (u128::from(self.own >> 8) << 56)
                | u128::from(self.opp >> 8),
        )
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.is_over()
            .then(|| ZeroSum(f64::from(self.black_lead().signum())))
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        Some((ZeroSum(-1.0), ZeroSum(1.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn first_rank_and_flags_are_injective() {
        let mut keys = HashSet::new();
        for own in 0..256 {
            for opp in 0..256 {
                if own & opp != 0 {
                    continue;
                }
                for to_move in 0..2 {
                    for passes in 0..=2 {
                        let position = Othello {
                            own,
                            opp,
                            to_move,
                            passes,
                        };
                        let key = position.key().unwrap();
                        assert_eq!(key & ((1 << 112) - 1), 0);
                        assert!(keys.insert(key));
                    }
                }
            }
        }
        assert_eq!(keys.len(), 3_usize.pow(8) * 6);
    }

    #[test]
    fn every_remaining_bit_has_its_own_slot() {
        let mut slots = 0;
        for i in 8..64 {
            for (own, opp) in [(1 << i, 0), (0, 1 << i)] {
                let p = Othello {
                    own,
                    opp,
                    to_move: 0,
                    passes: 0,
                };
                let bit = p.key().unwrap();
                assert_eq!(bit.count_ones(), 1);
                assert_eq!(slots & bit, 0);
                slots |= bit;
            }
        }
        assert_eq!(slots, (1 << 112) - 1);
    }
}

impl Othello {
    /// Pick the same move as indexing the sorted legal list, without writing out that list.
    pub fn pick(&self, word: u64) -> Move {
        debug_assert!(!self.is_over());
        super::select::pick(self.move_mask(), word)
    }

    /// Play to the end and return the result for Black. Keep the reference draw order, including one random word for a forced pass.
    pub fn rollout(mut self, rng: &mut arbolearn::rng::Rng) -> i32 {
        while !self.is_over() {
            self.play(self.pick(rng.next_u64()));
        }
        self.black_lead().signum()
    }
}

#[cfg(test)]
mod rollouts {
    use super::super::PASS;
    use super::*;
    use arbolearn::rng::Rng;

    #[test]
    fn rollout_matches_a_materialized_list_including_random_stream_position() {
        let mut passes = 0;
        let mut legal = Vec::new();
        for seed in 0..128 {
            let root = Othello::new();
            let mut game = root;
            let mut reference = Rng::new(seed);
            let mut rng = reference.clone();
            while !game.is_over() {
                legal.clear();
                game.legal_moves(&mut legal);
                let word = reference.next_u64();
                let selected = legal[(word % legal.len() as u64) as usize];
                assert_eq!(game.pick(word), selected);
                passes += usize::from(selected == PASS);
                game.play(selected);
            }
            assert_eq!(root.rollout(&mut rng), game.black_lead().signum());
            assert_eq!(rng, reference);
        }
        assert!(passes > 2 * 128);
    }
}
