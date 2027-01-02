//! Othello on an 8 by 8 board with bitboards; bit `8 * row + column`, column 0 on the A file.

const NOT_A: u64 = !0x0101_0101_0101_0101;
const NOT_H: u64 = !0x8080_8080_8080_8080;

/// The eight directions, each a function that shifts a whole board one step.
const DIRECTIONS: [fn(u64) -> u64; 8] = [
    |b| (b << 1) & NOT_A,
    |b| (b >> 1) & NOT_H,
    |b| b << 8,
    |b| b >> 8,
    |b| (b << 9) & NOT_A,
    |b| (b << 7) & NOT_H,
    |b| (b >> 7) & NOT_A,
    |b| (b >> 9) & NOT_H,
];

/// A position: the discs of the player to move, those of the opponent, whose turn it is, and the count of consecutive passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Othello {
    pub own: u64,
    pub opp: u64,
    /// 0 when Black is to move, 1 when White is.
    pub to_move: u8,
    pub passes: u8,
}

/// A move: a square from 0 to 63, or 64 for a pass.
pub type Move = u8;
pub const PASS: Move = 64;

impl Othello {
    /// The standard starting position, Black to move.
    pub fn new() -> Self {
        Self {
            own: (1 << 28) | (1 << 35),
            opp: (1 << 27) | (1 << 36),
            to_move: 0,
            passes: 0,
        }
    }

    /// The squares where the player to move can place a disc.
    pub fn move_mask(&self) -> u64 {
        let empty = !(self.own | self.opp);
        let mut moves = 0;
        for shift in DIRECTIONS {
            let mut x = shift(self.own) & self.opp;
            for _ in 0..5 {
                x |= shift(x) & self.opp;
            }
            moves |= shift(x) & empty;
        }
        moves
    }

    /// Whether the game has ended: two passes in a row.
    pub fn is_over(&self) -> bool {
        self.passes >= 2
    }

    /// Appends the legal moves: placements in increasing square order, or a single pass when there is none.
    pub fn legal_moves(&self, out: &mut Vec<Move>) {
        if self.is_over() {
            return;
        }
        let mut mask = self.move_mask();
        if mask == 0 {
            out.push(PASS);
            return;
        }
        while mask != 0 {
            out.push(mask.trailing_zeros() as Move);
            mask &= mask - 1;
        }
    }

    /// Plays a legal move.
    pub fn play(&mut self, mv: Move) {
        if mv == PASS {
            self.passes += 1;
        } else {
            let square = 1_u64 << mv;
            let mut flips = 0;
            for shift in DIRECTIONS {
                let mut line = 0;
                let mut y = shift(square);
                while y & self.opp != 0 {
                    line |= y;
                    y = shift(y);
                }
                if y & self.own != 0 {
                    flips |= line;
                }
            }
            self.own |= square | flips;
            self.opp &= !flips;
            self.passes = 0;
        }
        std::mem::swap(&mut self.own, &mut self.opp);
        self.to_move ^= 1;
    }

    /// The disc difference from the view of Black, once the game is over.
    pub fn black_lead(&self) -> i32 {
        let own = self.own.count_ones() as i32;
        let opp = self.opp.count_ones() as i32;
        if self.to_move == 0 {
            own - opp
        } else {
            opp - own
        }
    }
}

impl crate::game::Game for Othello {
    type Action = Move;
    type Utility = crate::game::ZeroSum;
    // Each placement increases occupancy. Consecutive passes increase the pass count in the key.
    const ACYCLIC_KEYS: bool = true;

    fn to_move(&self) -> crate::game::Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<Move>) {
        self.legal_moves(out);
    }

    fn play(&mut self, action: Move) {
        Othello::play(self, action);
    }

    fn key(&self) -> Option<u128> {
        // Encode the flags and eight ternary squares in sixteen bits. Keep the other 112 plane bits unchanged.
        debug_assert!(self.passes <= 2 && self.to_move <= 1 && self.own & self.opp == 0);
        let mut tag = u16::from(2 * self.passes + self.to_move);
        for i in 0..8 {
            let digit = ((self.own >> i) & 1) + 2 * ((self.opp >> i) & 1);
            tag = tag * 3 + digit as u16;
        }
        Some(
            (u128::from(tag) << 112)
                | (u128::from(self.own >> 8) << 56)
                | u128::from(self.opp >> 8),
        )
    }

    fn outcome(&self) -> Option<crate::game::ZeroSum> {
        self.is_over()
            .then(|| crate::game::ZeroSum(f64::from(self.black_lead().signum())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perft(position: &Othello, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut moves = Vec::new();
        position.legal_moves(&mut moves);
        moves
            .iter()
            .map(|&mv| {
                let mut next = *position;
                next.play(mv);
                perft(&next, depth - 1)
            })
            .sum()
    }

    #[test]
    fn perft_matches_the_published_counts() {
        // The standard Othello perft counts from the starting position, passes counted as moves.
        let counts = [1, 4, 12, 56, 244, 1396, 8200, 55092];
        let start = Othello::new();
        for (depth, &expected) in counts.iter().enumerate() {
            assert_eq!(perft(&start, depth as u32), expected, "depth {depth}");
        }
    }

    #[test]
    fn the_graph_key_recovers_the_board_and_flags() {
        use crate::game::Game;
        for mut rank in 0..3_u64.pow(8) {
            let pattern = rank.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut own = pattern & !255;
            let mut opp = pattern.rotate_left(31) & !(255 | own);
            for i in 0..8 {
                match rank % 3 {
                    1 => own |= 1 << i,
                    2 => opp |= 1 << i,
                    _ => {}
                }
                rank /= 3;
            }
            for passes in 0..=2 {
                for to_move in 0..=1 {
                    let p = Othello {
                        own,
                        opp,
                        to_move,
                        passes,
                    };
                    let key = p.key().unwrap();
                    let mut tag = (key >> 112) as u16;
                    let mut first = ((key >> 56) as u64) << 8;
                    let mut second = (key as u64) << 8;
                    for i in (0..8).rev() {
                        match tag % 3 {
                            1 => first |= 1 << i,
                            2 => second |= 1 << i,
                            _ => {}
                        }
                        tag /= 3;
                    }
                    assert_eq!((first, second), (own, opp));
                    assert_eq!((tag as u8 / 2, tag as u8 % 2), (passes, to_move));
                }
            }
        }
    }

    #[test]
    fn a_full_random_game_conserves_discs_and_ends() {
        let mut position = Othello::new();
        let mut moves = Vec::new();
        let mut seed = 1_u64;
        while !position.is_over() {
            moves.clear();
            position.legal_moves(&mut moves);
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let mv = moves[(seed >> 33) as usize % moves.len()];
            position.play(mv);
            assert_eq!(position.own & position.opp, 0);
        }
        assert!((position.own | position.opp).count_ones() <= 64);
        assert!(position.black_lead().abs() <= 64);
    }
}
