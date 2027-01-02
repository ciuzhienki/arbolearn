//! Dobutsu Shogi (`Let's Catch the Lion!`), the 3 by 4 shogi variant with captures, drops, promotion, a try rule, and threefold repetition draws (Madoka Kitao, 2008; T. Tanaka, *IPSJ SIG-GI* 22, 2009).
//!
//! Squares are indexed row-major with row 0 as player 1's back rank and row 3 as player 0's back rank. Pieces move one step according to kind; captured non-lion pieces join the mover's hand (a hen reverts to a chick) and may be dropped onto any empty square without promoting. A chick moving onto the opponent's back rank promotes to a hen. Capturing the opponent's lion, or moving one's own lion onto the opponent's back rank where no opponent piece attacks it, wins immediately. Repeating the same Markov position a third time returns [`Step::Terminal`] with a draw; therefore the game declares no utility range.

use crate::game::{Game, Player, Step, ZeroSum};

/// Empty square code.
pub const EMPTY: u8 = 0;
/// Piece kinds for player 0 (`1..=5`); player 1 adds 5 (`6..=10`).
pub const LION: u8 = 1;
pub const ELEPHANT: u8 = 2;
pub const GIRAFFE: u8 = 3;
pub const CHICK: u8 = 4;
pub const HEN: u8 = 5;

/// Action offset separating drops from board moves `from * 12 + to`.
const DROP_OFFSET: u8 = 144;

/// Encodes a piece of `kind` (`1..=5`) belonging to `player` (`0` or `1`).
#[must_use]
pub const fn piece(player: u8, kind: u8) -> u8 {
    player * 5 + kind
}

/// Returns `(owner, kind)` for a nonzero board square.
const fn decode(code: u8) -> Option<(u8, u8)> {
    if code == EMPTY {
        None
    } else if code <= 5 {
        Some((0, code))
    } else {
        Some((1, code - 5))
    }
}

/// Encodes a board move from `from` to `to` (each in `0..12`).
#[must_use]
pub const fn step_action(from: u8, to: u8) -> u8 {
    from * 12 + to
}

/// Encodes dropping hand slot `hand_idx` (0 elephant, 1 giraffe, 2 chick) onto `to`.
#[must_use]
pub const fn drop_action(hand_idx: u8, to: u8) -> u8 {
    DROP_OFFSET + hand_idx * 12 + to
}

/// Step deltas for `kind` (`1..=5`) from player 0's perspective (forward is `dr = -1`).
const fn deltas(kind: u8) -> &'static [(i8, i8)] {
    match kind {
        LION => &[
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ],
        ELEPHANT => &[(-1, -1), (-1, 1), (1, -1), (1, 1)],
        GIRAFFE => &[(-1, 0), (0, -1), (0, 1), (1, 0)],
        CHICK => &[(-1, 0)],
        HEN => &[(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0)],
        _ => &[],
    }
}

/// A position of Dobutsu Shogi together with the Markov cores seen on the path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Dobutsu {
    /// Board squares in row-major order (3 columns by 4 rows).
    pub board: [u8; 12],
    /// Captured pieces in hand for each player: `[elephant, giraffe, chick]`.
    pub hand: [[u8; 3]; 2],
    /// The player to move (0 or 1).
    pub to_move: u8,
    /// Winning player (`Some(0)` or `Some(1)`), if the game ended by capture or try.
    pub winner: Option<u8>,
    /// Packed Markov cores seen along the path, including the current position.
    seen: Vec<u128>,
}

impl Dobutsu {
    /// Creates the standard starting position with player 0 to move.
    #[must_use]
    pub fn new() -> Self {
        let board = [
            piece(1, GIRAFFE),
            piece(1, LION),
            piece(1, ELEPHANT),
            EMPTY,
            piece(1, CHICK),
            EMPTY,
            EMPTY,
            piece(0, CHICK),
            EMPTY,
            piece(0, ELEPHANT),
            piece(0, LION),
            piece(0, GIRAFFE),
        ];
        Self::from_parts(board, [[0; 3]; 2], 0)
    }

    /// Creates a custom ongoing position with a fresh repetition history.
    #[must_use]
    pub fn from_parts(board: [u8; 12], hand: [[u8; 3]; 2], to_move: u8) -> Self {
        let mut state = Self {
            board,
            hand,
            to_move,
            winner: None,
            seen: Vec::new(),
        };
        let core = state.core();
        state.seen.push(core);
        state
    }

    /// Packs the Markov core `(board, hand, to_move, winner)` into 63 bits.
    const fn core(&self) -> u128 {
        let mut packed = 0_u128;
        let mut i = 0;
        while i < 12 {
            packed = (packed << 4) | self.board[i] as u128;
            i += 1;
        }
        let mut p = 0;
        while p < 2 {
            let mut k = 0;
            while k < 3 {
                packed = (packed << 2) | self.hand[p][k] as u128;
                k += 1;
            }
            p += 1;
        }
        let w = match self.winner {
            None => 0_u128,
            Some(0) => 1_u128,
            Some(_) => 2_u128,
        };
        (packed << 3) | ((self.to_move as u128) << 2) | w
    }

    /// Returns the destination square of stepping from `sq` along `(dr, dc)` oriented for `player`.
    const fn shift(sq: usize, player: u8, (dr, dc): (i8, i8)) -> Option<usize> {
        let sign: i8 = if player == 0 { 1 } else { -1 };
        let r = (sq / 3) as i8 + dr * sign;
        let c = (sq % 3) as i8 + dc;
        if r >= 0 && r < 4 && c >= 0 && c < 3 {
            Some((r as usize) * 3 + c as usize)
        } else {
            None
        }
    }

    /// Whether any piece belonging to `attacker` currently attacks `target`.
    fn is_attacked(&self, target: usize, attacker: u8) -> bool {
        for (sq, &code) in self.board.iter().enumerate() {
            let Some((owner, kind)) = decode(code) else {
                continue;
            };
            if owner != attacker {
                continue;
            }
            for &delta in deltas(kind) {
                if Self::shift(sq, attacker, delta) == Some(target) {
                    return true;
                }
            }
        }
        false
    }
}

impl Default for Dobutsu {
    fn default() -> Self {
        Self::new()
    }
}

impl Game for Dobutsu {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.winner.is_some() {
            return;
        }
        let mover = self.to_move;
        for (from, &code) in self.board.iter().enumerate() {
            let Some((owner, kind)) = decode(code) else {
                continue;
            };
            if owner != mover {
                continue;
            }
            for &delta in deltas(kind) {
                let Some(to) = Self::shift(from, mover, delta) else {
                    continue;
                };
                if decode(self.board[to]).is_some_and(|(o, _)| o == mover) {
                    continue;
                }
                out.push(step_action(from as u8, to as u8));
            }
        }
        for kind in 0..3_u8 {
            if self.hand[usize::from(mover)][usize::from(kind)] == 0 {
                continue;
            }
            for to in 0..12_u8 {
                if self.board[usize::from(to)] == EMPTY {
                    out.push(drop_action(kind, to));
                }
            }
        }
    }

    fn play(&mut self, action: u8) {
        let mover = self.to_move;
        let opp = mover ^ 1;
        if action >= DROP_OFFSET {
            let code = action - DROP_OFFSET;
            let hand_idx = usize::from(code / 12);
            let to = usize::from(code % 12);
            self.hand[usize::from(mover)][hand_idx] -= 1;
            self.board[to] = piece(mover, hand_idx as u8 + 2);
        } else {
            let from = usize::from(action / 12);
            let to = usize::from(action % 12);
            let (_, kind) = decode(self.board[from]).unwrap_or((mover, LION));
            self.board[from] = EMPTY;
            if let Some((_, captured)) = decode(self.board[to]) {
                if captured == LION {
                    self.winner = Some(mover);
                } else {
                    let hand_idx = usize::from(if captured == HEN { CHICK } else { captured } - 2);
                    self.hand[usize::from(mover)][hand_idx] += 1;
                }
            }
            let goal_row = if mover == 0 { 0 } else { 3 };
            let promoted = if kind == CHICK && to / 3 == goal_row {
                HEN
            } else {
                kind
            };
            self.board[to] = piece(mover, promoted);
            if self.winner.is_none()
                && promoted == LION
                && to / 3 == goal_row
                && !self.is_attacked(to, opp)
            {
                self.winner = Some(mover);
            }
        }
        self.to_move = opp;
        let core = self.core();
        self.seen.push(core);
    }

    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        let mut next = self.clone();
        next.play(action);
        if next.winner.is_none() && self.seen.iter().filter(|&&c| c == next.core()).count() >= 2 {
            return Step::Terminal(ZeroSum(0.0));
        }
        *self = next;
        Step::Legal
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.winner
            .map(|w| ZeroSum(if w == 0 { 1.0 } else { -1.0 }))
    }

    fn key(&self) -> Option<u128> {
        Some(self.core())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_testing::legal;

    #[test]
    fn opening_has_four_legal_moves_and_capture_works() {
        let mut g = Dobutsu::new();
        assert_eq!(legal(&g).len(), 4);
        // Player 0's chick captures player 1's chick at square 4.
        g.play(step_action(7, 4));
        assert_eq!(g.hand[0][2], 1);
        assert_eq!(g.board[4], piece(0, CHICK));
    }

    #[test]
    fn chick_promotes_on_move_and_not_on_drop() {
        let mut board = [EMPTY; 12];
        board[10] = piece(0, LION);
        board[2] = piece(1, LION);
        board[3] = piece(0, CHICK);
        let mut g = Dobutsu::from_parts(board, [[0, 0, 1], [0, 0, 0]], 0);
        g.play(step_action(3, 0));
        assert_eq!(g.board[0], piece(0, HEN));
        // Dropping a chick on the back rank keeps it a chick.
        let mut h = Dobutsu::from_parts(board, [[0, 0, 1], [0, 0, 0]], 0);
        h.play(drop_action(2, 0));
        assert_eq!(h.board[0], piece(0, CHICK));
    }

    #[test]
    fn try_rule_requires_an_unattacked_back_rank_square() {
        let mut board = [EMPTY; 12];
        board[3] = piece(0, LION);
        board[2] = piece(1, LION);
        let mut safe = Dobutsu::from_parts(board, [[0; 3]; 2], 0);
        safe.play(step_action(3, 0));
        assert_eq!(safe.outcome(), Some(ZeroSum(1.0)));

        board[1] = piece(1, GIRAFFE);
        let mut attacked = Dobutsu::from_parts(board, [[0; 3]; 2], 0);
        attacked.play(step_action(3, 0));
        assert_eq!(attacked.outcome(), None);
    }

    #[test]
    fn threefold_repetition_returns_a_path_terminal_draw() {
        let mut board = [EMPTY; 12];
        board[9] = piece(0, LION);
        board[2] = piece(1, LION);
        let mut g = Dobutsu::from_parts(board, [[0; 3]; 2], 0);
        let cycle = [
            step_action(9, 10),
            step_action(2, 1),
            step_action(10, 9),
            step_action(1, 2),
        ];
        for &mv in &cycle {
            assert_eq!(g.try_play(mv), Step::Legal);
        }
        assert_eq!(g.try_play(cycle[0]), Step::Legal);
        assert_eq!(g.try_play(cycle[1]), Step::Legal);
        assert_eq!(g.try_play(cycle[2]), Step::Legal);
        let before = g.clone();
        assert_eq!(g.try_play(cycle[3]), Step::Terminal(ZeroSum(0.0)));
        assert_eq!(g, before, "state stays unchanged on a path terminal");
    }
}
