//! Bridge from the published rules to Arbolearn and the other search traits.
//!
//! The original board and solver files alongside this module belong to the frozen standalone workers. Cargo consumers only use the Git dependency.

use arbolearn::game::{Game, Player, ZeroSum};
use arbolearn::rng::Rng;
use std::ops::Deref;

pub use ::othello::Move;
use ::othello::Othello as Position;

/// Local type for implementing the different engines' game traits. Share read-only queries with the rules library.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Othello(Position);

impl Deref for Othello {
    type Target = Position;

    fn deref(&self) -> &Position {
        &self.0
    }
}

impl Othello {
    pub const fn new() -> Self {
        Self(Position::new())
    }

    /// Used only for internal fixtures, symmetries, and the other side's mobility.
    #[expect(
        clippy::expect_used,
        reason = "Callers transform valid positions or supply a fixed test fixture."
    )]
    #[allow(
        dead_code,
        reason = "Only the probes and learning examples import positions."
    )]
    pub fn from_parts(own: u64, opp: u64, to_move: u8, passes: u8) -> Self {
        Self(
            Position::from_parts(own, opp, to_move, passes)
                .expect("valid internal Othello position"),
        )
    }

    /// The opponent's mobility ignores pass history.
    #[allow(
        dead_code,
        reason = "Only the static evaluations query opponent mobility."
    )]
    pub fn opponent_moves(&self) -> u64 {
        Self::from_parts(self.opp(), self.own(), self.to_move() ^ 1, 0).move_mask()
    }

    pub fn legal_moves(&self, out: &mut Vec<Move>) {
        self.0.extend_legal_moves(out);
    }

    /// Callers have already selected a legal move.
    pub fn play(&mut self, mv: Move) {
        let played = self.0.play(mv);
        debug_assert!(played.is_ok(), "expected a legal move {mv}");
    }

    /// Consume one word at every ply, including forced passes.
    pub fn rollout(mut self, rng: &mut Rng) -> i32 {
        while !self.is_over() {
            if let Some(mv) = self.pick(rng.next_u64()) {
                self.play(mv);
            }
        }
        self.black_lead().signum()
    }
}

impl Game for Othello {
    type Action = Move;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.0.to_move()
    }

    fn legal_actions(&self, out: &mut Vec<Move>) {
        self.legal_moves(out);
    }

    fn play(&mut self, mv: Move) {
        Othello::play(self, mv);
    }

    fn key(&self) -> Option<u128> {
        Some(self.0.key())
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

    #[test]
    fn utility_is_always_for_black_and_rollouts_keep_the_stream_position() {
        let mut moves = Vec::new();
        let mut forced = 0;
        for seed in 0..128 {
            let root = Othello::new();
            let mut p = root;
            let mut direct = Rng::new(seed);
            let mut reference = direct.clone();
            while !p.is_over() {
                moves.clear();
                p.legal_actions(&mut moves);
                assert_eq!(p.key(), Some(p.0.key()));
                assert_eq!(p.outcome(), None);
                let word = reference.next_u64();
                let mv = moves[(word % moves.len() as u64) as usize];
                assert_eq!(p.pick(word), Some(mv));
                forced += usize::from(mv == ::othello::PASS);
                p.play(mv);
            }
            assert_eq!(
                p.outcome(),
                Some(ZeroSum(f64::from(root.rollout(&mut direct))))
            );
            assert_eq!(direct, reference);
        }
        assert!(forced > 2 * 128);
    }
}
