//! Mapping from Go positions to search nodes. The game remembers the path behind a node.

use super::{Color, Go, PASS};
use arbolearn::game::{Game, Player, Step, ZeroSum};

impl Game for Go {
    type Action = u16;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.color_to_move() as Player
    }

    fn legal_actions(&self, out: &mut Vec<u16>) {
        if !self.is_over() {
            out.extend((0..self.board().point_count()).filter(|&mv| self.0.is_pseudo_legal(mv)));
            out.push(PASS);
        }
    }

    fn play(&mut self, mv: u16) {
        let result = self.0.play(mv);
        debug_assert!(result.is_ok(), "expected a legal path action {mv}");
    }

    fn check_play(&self, mv: u16) -> Step<ZeroSum> {
        if self.is_legal(mv) {
            Step::Legal
        } else {
            Step::Illegal
        }
    }

    fn try_play(&mut self, mv: u16) -> Step<ZeroSum> {
        if self.0.play(mv).is_ok() {
            Step::Legal
        } else {
            Step::Illegal
        }
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome().map(|score| ZeroSum(f64::from(score)))
    }

    fn key(&self) -> Option<u128> {
        // Each search has a fixed size and komi. Profile scores use the low key bits as a seed, so retain the original benchmark encoding.
        let [a, b] = self.board().hash();
        let tail = u64::from(self.color_to_move() == Color::White)
            | u64::from(self.0.passes()) << 1
            | u64::from(self.board().ko().unwrap_or(PASS)) << 8;
        let hi = a ^ mix(tail ^ 0x1234_5678);
        let lo = b ^ mix(tail ^ 0x8765_4321_0000);
        Some(u128::from(hi) << 64 | u128::from(lo))
    }
}

/// Mixer shared by the benchmark key and the synthetic profile evaluator.
pub fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_node_lists_the_retake_but_this_path_forbids_it() {
        let mut game = Go::new(4, 0.5).unwrap();
        for mv in [13, 14, 8, 11, 5, 6, PASS, 9, 10, PASS] {
            assert_eq!(game.try_play(mv), Step::Legal);
        }
        game.0.set_to_move(Color::White).unwrap();
        let mut actions = Vec::new();
        game.legal_actions(&mut actions);
        assert!(actions.contains(&9));
        let before = game.key();
        assert_eq!(game.check_play(9), Step::Illegal);
        assert_eq!(game.try_play(9), Step::Illegal);
        assert_eq!(game.key(), before);
        actions.retain(|&mv| game.check_play(mv) == Step::Legal);
        assert_eq!(actions, game.0.legal_moves());
    }

    #[test]
    fn final_utility_is_for_black_and_no_further_actions_are_listed() {
        let mut game = Go::new(3, 0.5).unwrap();
        game.play(4);
        game.play(PASS);
        assert_eq!(game.outcome(), None);
        game.play(PASS);
        assert_eq!(game.outcome(), Some(ZeroSum(1.0)));
        assert_eq!(game.check_play(PASS), Step::Illegal);
        let mut moves = Vec::new();
        game.legal_actions(&mut moves);
        assert!(moves.is_empty());
    }
}
