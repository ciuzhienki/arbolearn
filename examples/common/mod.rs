//! The rules shared by the solver and the request protocol examples.

use arbolearn::game::{Game, Player, ZeroSum};

#[derive(Clone)]
pub(super) struct Pile {
    pub stones: u8,
    pub player: Player,
}

impl Game for Pile {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.player
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        out.extend(1..=self.stones.min(2));
    }

    fn play(&mut self, action: u8) {
        self.stones -= action;
        self.player ^= 1;
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.stones == 0).then_some(ZeroSum(if self.player == 0 { -1.0 } else { 1.0 }))
    }

    fn key(&self) -> Option<u128> {
        Some(2 * u128::from(self.stones) + u128::from(self.player))
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        Some((ZeroSum(-1.0), ZeroSum(1.0)))
    }
}
