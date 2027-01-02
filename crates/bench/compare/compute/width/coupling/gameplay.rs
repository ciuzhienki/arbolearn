//! Report score units without rounding. Each packet belongs to a single task instance.

use crate::dots::Dots;
use crate::game::{Game, GeneralSum};

pub trait Simulation: Game<Action = u8, Utility = GeneralSum<2>> + Copy + Eq {
    fn clock(self) -> u8;
    fn limit(self) -> u8;
    // Only the first player can collect rewards before termination.
    fn advance(&mut self, slot: u8) -> u16;
    fn shock(self) -> bool {
        false
    }
    fn code(self) -> u64 {
        let key = self.key().unwrap();
        assert!(key < (1_u128 << 41));
        key as u64
    }
}

impl Simulation for Dots<2> {
    fn clock(self) -> u8 {
        self.remaining_edges() as u8
    }
    fn limit(self) -> u8 {
        self.clock()
    }
    fn advance(&mut self, slot: u8) -> u16 {
        // Native actions are unclaimed edges in increasing index order.
        let mut available = !self.edges;
        for _ in 0..slot {
            available &= available - 1;
        }
        self.play(available.trailing_zeros() as u8);
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plant {
    pub damage: u8,
    pub repair: u8,
    pub reset: u8,
    pub low: u8,
    pub high: u8,
    pub left: u8,
    pub chance: bool,
}

impl Plant {
    fn operation(self, a: u8) -> (u8, u8) {
        match a {
            0 => (self.damage, 0),
            1 => (self.damage.saturating_sub(2), self.repair),
            2 => (0, self.reset),
            _ => unreachable!(),
        }
    }

    fn earn(self, a: u8) -> u16 {
        if self.chance {
            return 0;
        }
        let (damage, fee) = self.operation(a);
        u16::from(28 - 3 * damage - fee)
    }
}

impl Game for Plant {
    type Action = u8;
    type Utility = GeneralSum<2>;
    const REWARDS: bool = true;

    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.left > 0 {
            if self.chance {
                out.extend(3..6);
            } else {
                out.extend(0..3);
            }
        }
    }
    fn play(&mut self, a: u8) {
        if self.chance {
            self.damage = (self.damage + a - 3).min(7);
            self.chance = false;
        } else {
            self.damage = self.operation(a).0;
            self.left -= 1;
            self.chance = self.left > 0;
        }
    }
    fn outcome(&self) -> Option<GeneralSum<2>> {
        (self.left == 0).then_some(GeneralSum([0., 0.]))
    }
    fn reward(&self, a: u8) -> (GeneralSum<2>, f64) {
        (GeneralSum([f64::from(self.earn(a)), 0.]), 1.)
    }
    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.chance {
            let weights = [self.low, 8 - self.low - self.high, self.high];
            out.extend(
                weights
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (3 + i as u8, f64::from(v) / 8.)),
            );
        }
        self.chance
    }
    fn key(&self) -> Option<u128> {
        // These rules are constant over one search and one packet.
        Some(u128::from(self.clock()) * 8 + u128::from(self.damage))
    }
}

impl Simulation for Plant {
    fn clock(self) -> u8 {
        self.left * 2 + u8::from(self.chance)
    }
    fn shock(self) -> bool {
        self.chance
    }
    fn limit(self) -> u8 {
        if self.chance { 8 } else { 3 }
    }
    fn advance(&mut self, slot: u8) -> u16 {
        let a = if self.chance {
            3 + u8::from(slot >= self.low) + u8::from(slot >= 8 - self.high)
        } else {
            slot
        };
        let reward = self.earn(a);
        self.play(a);
        reward
    }
}

pub const START: u8 = 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tagged<S, const N: usize> {
    pub state: S,
    pub first: [u8; N],
}

impl<S: Simulation, const N: usize> Game for Tagged<S, N> {
    type Action = u8;
    type Utility = GeneralSum<2>;
    const REWARDS: bool = S::REWARDS;

    fn to_move(&self) -> u8 {
        self.state.to_move()
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        self.state.legal_actions(out);
    }
    fn play(&mut self, a: u8) {
        if let Some(tag) = self.first.first_mut()
            && *tag == START
        {
            assert!(a < START);
            *tag = a;
        }
        self.state.play(a);
    }
    fn outcome(&self) -> Option<GeneralSum<2>> {
        self.state.outcome()
    }
    fn reward(&self, a: u8) -> (GeneralSum<2>, f64) {
        self.state.reward(a)
    }
    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        self.state.chance_outcomes(out)
    }
    fn key(&self) -> Option<u128> {
        self.state.key()
    }
}
