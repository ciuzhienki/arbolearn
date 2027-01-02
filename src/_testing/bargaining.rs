//! Finite-horizon Ståhl-Rubinstein alternating-offers bargaining (I. Ståhl, *Bargaining Theory*, 1972; A. Rubinstein, *Econometrica* 50(1), 1982).
//!
//! Two players split a discrete pie of size `pie` over at most `rounds` rounds with per-round discount `discount` in `(0, 1]`. In round `r`, player `r % 2` proposes player 0's share `x` in `0..=pie`, and the responder accepts or rejects. Accepting pays the undiscounted edge reward `[x, pie - x]` and ends the game at a zero terminal; rejecting pays zero reward with edge discount `discount` and moves to round `r + 1`. Because every rejected offer enters the same next-round state, the game is a two-player general-sum directed acyclic graph with discounted edge rewards.

use std::collections::HashMap;

use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, GeneralSum, Player};

/// Responder action accepting the current split.
pub const ACCEPT: u8 = 0;

/// Responder action rejecting the current split and discounting into the next round.
pub const REJECT: u8 = 1;

/// Tolerance for comparing discounted subgame-perfect payoffs.
const TIE_TOL: f64 = 1e-12;

/// A position in the finite-horizon alternating-offers bargaining game.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bargaining {
    /// Current round index, starting at 0; reaching `rounds` ends in disagreement.
    pub round: u8,
    /// Total number of rounds before disagreement.
    pub rounds: u8,
    /// Discrete pie size.
    pub pie: u8,
    /// Whether an offer was accepted.
    pub done: bool,
    /// Proposed share for player 0 when awaiting a response, or `None` when proposing.
    pub offer: Option<u8>,
    /// IEEE 754 bit pattern of the per-round discount factor in `(0, 1]`.
    pub discount_bits: u64,
}

impl Bargaining {
    /// Creates the opening state of a `rounds`-round bargaining game over `pie` with `discount` in `(0, 1]`.
    #[must_use]
    pub fn new(pie: u8, rounds: u8, discount: f64) -> Self {
        assert!(rounds >= 1, "expected at least one round");
        assert!(
            discount.is_finite() && discount > 0.0 && discount <= 1.0,
            "discount must lie in (0, 1]"
        );
        Self {
            round: 0,
            rounds,
            pie,
            done: false,
            offer: None,
            discount_bits: discount.to_bits(),
        }
    }

    /// Returns the per-round discount factor.
    #[must_use]
    pub const fn discount(self) -> f64 {
        f64::from_bits(self.discount_bits)
    }

    /// Whether the game has ended by agreement or disagreement.
    #[must_use]
    pub const fn is_over(&self) -> bool {
        self.done || self.round >= self.rounds
    }
}

impl Game for Bargaining {
    type Action = u8;
    type Utility = GeneralSum<2>;
    const REWARDS: bool = true;

    fn to_move(&self) -> Player {
        if self.offer.is_some() {
            (self.round + 1) % 2
        } else {
            self.round % 2
        }
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.is_over() {
            return;
        }
        if self.offer.is_some() {
            out.extend([ACCEPT, REJECT]);
        } else {
            out.extend(0..=self.pie);
        }
    }

    fn play(&mut self, action: u8) {
        if self.offer.is_some() {
            if action == ACCEPT {
                self.done = true;
            } else {
                self.offer = None;
                self.round += 1;
            }
        } else {
            self.offer = Some(action);
        }
    }

    fn outcome(&self) -> Option<GeneralSum<2>> {
        self.is_over().then_some(GeneralSum([0.0, 0.0]))
    }

    fn reward(&self, action: u8) -> (GeneralSum<2>, f64) {
        match (self.offer, action) {
            (Some(x), ACCEPT) => (GeneralSum([f64::from(x), f64::from(self.pie - x)]), 1.0),
            (Some(_), _) => (GeneralSum([0.0, 0.0]), self.discount()),
            (None, _) => (GeneralSum([0.0, 0.0]), 1.0),
        }
    }

    fn key(&self) -> Option<u128> {
        let offer = u128::from(self.offer.map_or(256_u16, u16::from));
        Some(
            (u128::from(self.discount_bits) << 34)
                | (offer << 25)
                | (u128::from(self.pie) << 17)
                | (u128::from(self.rounds) << 9)
                | (u128::from(self.round) << 1)
                | u128::from(self.done),
        )
    }

    fn utility_range(&self) -> Option<(GeneralSum<2>, GeneralSum<2>)> {
        let limit = f64::from(self.pie);
        Some((GeneralSum([0.0, 0.0]), GeneralSum([limit, limit])))
    }
}

/// Uniform priors and midpoint values for [`Bargaining`].
pub struct BargainingUniform;

impl Evaluator<Bargaining> for BargainingUniform {
    fn evaluate(&mut self, batch: &[&Bargaining], out: &mut Vec<Evaluated<u8, GeneralSum<2>>>) {
        let mut actions = Vec::new();
        for state in batch {
            actions.clear();
            state.legal_actions(&mut actions);
            let n = actions.len().max(1) as f32;
            let mid = 0.5 * f64::from(state.pie);
            out.push(Evaluated {
                value: GeneralSum([mid, mid]),
                actions: actions.clone(),
                priors: vec![1.0 / n; actions.len()],
            });
        }
    }
}

/// Deduplicated set of subgame-perfect (`max^n`) discounted payoff vectors across all tie-breaks, memoized by [`Game::key`].
#[must_use]
pub fn spe_values(state: &Bargaining, memo: &mut HashMap<u128, Vec<[f64; 2]>>) -> Vec<[f64; 2]> {
    let key = state.key().unwrap_or(0);
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }
    if state.is_over() {
        memo.insert(key, vec![[0.0, 0.0]]);
        return vec![[0.0, 0.0]];
    }
    let mover = usize::from(state.to_move());
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    let mut best = f64::NEG_INFINITY;
    let mut out: Vec<[f64; 2]> = Vec::new();
    for action in actions {
        let (r, g) = state.reward(action);
        let mut next = *state;
        next.play(action);
        for v in spe_values(&next, memo) {
            let total = [r.0[0] + g * v[0], r.0[1] + g * v[1]];
            if total[mover] > best + TIE_TOL {
                best = total[mover];
                out.clear();
                out.push(total);
            } else if (total[mover] - best).abs() <= TIE_TOL
                && !out.iter().any(|e| {
                    (e[0] - total[0]).abs() <= TIE_TOL && (e[1] - total[1]).abs() <= TIE_TOL
                })
            {
                out.push(total);
            }
        }
    }
    memo.insert(key, out.clone());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_offers_transpose_to_the_same_next_round_key() {
        let mut a = Bargaining::new(4, 3, 0.5);
        a.play(1);
        a.play(REJECT);
        let mut b = Bargaining::new(4, 3, 0.5);
        b.play(3);
        b.play(REJECT);
        assert_eq!(a.key(), b.key());
        assert_eq!(a.to_move(), 1);
    }

    #[test]
    fn two_round_indifferent_split_keeps_both_equilibrium_outcomes() {
        let mut memo = HashMap::new();
        // In a single round, player 0 captures the whole pie (the only payoff maximizing player 0).
        let one = spe_values(&Bargaining::new(4, 1, 0.5), &mut memo);
        assert!(one.contains(&[4.0, 0.0]));
        assert_eq!(one.len(), 1);
        // Offering 2 in round 0 of a 2-round game with discount 0.5 makes player 1 indifferent between accepting `[2, 2]` and rejecting into `0.5 * [0, 4] = [0, 2]`.
        let mut offer_two = Bargaining::new(4, 2, 0.5);
        offer_two.play(2);
        let two = spe_values(&offer_two, &mut memo);
        assert!(two.contains(&[2.0, 2.0]));
        assert!(two.contains(&[0.0, 2.0]));
    }
}
