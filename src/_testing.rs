//! Games and evaluators for tests only; the library itself contains no game.

pub mod bargaining;
pub mod dice;
pub mod dobutsu;
pub mod dots;
pub mod endgame;
pub mod ewn;
pub mod hex;
pub mod kalah;
pub mod othello;
pub mod paid;
pub mod rolit;
pub mod shuttle;
pub mod three;
pub mod tictactoe;
pub mod yahtzee;

use std::hash::{DefaultHasher, Hash, Hasher};

use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, ZeroSum};

mod _uniform;
pub use _uniform::{Uniform, legal};

/// Pseudo-random but deterministic values and priors, derived from a hash of the state, so that ties are rare.
pub struct Hashed;

impl Hashed {
    fn unit(hasher: &DefaultHasher, salt: u64) -> f64 {
        let mut h = hasher.clone();
        salt.hash(&mut h);
        (h.finish() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

impl<G: Game<Utility = ZeroSum> + Hash> Evaluator<G> for Hashed {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, ZeroSum>>) {
        let mut actions = Vec::new();
        for state in batch {
            actions.clear();
            state.legal_actions(&mut actions);
            let mut hasher = DefaultHasher::new();
            state.hash(&mut hasher);
            let value = 2.0 * Self::unit(&hasher, 0) - 1.0;
            let priors = (0..actions.len())
                .map(|i| (0.05 + Self::unit(&hasher, i as u64 + 1)) as f32)
                .collect();
            out.push(Evaluated {
                value: ZeroSum(value),
                actions: actions.clone(),
                priors,
            });
        }
    }
}

/// A game with its key hidden, so that the search builds a tree; the reference search is a tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tree<G>(pub G);

impl<G: Game> Game for Tree<G> {
    type Action = G::Action;
    type Utility = G::Utility;

    fn to_move(&self) -> crate::game::Player {
        self.0.to_move()
    }

    fn legal_actions(&self, out: &mut Vec<G::Action>) {
        self.0.legal_actions(out);
    }

    fn play(&mut self, action: G::Action) {
        self.0.play(action);
    }

    fn outcome(&self) -> Option<G::Utility> {
        self.0.outcome()
    }

    fn chance_outcomes(&self, out: &mut Vec<(G::Action, f64)>) -> bool {
        self.0.chance_outcomes(out)
    }

    fn utility_range(&self) -> Option<(G::Utility, G::Utility)> {
        self.0.utility_range()
    }
}

/// A game of two players with a zero sum whose utilities lie in `[-1, 1]`, declared so that the search proves values; the base games of the tests declare nothing, so that bounds change no test that is not about them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bounded<G>(pub G);

impl<G: Game<Utility = ZeroSum>> Game for Bounded<G> {
    type Action = G::Action;
    type Utility = ZeroSum;

    fn to_move(&self) -> crate::game::Player {
        self.0.to_move()
    }

    fn legal_actions(&self, out: &mut Vec<G::Action>) {
        self.0.legal_actions(out);
    }

    fn play(&mut self, action: G::Action) {
        self.0.play(action);
    }

    fn try_play(&mut self, action: G::Action) -> crate::game::Step<ZeroSum> {
        self.0.try_play(action)
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome()
    }

    fn chance_outcomes(&self, out: &mut Vec<(G::Action, f64)>) -> bool {
        self.0.chance_outcomes(out)
    }

    fn key(&self) -> Option<u128> {
        self.0.key()
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        Some((ZeroSum(-1.0), ZeroSum(1.0)))
    }
}

/// An evaluator of a game, applied to the game inside [`Bounded`] and [`Tree`] wrappers.
pub struct Inner<E>(pub E);

impl<G: Game<Utility = ZeroSum>, E: Evaluator<G>> Evaluator<Bounded<G>> for Inner<E> {
    fn evaluate(&mut self, batch: &[&Bounded<G>], out: &mut Vec<Evaluated<G::Action, ZeroSum>>) {
        let inner: Vec<&G> = batch.iter().map(|b| &b.0).collect();
        self.0.evaluate(&inner, out);
    }
}

impl<G: Game<Utility = ZeroSum>, E: Evaluator<G>> Evaluator<Tree<Bounded<G>>> for Inner<E> {
    fn evaluate(
        &mut self,
        batch: &[&Tree<Bounded<G>>],
        out: &mut Vec<Evaluated<G::Action, ZeroSum>>,
    ) {
        let inner: Vec<&G> = batch.iter().map(|b| &b.0.0).collect();
        self.0.evaluate(&inner, out);
    }
}
