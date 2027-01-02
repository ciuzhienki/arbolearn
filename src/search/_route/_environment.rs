//! The synchronous part of a transition. A rules engine knows the next state, while a learned model supplies the transition with the evaluation.

use crate::game::{Game, Player, Step, Utility};
use std::fmt::Debug;

/// What routing knows before the evaluation of a new node.
pub enum Classification<U> {
    Decision(Player),
    Chance,
    Terminal(U),
    Pending,
}

pub trait Sealed {}

impl<G: Game> Sealed for G {}
impl<A, U> Sealed for crate::model::Latent<A, U> {}

/// The common types for a [`crate::search::Search`] or a [`crate::model::ModelSearch`]. Implement [`Game`] for a rules engine or [`crate::model::Evaluator`] for recurrent inference. This sealed trait lets callers read either kind of [`crate::search::Outcome`] with one function.
///
/// ```
/// use arbolearn::search::{Environment, Outcome, TrainingTargets};
///
/// fn targets<E: Environment>(result: &Outcome<'_, E>) -> TrainingTargets<E::Action, E::Utility> {
///     result.training_targets()
/// }
/// ```
pub trait Environment: Clone + Sealed {
    /// A move or chance outcome.
    type Action: Copy + Eq + Debug;
    /// The returns in player coordinates.
    type Utility: Utility;
    #[doc(hidden)]
    const PAID: bool;
    #[doc(hidden)]
    const KEYS_ARE_ACYCLIC: bool = false;

    #[doc(hidden)]
    fn apply(&mut self, action: Self::Action) -> Step<Self::Utility>;
    #[doc(hidden)]
    fn check_path(&self, action: Self::Action) -> Step<Self::Utility>;
    #[doc(hidden)]
    fn markov_key(&self) -> Option<u128>;
    #[doc(hidden)]
    fn payment(&self, action: Self::Action) -> Option<(Self::Utility, f64)>;
    #[doc(hidden)]
    fn classify(&self, outcomes: &mut Vec<(Self::Action, f64)>) -> Classification<Self::Utility>;
}

impl<G: Game> Environment for G {
    type Action = G::Action;
    type Utility = G::Utility;
    const PAID: bool = G::REWARDS;
    const KEYS_ARE_ACYCLIC: bool = G::ACYCLIC_KEYS;

    fn apply(&mut self, action: Self::Action) -> Step<Self::Utility> {
        self.try_play(action)
    }

    fn check_path(&self, action: Self::Action) -> Step<Self::Utility> {
        self.check_play(action)
    }

    fn markov_key(&self) -> Option<u128> {
        self.key()
    }

    fn payment(&self, action: Self::Action) -> Option<(Self::Utility, f64)> {
        G::REWARDS.then(|| self.reward(action))
    }

    fn classify(&self, outcomes: &mut Vec<(Self::Action, f64)>) -> Classification<Self::Utility> {
        match self.outcome() {
            Some(value) => Classification::Terminal(value),
            None if self.chance_outcomes(outcomes) => Classification::Chance,
            None => Classification::Decision(self.to_move()),
        }
    }
}
