//! Behavior probabilities come from the play rule. The teacher can have a different action distribution.

use super::{
    ModelPlanner, Planner, Play, Proposal, SampledPlanner, TrainingTargets,
    proposals::physical_action,
};
use crate::rl::{Decision, Discrete, control::ActionProbability};
use crate::rng::Rng;
use crate::root::Selection;
use std::hash::Hash;

impl Play {
    /// Choose a slot in a dense root and return its conditional behavior probability. Slots must identify distinct physical actions. To group repeated proposals, use [`Self::probability`].
    ///
    /// [`Self::Recommended`] only requires a recommendation inside the row, even when the teacher gives it zero mass. Other rules use [`Selection::draw`] and can act without a recommendation.
    ///
    /// ```
    /// use arbolearn::{rl::planning::Play, rng::Rng};
    /// let mut rng = Rng::new(4);
    /// let policy = [0., 0.25, 0.75];
    /// assert_eq!(Play::Recommended.draw_slot(Some(0), &policy, &mut rng), Some((0, 1.)));
    /// assert_eq!(Play::Mode.draw_slot(None, &policy, &mut rng), Some((2, 1.)));
    /// assert_eq!(Play::Improved.slot_probability(2, &policy, 1), Some(0.25));
    /// ```
    pub fn draw_slot(
        self,
        recommended: Option<usize>,
        weights: &[f64],
        rng: &mut Rng,
    ) -> Option<(usize, f64)> {
        match self.selection() {
            None => recommended.filter(|&i| i < weights.len()).map(|i| (i, 1.)),
            Some(selection) => selection.draw(weights.iter().copied(), rng),
        }
    }

    /// Probability of `slot` given the rule and the recorded action in a dense row. Unsupported slots have zero probability as required by [`ActionProbability`]. An invalid recorded index gives `None`.
    pub fn slot_probability(self, played: usize, weights: &[f64], slot: usize) -> Option<f64> {
        weights.get(played)?;
        self.executed(played == slot, || {
            if slot < weights.len() {
                Selection::Sample.probability(weights.iter().copied(), slot)
            } else {
                Some(0.)
            }
        })
    }

    fn executed(self, played: bool, sample: impl FnOnce() -> Option<f64>) -> Option<f64> {
        match self {
            Self::Improved => sample(),
            Self::Recommended | Self::Mode => Some(f64::from(played)),
        }
    }

    fn row<A: PartialEq>(
        self,
        played: &A,
        actions: &[A],
        sample: impl FnOnce() -> Option<Vec<f64>>,
    ) -> Option<Vec<f64>> {
        match self {
            Self::Improved => sample(),
            Self::Recommended | Self::Mode => {
                Some(actions.iter().map(|a| f64::from(a == played)).collect())
            }
        }
    }

    pub(super) fn projected<'a, A, C, U, K>(
        self,
        decision: &'a Decision<A, TrainingTargets<C, U>>,
        actions: &[A],
        physical: impl Fn(&'a C) -> K,
    ) -> Option<Vec<f64>>
    where
        A: Eq + Hash,
        K: Eq + Hash + std::borrow::Borrow<A>,
    {
        // As with the scalar fallback, an empty query never inspects the decision.
        if actions.is_empty() {
            return Some(Vec::new());
        }
        self.row(&decision.action, actions, || {
            decision.info.sample_masses(actions, physical)
        })
    }

    /// Probability of executing `action`, given the choice and the rule used to play it. Deterministic rules place all mass on the actual move. Sampling adds the probabilities of all proposals mapped to the same physical action.
    pub fn probability<A: PartialEq, C, U>(
        self,
        decision: &Decision<A, TrainingTargets<C, U>>,
        action: &A,
        physical: impl Fn(&C) -> A,
    ) -> Option<f64> {
        self.executed(decision.action == *action, || {
            decision
                .info
                .probability_of(Selection::Sample, |c| physical(c) == *action)
        })
    }
}

impl<M, S, A: PartialEq, U, X> ActionProbability<Discrete<S, A>, A, super::OneStepValues<A, U>>
    for super::OneStep<'_, M, X>
{
    fn action_probability(
        &self,
        _: &Discrete<S, A>,
        decision: &Decision<A, super::OneStepValues<A, U>>,
        action: &A,
    ) -> Option<f64> {
        Some(f64::from(decision.action == *action))
    }
}

impl<E, S, A: Copy + Eq, U> ActionProbability<Discrete<S, A>, A, TrainingTargets<A, U>>
    for Planner<E, A>
{
    fn action_probability(
        &self,
        _: &Discrete<S, A>,
        decision: &Decision<A, TrainingTargets<A, U>>,
        action: &A,
    ) -> Option<f64> {
        self.play.probability(decision, action, |a| *a)
    }

    fn action_probabilities(
        &self,
        _: &Discrete<S, A>,
        decision: &Decision<A, TrainingTargets<A, U>>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + Hash,
    {
        self.play.row(&decision.action, actions, || {
            decision.info.probabilities_for(Selection::Sample, actions)
        })
    }
}

impl<M, S, A: Copy + Eq, U> ActionProbability<Discrete<S, A>, A, TrainingTargets<A, U>>
    for ModelPlanner<'_, M, A>
{
    fn action_probability(
        &self,
        obs: &Discrete<S, A>,
        decision: &Decision<A, TrainingTargets<A, U>>,
        action: &A,
    ) -> Option<f64> {
        self.planner.action_probability(obs, decision, action)
    }

    fn action_probabilities(
        &self,
        obs: &Discrete<S, A>,
        decision: &Decision<A, TrainingTargets<A, U>>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + Hash,
    {
        self.planner.action_probabilities(obs, decision, actions)
    }
}

impl<S, M: Proposal<S>, T> ActionProbability<S, M::Action, TrainingTargets<M::Candidate>>
    for SampledPlanner<T, M>
where
    M::Action: PartialEq,
{
    fn action_probability(
        &self,
        _: &S,
        decision: &Decision<M::Action, TrainingTargets<M::Candidate>>,
        action: &M::Action,
    ) -> Option<f64> {
        self.play
            .probability(decision, action, physical_action::<S, M>(&self.model))
    }

    fn action_probabilities(
        &self,
        _: &S,
        decision: &Decision<M::Action, TrainingTargets<M::Candidate>>,
        actions: &[M::Action],
    ) -> Option<Vec<f64>>
    where
        M::Action: Eq + Hash,
    {
        self.play
            .projected(decision, actions, physical_action::<S, M>(&self.model))
    }
}

#[cfg(test)]
mod _tests;
