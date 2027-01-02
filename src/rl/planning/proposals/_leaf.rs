//! Use the same discrete policy and critic for enumerated, sampled, and widening trees.

use super::{Prediction, Proposal};
use crate::rl::{
    Discrete, PolicyBatch,
    planning::{_scored, Leaf, LeafEvaluator, ScoreError, ScoreUse},
};
use crate::rng::Rng;
use crate::root::Selection;
use std::hash::Hash;

mod _policy;

/// Adapt a single-agent [`LeafEvaluator`] to [`Proposal`]. The evaluator supplies both weights in legal order and a value at each live state. Draw with replacement from those weights. The caller supplies a nonempty legal mask even at live time limits.
///
/// Use it directly as a [`crate::rl::Policy`] for a root prediction without visiting any edges. Both scalar and batched decisions keep the normalized prior and critic in [`crate::root::TrainingTargets`]. [`Self::with_selection`] changes how the actor plays that prior. The proposal sampler and recorded-action queries still use the original distribution.
///
/// Sampled play checks [`LeafEvaluator::check_leaf_sampling`] for the whole
/// batch before the first draw. Proposal draws always apply this check,
/// even when the actor plays the mode. For epsilon-greedy scores, every
/// legal action must retain a representable share of positive exploration.
///
/// A regularized critic has already charged the decision in its value.
/// The cost-aware policy and replay methods report that same charge
/// from the same prediction, so state returns can price the observed
/// reward. A tree uses the predicted continuation value directly.
///
/// Pass this to [`super::Enumerated`] to use each legal move once, [`super::Candidates`] for a fixed number of draws, or [`super::SampledPlanner`] to open more slots as the budget grows. [`crate::rl::planning::Scored`] accepts the same evaluator for an existing recurrent model.
///
/// ```
/// use arbolearn::rl::{Discrete,Step,control::{QTable,ValuePolicy},
///     planning::{LeafProposal,Enumerated,OneStep}};
/// use arbolearn::root::Rule;
/// let mut q = QTable::default();
/// q.set(1, 0, 4.)?;
/// let proposal=LeafProposal::new(ValuePolicy::new(&q,Rule::GREEDY));
/// let step = |s:&i32,a:i32| Ok::<_, ()>(Step::new(Discrete::new(s+a,[0,1]),1.));
/// let mut model=Enumerated::new(step,proposal);
/// let root=Discrete::new(0,[0,1]);
/// let estimates=OneStep::new(&mut model).values(&[&root])?;
/// assert_eq!(estimates[0].values,[(0,1.),(1,5.)]);
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct LeafProposal<P> {
    pub policy: P,
    selection: Selection,
    scratch: Vec<f64>,
}

impl<P> LeafProposal<P> {
    pub fn new(policy: P) -> Self {
        Self {
            policy,
            selection: Selection::Sample,
            scratch: Vec::new(),
        }
    }

    /// Set the final action draw. The default samples from the prior. A mode chooses the first maximum in legal order.
    #[must_use]
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    fn check_sampling<S, A>(&self, states: &[&Discrete<S, A>]) -> Result<(), ScoreError<P::Error>>
    where
        P: LeafEvaluator<S, A>,
    {
        for state in states {
            self.policy
                .check_leaf_sampling(state.actions.len())
                .map_err(ScoreError::Evaluation)?;
        }
        Ok(())
    }

    fn leaves<'a, S, A: Eq + Hash>(
        &'a mut self,
        states: &[&'a Discrete<S, A>],
        priced: bool,
    ) -> Result<PolicyBatch<Leaf<'a, S, A>>, ScoreError<P::Error>>
    where
        P: LeafEvaluator<S, A>,
    {
        for (row, obs) in states.iter().enumerate() {
            obs.check_actions()
                .map_err(|_| ScoreError::Invalid { row })?;
        }
        _scored::evaluate_batch(
            &mut self.policy,
            states.iter().map(|&obs| (obs, 0)),
            ScoreUse::Both,
            &mut self.scratch,
            priced,
        )
    }
}

impl<S, A: Copy + Eq + Hash, P: LeafEvaluator<S, A>> Proposal<Discrete<S, A>> for LeafProposal<P> {
    type Action = A;
    type Candidate = A;
    type Parameters = Vec<f64>;
    type Error = ScoreError<P::Error>;

    fn predict(
        &mut self,
        states: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Vec<f64>>>,
    ) -> Result<(), Self::Error> {
        let batch = self.leaves(states, false)?.into_estimates();
        out.reserve(batch.len());
        for (row, leaf) in batch.into_iter().enumerate() {
            out.push(Prediction {
                policy: leaf.priors.to_vec(),
                value: leaf.value.ok_or(ScoreError::Invalid { row })?,
            });
        }
        Ok(())
    }

    fn predict_root(
        &mut self,
        states: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Vec<f64>>>,
    ) -> Result<(), Self::Error> {
        // A sampled root draws proposals. A regular prediction may instead
        // serve an enumerated menu or only bootstrap a truncated transition.
        self.check_sampling(states)?;
        self.predict(states, out)
    }

    fn draw(
        &self,
        state: &Discrete<S, A>,
        policy: &Vec<f64>,
        _: usize,
        rng: &mut Rng,
    ) -> Result<A, Self::Error> {
        if policy.len() != state.actions.len() {
            return Err(ScoreError::Misaligned { row: 0 });
        }
        self.check_sampling(&[state])?;
        Selection::Sample
            .draw(policy.iter().copied(), rng)
            .and_then(|(i, _)| state.actions.get(i))
            .copied()
            .ok_or(ScoreError::Invalid { row: 0 })
    }

    fn action(&self, candidate: A) -> A {
        candidate
    }
}

#[cfg(test)]
mod _tests;
