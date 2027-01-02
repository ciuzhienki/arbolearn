//! Play a predicted root directly and keep the same label format as a searched decision.

use super::{Discrete, Hash, Leaf, LeafEvaluator, LeafProposal, Rng, ScoreError, Selection};
use crate::rl::{
    ActionQuery, BatchInput, BatchPolicy, Decision, Policy, PolicyBatch, PolicyEstimate,
    PolicyEvaluator, PricedDecision, PricedDecisions, control::ActionProbability,
};
use crate::rng::WeightScale;
use crate::root::TrainingTargets;

type Choice<A> = Decision<A, TrainingTargets<A>>;

impl<P> LeafProposal<P> {
    // Keep the proposal path free to use the raw weights. A direct policy stores probabilities, including zeroes at legal but unsupported actions.
    fn roots<'a, S, A: Eq + Hash, T>(
        &'a mut self,
        observations: &[&'a Discrete<S, A>],
        mut map: impl FnMut(usize, Leaf<'a, S, A>) -> Result<T, ScoreError<P::Error>>,
    ) -> Result<PolicyBatch<T>, ScoreError<P::Error>>
    where
        P: LeafEvaluator<S, A>,
    {
        self.leaves(observations, true)?.try_map(|row, leaf, _| {
            let scale =
                WeightScale::new(leaf.priors.iter().copied()).ok_or(ScoreError::Invalid { row })?;
            for weight in &mut *leaf.priors {
                *weight = scale.probability(*weight);
            }
            map(row, leaf)
        })
    }

    /// Predict a prior and a baseline per observation, in one evaluator call for a nonempty batch. This needs neither dynamics nor a random stream.
    ///
    /// # Errors
    ///
    /// Returns an error for empty or duplicate legal sets, evaluator failures, or invalid predictions.
    pub fn targets<S, A: Clone + Eq + Hash>(
        &mut self,
        observations: &[&Discrete<S, A>],
    ) -> Result<Vec<TrainingTargets<A>>, ScoreError<P::Error>>
    where
        P: LeafEvaluator<S, A>,
    {
        self.targets_with_costs(observations)
            .map(PolicyBatch::into_estimates)
    }

    fn targets_with_costs<S, A: Clone + Eq + Hash>(
        &mut self,
        observations: &[&Discrete<S, A>],
    ) -> Result<PolicyBatch<TrainingTargets<A>>, ScoreError<P::Error>>
    where
        P: LeafEvaluator<S, A>,
    {
        self.roots(observations, |_, leaf| {
            Ok(TrainingTargets {
                policy: leaf
                    .observation
                    .actions
                    .iter()
                    .cloned()
                    .zip(leaf.priors.iter().copied())
                    .collect(),
                value: leaf.value,
            })
        })
    }

    fn play_targets<S, A: Clone + Eq + Hash>(
        &mut self,
        observations: &[&Discrete<S, A>],
    ) -> Result<PolicyBatch<TrainingTargets<A>>, ScoreError<P::Error>>
    where
        P: LeafEvaluator<S, A>,
    {
        let targets = self.targets_with_costs(observations)?;
        if self.selection == Selection::Sample {
            self.check_sampling(observations)?;
        }
        Ok(targets)
    }
}

fn play<A: Clone, E>(
    info: TrainingTargets<A>,
    selection: Selection,
    rng: &mut Rng,
    row: usize,
) -> Result<Choice<A>, ScoreError<E>> {
    let action = info
        .select(selection, rng)
        .ok_or(ScoreError::Invalid { row })?
        .clone();
    Ok(Decision { action, info })
}

impl<S, A: Clone + Eq + Hash, P: LeafEvaluator<S, A>> Policy<Discrete<S, A>> for LeafProposal<P> {
    type Action = A;
    type Info = TrainingTargets<A>;
    type Error = ScoreError<P::Error>;

    fn act(&mut self, obs: &Discrete<S, A>, rng: &mut Rng) -> Result<Choice<A>, Self::Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<PricedDecision<Self::Action, Self::Info>, Self::Error> {
        let (info, cost) = self
            .play_targets(&[obs])?
            .into_rows()
            .next()
            .ok_or(ScoreError::Invalid { row: 0 })?;
        play(info, self.selection, rng, 0).map(|decision| (decision, cost))
    }
}

impl<S, A: Clone + Eq + Hash, P: LeafEvaluator<S, A>> BatchPolicy<Discrete<S, A>>
    for LeafProposal<P>
{
    type Action = A;
    type Info = TrainingTargets<A>;
    type Error = ScoreError<P::Error>;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<Vec<Choice<A>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        let observations = inputs
            .iter()
            .map(BatchInput::observation)
            .collect::<Vec<_>>();
        self.play_targets(&observations)?.try_map(|row, info, _| {
            let input = inputs.get_mut(row).ok_or(ScoreError::Misaligned { row })?;
            play(info, self.selection, input.parts().1, row)
        })
    }
}

impl<S, A: PartialEq, P> ActionProbability<Discrete<S, A>, A, TrainingTargets<A>>
    for LeafProposal<P>
{
    fn action_probability(
        &self,
        _: &Discrete<S, A>,
        decision: &Choice<A>,
        action: &A,
    ) -> Option<f64> {
        decision
            .info
            .probability_of(self.selection, |a| a == action)
    }

    fn action_probabilities(
        &self,
        _: &Discrete<S, A>,
        decision: &Choice<A>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + Hash,
    {
        if actions.is_empty() {
            return Some(Vec::new());
        }
        decision.info.probabilities_for(self.selection, actions)
    }
}

/// Evaluate the predicted prior for a recorded action, even if the actor plays the mode. The critic baseline stays fixed. A bootstrap still needs the live action set.
impl<S, A: Eq + Hash, P: LeafEvaluator<S, A>> PolicyEvaluator<Discrete<S, A>, A>
    for LeafProposal<P>
{
    type Error = ScoreError<P::Error>;

    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<Vec<PolicyEstimate>, Self::Error> {
        self.evaluate_policy_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_policy_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<PolicyBatch<PolicyEstimate>, Self::Error> {
        let observations = queries.iter().map(|q| q.observation).collect::<Vec<_>>();
        self.roots(&observations, |row, leaf| {
            let q = queries.get(row).ok_or(ScoreError::Misaligned { row })?;
            let probability = if let Some(action) = q.action {
                let i = leaf
                    .observation
                    .actions
                    .iter()
                    .position(|a| a == action)
                    .ok_or(ScoreError::Misaligned { row })?;
                Selection::Sample
                    .probability(leaf.priors.iter().copied(), i)
                    .ok_or(ScoreError::Invalid { row })?
            } else {
                0.
            };
            Ok(PolicyEstimate {
                value: leaf.value.ok_or(ScoreError::Invalid { row })?,
                probability,
            })
        })
    }
}
