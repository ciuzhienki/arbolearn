//! Share legal action scoring and root readout across frozen models.

use super::Inference;
use crate::_network::{check_parameters, check_slots, check_width};
use crate::{Error, Network};
use arbolearn::rl::control::{Behavior, DecisionRule};
use arbolearn::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Decision, Discrete,
    Policy, PricedDecision, PricedDecisions,
};
use arbolearn::rng::Rng;
use arbolearn::root::Rule as RootRule;
use std::ops::Range;

/// Apply a root decision rule to one contiguous block of frozen scores.
///
/// Freeze a [standalone model](Self::from_model), [supervised outputs](crate::supervised::Supervised::policy), or [a Q network](crate::Dqn::policy). Action IDs index the selected block from zero. Legal order controls tie breaking. The snapshot keeps its original weights across later updates.
///
/// The rule sees raw scores. For a categorical model these are logits. Greedy play selects a most probable legal action. A logit alone has no interpretation as an expected return. Supply scores in payoff units for value estimation and off-policy backups.
#[derive(Clone, Debug)]
pub struct ScorePolicy<M, R = RootRule> {
    head: Inference<M>,
    columns: Range<usize>,
    exploration: R,
}

#[cfg(feature = "cuda-graph")]
impl<M: crate::_capture::Snapshot, R> crate::PrepareCudaGraph for ScorePolicy<M, R> {
    type Prepared = ScorePolicy<crate::Captured<M>, R>;

    fn prepare_cuda_graph(self, ordinal: usize, rows: usize) -> Result<Self::Prepared, Error> {
        Ok(ScorePolicy {
            head: self.head.capture(ordinal, rows)?,
            exploration: self.exploration,
            columns: self.columns,
        })
    }
}

impl<M, R> ScorePolicy<M, R> {
    /// Evaluate a batch and return each row in its own legal action order. A snapshot checks the entire network output before extracting legal scores. For a masked successor backup see [`crate::Dqn::targets_with_rule`].
    ///
    /// # Errors
    ///
    /// Rejects malformed features, invalid masks, wrong output shapes or types, and non-finite scores in any column, including illegal slots.
    pub fn values<S: AsRef<[f32]>>(
        &self,
        observations: &[&Discrete<S, usize>],
    ) -> Result<Vec<Vec<f64>>, Error> {
        self.legal_rows(
            observations.iter().copied(),
            |_, q| q,
            std::convert::identity,
        )
    }

    // Build each final row directly, with or without action labels.
    fn legal_rows<'a, S: AsRef<[f32]> + 'a, T, U>(
        &self,
        observations: impl ExactSizeIterator<Item = &'a Discrete<S, usize>> + Clone,
        score: impl Fn(usize, f64) -> T,
        finish: impl Fn(Vec<T>) -> U,
    ) -> Result<Vec<U>, Error> {
        let outputs = self.head.outputs;
        let scores = self.head.features(observations.clone().map(|obs| {
            check_slots(obs, self.columns.len())?;
            Ok(&obs.state)
        }))?;
        let mut rows = Vec::with_capacity(observations.len());
        for (obs, row) in observations.zip(scores.chunks_exact(outputs)) {
            let row = row.get(self.columns.clone()).ok_or(Error::Output)?;
            let mut values = Vec::with_capacity(obs.actions.len());
            for &a in &obs.actions {
                let q = *row.get(a).ok_or(Error::ActionSlot)?;
                values.push(score(a, f64::from(q)));
            }
            rows.push(finish(values));
        }
        Ok(rows)
    }
}

/// Use frozen scores as a one-level teacher under any `arbolearn::root::Rule`. The rule on `ValuePolicy` supplies all exploration. The snapshot's ordinary behavior setting is only used by its direct policy.
impl<S: AsRef<[f32]>, M, R> arbolearn::rl::control::Scorer<Discrete<S, usize>>
    for ScorePolicy<M, R>
{
    type Action = usize;
    type Utility = f64;
    type Error = Error;

    fn scores(
        &mut self,
        observations: &[&Discrete<S, usize>],
    ) -> Result<Vec<arbolearn::rl::control::Scores<usize>>, Error> {
        self.legal_rows(
            observations.iter().copied(),
            |a, q| (a, q),
            |values| arbolearn::rl::control::Scores { player: 0, values },
        )
    }
}

impl<S: AsRef<[f32]>, M, R: DecisionRule<Discrete<S, usize>, usize>> Policy<Discrete<S, usize>>
    for ScorePolicy<M, R>
{
    type Action = usize;
    type Info = Behavior;
    type Error = Error;

    fn act(
        &mut self,
        obs: &Discrete<S, usize>,
        rng: &mut Rng,
    ) -> Result<Decision<usize, Behavior>, Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &Discrete<S, usize>,
        rng: &mut Rng,
    ) -> Result<PricedDecision<usize, Behavior>, Error> {
        let values = self.values(&[obs])?;
        Ok(obs.choose_with_cost(values.first().ok_or(Error::Output)?, &self.exploration, rng)?)
    }
}

impl<S: AsRef<[f32]>, M, R: DecisionRule<Discrete<S, usize>, usize>> BatchPolicy<Discrete<S, usize>>
    for ScorePolicy<M, R>
{
    type Action = usize;
    type Info = Behavior;
    type Error = Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, usize>>],
    ) -> Result<Vec<Decision<usize, Behavior>>, Error> {
        self.act_batch_with_costs(inputs)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, usize>>],
    ) -> Result<PricedDecisions<usize, Behavior>, Error> {
        let values = self.legal_rows(
            inputs.iter().map(BatchInput::observation),
            |_, q| q,
            std::convert::identity,
        )?;
        inputs
            .iter_mut()
            .zip(values)
            .map(|(input, row)| {
                let (obs, rng) = input.parts();
                Ok(obs.choose_with_cost(&row, &self.exploration, rng)?)
            })
            .collect()
    }
}

impl<S: AsRef<[f32]>, M, R: DecisionRule<Discrete<S, usize>, usize>>
    ActionEvaluator<Discrete<S, usize>, usize> for ScorePolicy<M, R>
{
    type Error = Error;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
    ) -> Result<Vec<ActionEstimate>, Error> {
        self.evaluate_action_costs(queries)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate>, Error> {
        let observations = queries.iter().map(|q| q.observation).collect::<Vec<_>>();
        let values = self.values(&observations)?;
        queries
            .iter()
            .zip(values)
            .map(|(query, scores)| {
                Ok(query
                    .observation
                    .estimate_and_cost(&scores, query.action, &self.exploration)?)
            })
            .collect()
    }
}

impl<M: Network, R> ScorePolicy<M, R> {
    /// Freeze a model on the requested device without creating a learner. Every output column represents one action. Use [`crate::Mlp::from_weights`] to load exported weights first. Checking the weights can synchronize the device.
    ///
    /// # Errors
    ///
    /// Rejects invalid widths and duplicate parameter IDs under the same rules as [`crate::Dqn::new`]. Parameter validation can fail on a device read and returns [`Error::NonFiniteLoss`] for non-finite weights. [`Self::values`] checks the observations and outputs at prediction time.
    pub fn from_model(model: M, device: &crate::Device, exploration: R) -> Result<Self, Error> {
        check_width(model.inputs())?;
        check_width(model.outputs())?;
        check_parameters(&model)?;
        let device = device.clone().without_autodiff();
        let mut policy = Self::snapshot(&model, &device, exploration);
        policy.head.model = policy.head.model.to_device(&device);
        crate::_adam::parameters::validate_all(&policy.head.model)?;
        Ok(policy)
    }

    pub(crate) fn snapshot(model: &M, device: &crate::Device, exploration: R) -> Self {
        Self::block(model, device, 0..model.outputs(), exploration)
    }

    pub(crate) fn block(
        model: &M,
        device: &crate::Device,
        columns: Range<usize>,
        exploration: R,
    ) -> Self {
        Self {
            head: Inference::new(model, device),
            columns,
            exploration,
        }
    }
}
