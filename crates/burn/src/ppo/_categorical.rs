//! A masked softmax over action slots, with one state value shared by all actions.

use super::PpoConfig;
use super::{
    _batch::{Distribution, Ratio},
    Device, Error,
};
use crate::_loss::selected_log_probability;
use crate::_network::{check_slots, matrix};
#[cfg(feature = "search")]
use arbolearn::rl::planning::{Leaf, LeafEvaluator, ScoreError};
use arbolearn::rl::{
    ActionQuery, BatchInput, BatchPolicy, Decision, Discrete, Policy, PolicyEstimate,
    PolicyEvaluator, Transition,
};
use arbolearn::rng::Rng;
use arbolearn::root::Selection;
use burn::tensor::{Bool, Int, Tensor, TensorData};
use std::sync::Arc;

/// An on-policy categorical training sample.
pub type CategoricalRow<S> = Transition<Discrete<S, usize>, usize, f64, CategoricalDraw>;

/// Distribution in the observation's legal order, and the value before acting.
#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalEstimate {
    pub probabilities: Vec<f64>,
    pub value: f32,
}

/// A selected slot with its sampling probability and frozen value. Keep the action list in its original order through training.
#[derive(Clone, Debug)]
pub struct CategoricalDraw {
    action: usize,
    legal: Vec<usize>,
    log_probability: f32,
    probability: f64,
    value: f32,
    version: Option<Arc<()>>,
}

impl CategoricalDraw {
    /// Probability under the actual collection policy, including one for a deterministic choice. Supply this to [`arbolearn::rl::returns::reanalyze_vtrace`] for recorded decisions.
    pub fn probability(&self) -> f64 {
        self.probability
    }

    /// Natural logarithm of the probability under the stochastic policy, also for the mode chosen during deterministic evaluation.
    pub fn log_probability(&self) -> f32 {
        self.log_probability
    }
    pub fn value(&self) -> f32 {
        self.value
    }
}

/// A categorical policy frozen at a particular update. Observations identify legal network columns.
#[derive(Clone, Debug)]
pub struct Categorical<M> {
    pub(super) head: crate::_inference::Inference<M>,
    pub(super) version: Option<Arc<()>>,
}

type Choice = Decision<usize, CategoricalDraw>;

#[cfg(feature = "cuda-graph")]
impl<M: crate::_capture::Snapshot> crate::PrepareCudaGraph for Categorical<M> {
    type Prepared = Categorical<crate::Captured<M>>;

    fn prepare_cuda_graph(self, ordinal: usize, rows: usize) -> Result<Self::Prepared, Error> {
        Ok(Categorical {
            head: self.head.capture(ordinal, rows)?,
            version: self.version,
        })
    }
}

impl<M> Categorical<M> {
    pub(super) fn selection(&self) -> Selection {
        if self.version.is_some() {
            Selection::Sample
        } else {
            Selection::Mode
        }
    }

    fn scores<'a, S: AsRef<[f32]> + 'a>(
        &self,
        inputs: impl ExactSizeIterator<Item = (&'a Discrete<S, usize>, bool)>,
    ) -> Result<Vec<f32>, Error> {
        let columns = self.head.outputs - 1;
        self.head.features(inputs.map(|(obs, decision)| {
            if decision {
                check_slots(obs, columns)?;
            }
            Ok(&obs.state)
        }))
    }

    /// Predict all legal probabilities and baselines in one forward pass.
    ///
    /// # Errors
    ///
    /// Rejects malformed features, duplicate or unavailable slots, empty masks, or invalid model output.
    pub fn predict<S: AsRef<[f32]>>(
        &self,
        observations: &[&Discrete<S, usize>],
    ) -> Result<Vec<CategoricalEstimate>, Error> {
        self.estimates(observations.iter().copied())
    }

    fn estimates<'a, S: AsRef<[f32]> + 'a>(
        &self,
        observations: impl ExactSizeIterator<Item = &'a Discrete<S, usize>> + Clone,
    ) -> Result<Vec<CategoricalEstimate>, Error> {
        let scores = self.scores(observations.clone().map(|obs| (obs, true)))?;
        observations
            .zip(scores.chunks_exact(self.head.outputs))
            .map(|(obs, row)| {
                let (&value, logits) = row.split_last().ok_or(Error::Output)?;
                let mut probabilities = Vec::new();
                crate::_network::probabilities(logits, &obs.actions, &mut probabilities)?;
                Ok(CategoricalEstimate {
                    probabilities,
                    value,
                })
            })
            .collect()
    }

    #[cfg(feature = "search")]
    pub(super) fn apply_mode(&self, priors: &mut [f64]) -> Result<(), Error> {
        if self.version.is_none() {
            let best = Selection::mode(priors.iter().copied()).ok_or(Error::Output)?;
            priors.fill(0.);
            *priors.get_mut(best).ok_or(Error::Output)? = 1.;
        }
        Ok(())
    }

    pub(super) fn choose<S>(
        &self,
        observation: &Discrete<S, usize>,
        estimate: CategoricalEstimate,
        rng: &mut Rng,
    ) -> Result<Choice, Error> {
        let p = &estimate.probabilities;
        let (i, probability) = self
            .selection()
            .draw(p.iter().copied(), rng)
            .ok_or(Error::Output)?;
        let action = *observation.actions.get(i).ok_or(Error::ActionSlot)?;
        let mass = *p.get(i).ok_or(Error::Output)?;
        let log_probability = mass.ln() as f32;
        if !log_probability.is_finite() {
            return Err(Error::Output);
        }
        Ok(Decision {
            action,
            info: CategoricalDraw {
                action,
                legal: observation.actions.clone(),
                log_probability,
                probability,
                value: estimate.value,
                version: self.version.clone(),
            },
        })
    }
}

/// Use this frozen actor and critic for new model predictions. A stochastic snapshot supplies its legal distribution. A greedy snapshot puts unit weight on its first mode. This inference produces no PPO training samples.
#[cfg(feature = "search")]
impl<S: AsRef<[f32]>, M> LeafEvaluator<S, usize> for Categorical<M> {
    type Error = Error;

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, S, usize>],
    ) -> Result<(), ScoreError<Error>> {
        let scores = self.scores(batch.iter().map(|leaf| (leaf.observation, true)))?;
        for (leaf, row) in batch.iter_mut().zip(scores.chunks_exact(self.head.outputs)) {
            let (&value, logits) = row.split_last().ok_or(Error::Output)?;
            crate::_network::write_probabilities(logits, &leaf.observation.actions, leaf.priors)?;
            self.apply_mode(leaf.priors)?;
            leaf.value = Some(f64::from(value));
        }
        Ok(())
    }
}

/// Re-evaluate recorded decisions under this snapshot. The critic supplies the baseline. A deterministic snapshot assigns unit mass to the first mode. Cutoffs use only the critic and can omit the action list.
impl<S: AsRef<[f32]>, M> PolicyEvaluator<Discrete<S, usize>, usize> for Categorical<M> {
    type Error = Error;

    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
    ) -> Result<Vec<PolicyEstimate>, Error> {
        let scores = self.scores(queries.iter().map(|q| (q.observation, q.action.is_some())))?;
        let mut weights = Vec::new();
        queries
            .iter()
            .zip(scores.chunks_exact(self.head.outputs))
            .map(|(q, row)| {
                let (&value, logits) = row.split_last().ok_or(Error::Output)?;
                let probability = if let Some(action) = q.action {
                    let legal = &q.observation.actions;
                    let slot = legal
                        .iter()
                        .position(|a| a == action)
                        .ok_or(Error::ActionMismatch)?;
                    crate::_network::probabilities(logits, legal, &mut weights)?;
                    self.selection()
                        .probability(weights.iter().copied(), slot)
                        .ok_or(Error::Output)?
                } else {
                    0.
                };
                Ok(PolicyEstimate {
                    value: f64::from(value),
                    probability,
                })
            })
            .collect()
    }
}

impl<S: AsRef<[f32]>, M> Policy<Discrete<S, usize>> for Categorical<M> {
    type Action = usize;
    type Info = CategoricalDraw;
    type Error = Error;

    fn act(&mut self, obs: &Discrete<S, usize>, rng: &mut Rng) -> Result<Choice, Error> {
        let estimate = self.predict(&[obs])?.pop().ok_or(Error::Output)?;
        self.choose(obs, estimate, rng)
    }
}

impl<S: AsRef<[f32]>, M> BatchPolicy<Discrete<S, usize>> for Categorical<M> {
    type Action = usize;
    type Info = CategoricalDraw;
    type Error = Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, usize>>],
    ) -> Result<Vec<Choice>, Error> {
        let estimates = self.estimates(inputs.iter().map(BatchInput::observation))?;
        inputs
            .iter_mut()
            .zip(estimates)
            .map(|(input, estimate)| {
                let (obs, rng) = input.parts();
                self.choose(obs, estimate, rng)
            })
            .collect()
    }
}

impl<S: AsRef<[f32]>> Distribution<Discrete<S, usize>, CategoricalDraw> for usize {
    type Likelihood = CategoricalRatio;
    fn features(obs: &Discrete<S, usize>) -> &[f32] {
        obs.state.as_ref()
    }

    fn same_view(a: &Discrete<S, usize>, b: &Discrete<S, usize>) -> bool {
        a.actions == b.actions && a.state.as_ref() == b.state.as_ref()
    }

    fn check(row: &CategoricalRow<S>, columns: usize, version: &Arc<()>) -> Result<(), Error> {
        let draw = &row.info;
        if !draw
            .version
            .as_ref()
            .is_some_and(|id| Arc::ptr_eq(id, version))
        {
            return Err(Error::StaleRollout);
        }
        check_slots(&row.observation, columns)?;
        if draw.action != row.action || draw.legal != row.observation.actions {
            return Err(Error::ActionMismatch);
        }
        Ok(())
    }

    fn value(info: &CategoricalDraw) -> f64 {
        f64::from(info.value)
    }

    fn ratio(
        rows: &[&CategoricalRow<S>],
        columns: usize,
        device: &Device,
    ) -> Result<Self::Likelihood, Error> {
        let n = rows.len();
        let mut mask = vec![true; n.checked_mul(columns).ok_or(Error::Dimensions)?];
        let mut actions = Vec::with_capacity(n);
        let mut old = Vec::with_capacity(n);
        for (row, illegal) in rows.iter().zip(mask.chunks_exact_mut(columns)) {
            for &slot in &row.observation.actions {
                *illegal.get_mut(slot).ok_or(Error::ActionSlot)? = false;
            }
            actions.push(row.action as i32);
            old.push(row.info.log_probability);
        }
        let illegal = Tensor::<2, Bool>::from_data(TensorData::new(mask, [n, columns]), device);
        let slots = Tensor::<2, Int>::from_data(TensorData::new(actions, [n, 1]), device);
        Ok(CategoricalRatio {
            illegal,
            slots,
            old: matrix(old, 1, device),
        })
    }
}

pub(super) struct CategoricalRatio {
    illegal: Tensor<2, Bool>,
    slots: Tensor<2, Int>,
    old: Tensor<2>,
}

impl Ratio for CategoricalRatio {
    fn evaluate(self, scores: Tensor<2>, _: PpoConfig) -> Tensor<2> {
        let log_p = selected_log_probability(scores, self.illegal, self.slots);
        (log_p - self.old).exp()
    }
}
