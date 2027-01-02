//! Weighted Huber regression with per-draw errors from the same forward pass.

use super::{
    DEFAULT_BACKUP, DecisionRule, Device, Discrete, Dqn, Error, Network, Row, Update, matrix, read,
};
use burn::tensor::Tensor;
use std::ops::Range;

/// Diagnostics for a weighted DQN step. Draws of a repeated row each have
/// an entry, even when the learner uses more than one device.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedUpdate {
    /// The loss is `sum(weight * Huber(error)) / batch_size`.
    pub update: Update,
    /// Signed target minus the selected online Q **before** updating.
    /// Weights affect the loss only. Errors remain in sampling order.
    pub errors: Vec<f32>,
}

impl<M: Network> Dqn<M> {
    /// Train as in [`Self::update`] with one importance weight per replay draw.
    /// Supply `PrioritySample::uniform_weight` from a
    /// [`arbolearn::rl::training::PrioritizedTrainer`] for the uniform objective,
    /// or raise it to a power between zero and one for partial correction.
    /// Divide by the number of draws even if the weights sum to a different total.
    ///
    /// # Errors
    ///
    /// As for [`Self::update`]. Weights must match the batch, be finite and
    /// nonnegative in single precision, and have at least one positive entry.
    /// Reject positive weights that round to zero. All samples must be valid.
    pub fn update_weighted<S: AsRef<[f32]>, I>(
        &mut self,
        rows: &[&Row<S, I>],
        weights: &[f64],
    ) -> Result<WeightedUpdate, Error> {
        self.update_weighted_with_rule(rows, weights, DEFAULT_BACKUP)
    }

    /// Apply [`Self::update_with_rule`] with the per-draw weighting of
    /// [`Self::update_weighted`]. The rule controls successor decisions.
    ///
    /// # Errors
    ///
    /// Combines the checks from both methods before the optimizer step.
    pub fn update_weighted_with_rule<S: AsRef<[f32]>, I>(
        &mut self,
        rows: &[&Row<S, I>],
        weights: &[f64],
        rule: impl DecisionRule<Discrete<S, usize>, usize>,
    ) -> Result<WeightedUpdate, Error> {
        self.at_rate(self.config.learning_rate)
            .weighted_bootstrap(rows, weights, rule)
    }

    /// Train against complete action returns as in [`Self::update_returns`],
    /// using the importance weights of [`Self::update_weighted`]. The target
    /// can include a multi-step return or a fresh search at a replayed state.
    ///
    /// # Errors
    ///
    /// Combines the checks from both methods before the optimizer step.
    pub fn update_weighted_returns<S: AsRef<[f32]>, I>(
        &mut self,
        rows: &[&Row<S, I>],
        targets: &[f64],
        weights: &[f64],
    ) -> Result<WeightedUpdate, Error> {
        self.at_rate(self.config.learning_rate)
            .weighted_returns(rows, targets, weights)
    }
}

// Device jobs are prepared in ascending row order. Lend each job a
// disjoint part of the caller's storage before starting any workers.
// Ordinary updates leave both slices empty and never read back a vector.
#[derive(Default)]
pub(super) struct Feedback<'a> {
    weights: &'a [f64],
    rest: &'a mut [f32],
}

impl<'a> Feedback<'a> {
    pub(super) fn new(
        len: usize,
        weights: &'a [f64],
        errors: &'a mut Vec<f32>,
    ) -> Result<Self, Error> {
        crate::_parallel::check_weights(len, weights)?;
        errors.resize(len, 0.);
        Ok(Self {
            weights,
            rest: errors,
        })
    }

    pub(super) fn shard(
        &mut self,
        range: Range<usize>,
        device: &Device,
    ) -> Result<Option<Shard<'a>>, Error> {
        if self.weights.is_empty() {
            return Ok(None);
        }
        if self.weights.len() - self.rest.len() != range.start {
            return Err(Error::Dimensions);
        }
        let data = self.weights.get(range.clone()).ok_or(Error::Dimensions)?;
        let (errors, rest) = std::mem::take(&mut self.rest)
            .split_at_mut_checked(range.len())
            .ok_or(Error::Dimensions)?;
        self.rest = rest;
        let weights = matrix(data.iter().map(|&w| w as f32).collect(), 1, device);
        Ok(Some(Shard { weights, errors }))
    }
}

pub(super) struct Shard<'a> {
    weights: Tensor<2>,
    errors: &'a mut [f32],
}

impl Shard<'_> {
    pub(super) fn observe(self, errors: &Tensor<2>) -> Result<Tensor<2>, Error> {
        let before = read(errors.clone().detach())?;
        if before.len() != self.errors.len() {
            return Err(Error::Dimensions);
        }
        self.errors.copy_from_slice(&before);
        Ok(self.weights.autodiff())
    }
}
