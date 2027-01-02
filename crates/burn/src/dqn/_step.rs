//! Choose the step size and target refresh independently of the backup and sampling rule.

use super::{
    DecisionRule, Discrete, Dqn, Error, Feedback, Network, PreparedBatch, Row, Update,
    WeightedUpdate,
};

/// One update with a chosen learning rate and optional target refresh. Obtain from [`Dqn::at_rate`].
/// Dropping the step has no effect, even after a validation error.
#[must_use = "choose a successor rule or supply complete returns to train"]
pub struct DqnStep<'a, M> {
    pub(super) agent: &'a mut Dqn<M>,
    pub(super) rate: f64,
    pub(super) sync: Option<bool>,
}

impl<M: Network> Dqn<M> {
    /// Use a scheduled learning rate for just the next call on this handle.
    /// Keep the configured rate and the optimizer state. Each training method
    /// checks that the requested rate is finite and positive before updating.
    /// Use [`Self::updates`] as the clock when retrying failed batches.
    pub fn at_rate(&mut self, rate: f64) -> DqnStep<'_, M> {
        DqnStep {
            agent: self,
            rate,
            sync: None,
        }
    }
}

impl<M: Network> DqnStep<'_, M> {
    /// Override the periodic target copy for this update alone. With
    /// `true`, bootstrap from the old target and copy the updated online
    /// weights after a successful step. With `false`, keep the old target
    /// even on a scheduled boundary. The next call resumes the global
    /// update clock. A failed or dropped step cannot change the target.
    pub fn with_target_sync(mut self, sync: bool) -> Self {
        self.sync = Some(sync);
        self
    }

    /// Use this rate with [`Dqn::update_prepared`].
    ///
    /// # Errors
    ///
    /// Checks batch compatibility and the learning rate.
    pub fn prepared(self, batch: &PreparedBatch) -> Result<Update, Error> {
        self.retained(batch, Feedback::default())
    }

    /// Reuse retained inputs with fresh importance weights. Return the
    /// signed errors before this update in original replay order.
    ///
    /// # Errors
    ///
    /// Checks batch compatibility, learning rate and sampling weights.
    pub fn weighted_prepared(
        self,
        batch: &PreparedBatch,
        weights: &[f64],
    ) -> Result<WeightedUpdate, Error> {
        let mut errors = Vec::new();
        let feedback = Feedback::new(batch.rows(), weights, &mut errors)?;
        let update = self.retained(batch, feedback)?;
        Ok(WeightedUpdate { update, errors })
    }

    /// Train from successor decisions using [`Dqn::update_with_rule`].
    ///
    /// # Errors
    ///
    /// Checks the same inputs plus the learning rate.
    pub fn bootstrap<S: AsRef<[f32]>, I>(
        self,
        rows: &[&Row<S, I>],
        rule: impl DecisionRule<Discrete<S, usize>, usize>,
    ) -> Result<Update, Error> {
        self.optimize(rows, rule, Feedback::default())
    }

    /// Train on complete targets as in [`Dqn::update_returns`].
    ///
    /// # Errors
    ///
    /// Checks the same inputs plus the learning rate.
    pub fn returns<S: AsRef<[f32]>, I>(
        self,
        rows: &[&Row<S, I>],
        targets: &[f64],
    ) -> Result<Update, Error> {
        self.regress(rows, targets, Feedback::default())
    }

    /// Train from successor decisions as in [`Dqn::update_weighted_with_rule`].
    ///
    /// # Errors
    ///
    /// Checks the same inputs plus the learning rate.
    pub fn weighted_bootstrap<S: AsRef<[f32]>, I>(
        self,
        rows: &[&Row<S, I>],
        weights: &[f64],
        rule: impl DecisionRule<Discrete<S, usize>, usize>,
    ) -> Result<WeightedUpdate, Error> {
        let mut errors = Vec::new();
        let feedback = Feedback::new(rows.len(), weights, &mut errors)?;
        let update = self.optimize(rows, rule, feedback)?;
        Ok(WeightedUpdate { update, errors })
    }

    /// Train on complete targets as in [`Dqn::update_weighted_returns`].
    ///
    /// # Errors
    ///
    /// Checks the same inputs plus the learning rate.
    pub fn weighted_returns<S: AsRef<[f32]>, I>(
        self,
        rows: &[&Row<S, I>],
        targets: &[f64],
        weights: &[f64],
    ) -> Result<WeightedUpdate, Error> {
        let mut errors = Vec::new();
        let feedback = Feedback::new(rows.len(), weights, &mut errors)?;
        let update = self.regress(rows, targets, feedback)?;
        Ok(WeightedUpdate { update, errors })
    }
}
