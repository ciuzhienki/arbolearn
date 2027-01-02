//! Connect DQN snapshots to the same trajectory estimators as tables and search.

use super::{Batch, Dqn, Error, Network, QPolicy, Row, Update};
use arbolearn::rl::control::{DoublePolicy, ValuePolicy};

impl<M: Network> Dqn<M> {
    /// Freeze the current target network for [`arbolearn::rl::returns::reanalyze_returns`]. Both the action distribution and the Q estimates come from this network. For a snapshot of the online network use [`Self::policy`]. Neither snapshot mixes the two networks as Double DQN does.
    pub fn target_policy<R>(&self, exploration: R) -> QPolicy<M, R> {
        QPolicy::snapshot(&self.target, &self.device, exploration)
    }

    /// Use the frozen online network to select branches and the frozen target network to evaluate them. This pair works in replay and at live tree decisions. [`arbolearn::root::Rule::Argmax`] matches the ordinary Double DQN backup, including ties. [`arbolearn::root::Rule::GREEDY`] averages the target values of all actions tied for the highest online score.
    pub fn double_policy<R: Clone>(
        &self,
        rule: R,
    ) -> DoublePolicy<QPolicy<M, R>, QPolicy<M, R>, R> {
        ValuePolicy::new(self.policy(rule.clone()), rule.clone())
            .with_critic(self.target_policy(rule))
    }

    /// Regress the recorded actions onto complete return targets, for example from [`arbolearn::rl::returns::reanalyze_returns`]. Supply one value per row in the same order. The return already includes rewards and discounts. This step reads just the observation and action from each row. It uses the usual Huber loss, Adam state, replicas, and target synchronization schedule.
    ///
    /// # Errors
    ///
    /// Rejects an empty or mismatched batch, malformed observations or actions, or any target or loss outside finite single precision.
    pub fn update_returns<S: AsRef<[f32]>, I>(
        &mut self,
        rows: &[&Row<S, I>],
        targets: &[f64],
    ) -> Result<Update, Error> {
        self.at_rate(self.config.learning_rate)
            .returns(rows, targets)
    }
}

impl<M: Network> super::DqnStep<'_, M> {
    pub(super) fn regress<S: AsRef<[f32]>, I>(
        self,
        rows: &[&Row<S, I>],
        targets: &[f64],
        feedback: super::Feedback<'_>,
    ) -> Result<Update, Error> {
        super::check_rate(self.rate)?;
        if targets.len() != rows.len() {
            return Err(Error::ValueTarget);
        }
        let [inputs, outputs] = self.agent.dimensions();
        self.train(rows.len(), feedback, |range, device| {
            let targets = targets.get(range.clone()).ok_or(Error::Dimensions)?;
            let rows = rows.get(range).ok_or(Error::Dimensions)?;
            Batch::returns(rows, targets, inputs, outputs, device)
        })
    }
}
