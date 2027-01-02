//! Preserve state indices and any regularization when freezing policy outputs.

use super::{
    ActionQuery, Cow, Error, FrozenPolicy, Observation, PolicyEstimate, PolicyEvaluator, Row,
    Selection, Utility, root,
};
use crate::rl::PolicyBatch;

impl<U: Utility> FrozenPolicy<'static, U> {
    /// Keep the regularization in a [`ValuePolicy`](super::super::ValuePolicy)
    /// prediction or any other priced batch. The supplied values already
    /// include the charges. No additional subtraction is needed at a bootstrap.
    ///
    /// # Errors
    ///
    /// As for [`Self::from_targets`] followed by [`Self::with_costs`].
    pub fn from_batch(
        actions: usize,
        batch: PolicyBatch<root::TrainingTargets<usize, U>>,
    ) -> Result<Self, Error> {
        let (targets, mut costs) = batch.into_parts();
        let policy = Self::from_targets(actions, &targets)?;
        if costs.is_empty() {
            return Ok(policy);
        }
        costs.resize(targets.len(), root::PolicyCost::default());
        policy.with_costs(costs)
    }

    /// Keep the original state IDs, even when a terminal or an unused
    /// index occurs between live states. Each `Some` contains probabilities
    /// in column order and the corresponding baseline. A `None` leaves
    /// that state unavailable for decisions and estimates.
    ///
    /// # Errors
    ///
    /// Requires a nonempty table, positive width and, for every supplied
    /// row, the correct width, a valid distribution and a finite payoff.
    pub fn from_states<P: AsRef<[f64]>>(
        actions: usize,
        states: impl IntoIterator<Item = Option<(P, U)>>,
    ) -> Result<Self, Error> {
        if actions == 0 {
            return Err(Error::WrongValueCount);
        }
        let states = states.into_iter();
        let n = states.size_hint().0;
        let mut rows = Vec::new();
        let mut policy = Vec::new();
        rows.try_reserve(n).map_err(|_| Error::WrongValueCount)?;
        policy
            .try_reserve(n.checked_mul(actions).ok_or(Error::WrongValueCount)?)
            .map_err(|_| Error::WrongValueCount)?;
        for state in states {
            if let Some((p, value)) = state {
                let pi = p.as_ref();
                if pi.len() != actions {
                    return Err(Error::WrongValueCount);
                }
                root::decision_mass(pi.iter().copied()).map_err(|_| Error::InvalidProbability)?;
                rows.push(Some(Row::new(pi, value)?));
                policy.extend_from_slice(pi);
            } else {
                rows.push(None);
                let end = policy
                    .len()
                    .checked_add(actions)
                    .ok_or(Error::WrongValueCount)?;
                policy
                    .try_reserve(actions)
                    .map_err(|_| Error::WrongValueCount)?;
                policy.resize(end, 0.);
            }
        }
        if rows.is_empty() {
            return Err(Error::WrongValueCount);
        }
        Ok(Self {
            actions,
            probabilities: Cow::Owned(policy),
            eligible: None,
            rows,
            costs: Cow::Borrowed(&[]),
            selection: Selection::Sample,
        })
    }
}

// A policy-only borrow never needs mutable access to the original
// snapshot or the Q values belonging to a FrozenActions instance.
impl<U: Utility> PolicyEvaluator<Observation, usize, PolicyEstimate<U>> for &FrozenPolicy<'_, U> {
    type Error = Error;

    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<Vec<PolicyEstimate<U>>, Error> {
        queries.iter().map(|q| self.estimate(q)).collect()
    }

    fn evaluate_policy_costs(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<PolicyBatch<PolicyEstimate<U>>, Error> {
        let estimates = self.evaluate_policy(queries)?;
        Ok(self.costs_for(queries, estimates))
    }
}
