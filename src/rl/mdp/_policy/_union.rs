//! Keep every proposal while preserving the original transition law and action indices.

use super::{Error, Mdp};

impl Mdp {
    /// Restrict a model to the union of the moves recommended by complete deterministic policies. For example, retain both the low-budget and high-budget move at every decision. Terminal states and action indices stay the same. The result shares all outcomes with this model and starts with a fresh simulator cursor.
    ///
    /// Use [`Self::countdown`] on the result with [`crate::root::Rule::GREEDY`] and zero leaf values. At a fixed horizon, following those layers in reverse order is at least as good in expectation as any supplied policy on this model, up to rounding. Each layer can still choose any of their actions. This requires exact expectations throughout the restricted tree. An approximate search or a mismatch with the real environment can lose that guarantee.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// use arbolearn::root::Rule;
    /// let task = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 2, 1.)], vec![Branch::new(1., 2, 9.)], vec![Branch::new(1., 1, 0.)]],
    ///     vec![vec![Branch::new(1., 2, 4.)], vec![], vec![Branch::new(1., 2, 0.)]],
    ///     vec![vec![], vec![], vec![]],
    /// ])?;
    /// let a = [Some(0), Some(0), None];
    /// let b = [Some(2), Some(2), None];
    /// let kept = task.policy_union(&[a, b])?;
    /// assert_eq!(kept.legal(0), Some([0, 2].as_slice()));
    /// // Take action 2 now and action 0 at the successor. Slot 1 was never proposed.
    /// let layers = kept.countdown(1., 2, Rule::GREEDY, None)?;
    /// assert_eq!(layers[1].source.at(0)?.values, [(0, 1.), (2, 4.)]);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires at least one policy. Checks the shape and legality of every recommendation as in [`Self::evaluate_policy`], including states unreachable from the start.
    pub fn policy_union(&self, policies: &[impl AsRef<[Option<usize>]>]) -> Result<Self, Error> {
        self.table.policy_union(policies).map(Self::from)
    }

    /// As [`Self::policy_union`], retaining every action with positive probability in any input policy. Supply distributions as for [`Self::evaluate_mixture`]. No minimum probability threshold is applied.
    ///
    /// Exact greedy countdown on this model can choose each of the proposed actions at every remaining depth. Their maximum expected return is at least their weighted average, so the same bound holds for each input mixture.
    ///
    /// # Errors
    ///
    /// Requires at least one complete policy. Validates each input as in [`Self::evaluate_mixture`].
    pub fn mixture_union<R: AsRef<[f64]>>(
        &self,
        policies: &[impl AsRef<[R]>],
    ) -> Result<Self, Error> {
        if policies.is_empty() || policies.iter().any(|p| p.as_ref().len() != self.states()) {
            return Err(Error::Shape);
        }
        self.table
            .restrict(|state, allowed| {
                for policy in policies {
                    let row = policy.as_ref().get(state).ok_or(Error::Shape)?;
                    self.visit_distribution(state, row.as_ref(), |a, _, _| {
                        allowed.push(a);
                        Ok(())
                    })?;
                }
                Ok(())
            })
            .map(Self::from)
    }
}

#[cfg(test)]
mod _tests;
