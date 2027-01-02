//! Allocate one update at a time to the largest outstanding Bellman residual.

use super::{DecisionRule, Error, Lookahead, Mdp, Rule, Sweep, ValuePolicy, View};
use crate::root::Tournament;

/// Result of [`Mdp::prioritized_sweeping`]. The policy takes one further decision with the returned continuation.
#[derive(Clone, Debug)]
pub struct PrioritizedIteration<R = Rule> {
    pub policy: ValuePolicy<Lookahead, R>,
    /// Number of individual state values changed.
    pub updates: usize,
    /// Live state targets evaluated, including initialization and predecessor refreshes.
    pub backups: usize,
    /// Maximum absolute change a full sweep would make at the returned values.
    pub residual: f64,
}

impl Mdp {
    /// Apply the full one-visit rule of [`Self::iterate`] at the state with the largest absolute Bellman residual, preferring the lower state index on ties. Start from `leaf`, or zero. Stop at `tolerance` or after `limit` state updates. Check the residual even at the limit.
    ///
    /// The result of a partial run generally differs from a fixed-depth search. The contraction bound and convergence caveats of [`Self::iterate`] concern the same backup. No discount is required for a finite chain.
    ///
    /// Evaluate each live state once, then refresh the target of each direct predecessor of a changed state, including itself for a self-loop.
    /// Every refresh integrates all legal outcomes in the original order.
    /// Duplicate successors need one refresh. Zero-discount links need none.
    /// The priority index costs `O(states)` space and `O(log states)` per changed score. Reverse links cost one index per dependent state pair.
    /// Dense models may favor [`Self::iterate`]. [`PrioritizedIteration::backups`] measures the extra target evaluations too.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// use arbolearn::root::Rule;
    /// let model = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 1, 0.)]],
    ///     vec![vec![Branch::new(1., 2, 1.)]],
    ///     vec![vec![]],
    /// ])?;
    /// let one = model.prioritized_sweeping(0.8, 0., 1, Rule::GREEDY, None)?;
    /// assert_eq!(one.residual, 0.8);
    /// let leaf = one.policy.source.continuation();
    /// let two = model.prioritized_sweeping(0.8, 0., 1, Rule::GREEDY, Some(leaf))?;
    /// assert_eq!(two.policy.source.continuation(), &[0.8, 1., 0.]);
    /// assert_eq!(two.residual, 0.);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks limits, rules, and targets as in [`Self::iterate`]. A supplied vector needs one entry per state. Only live entries must be finite.
    pub fn prioritized_sweeping<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
        rule: R,
        leaf: Option<&[f64]>,
    ) -> Result<PrioritizedIteration<R>, Error> {
        arbolearn_mdp::kernel::validate_iteration(gamma, tolerance, limit)?;
        let mut values = self.start_values(leaf)?;
        let mut sweep = Sweep::new(self, rule)?;
        let incoming = self.predecessors(gamma);
        let mut targets = vec![0.; self.states()];
        let mut backups = 0_usize;
        for (state, (row, target)) in self.table.rows().iter().zip(&mut targets).enumerate() {
            if row.legal().is_empty() {
                continue;
            }
            *target = sweep.backup(state, &values, gamma)?;
            backups += 1;
        }

        let mut index = Tournament::default();
        index.reset(
            targets
                .iter()
                .zip(&values)
                .map(|(new, old)| Some((new - old).abs())),
        );
        let mut updates = 0;
        loop {
            let state = index.winner().ok_or(Error::Shape)?;
            let value = values.get_mut(state).ok_or(Error::Shape)?;
            let &target = targets.get(state).ok_or(Error::Shape)?;
            let residual = (target - *value).abs();
            if updates == limit || residual <= tolerance {
                return Ok(PrioritizedIteration {
                    policy: self.policy(gamma, sweep.readout, values),
                    updates,
                    backups,
                    residual,
                });
            }
            *value = target;
            index.replace(state, Some(0.));
            updates += 1;
            for &parent in incoming.get(state).ok_or(Error::Shape)? {
                let target = sweep.backup(parent, &values, gamma)?;
                *targets.get_mut(parent).ok_or(Error::Shape)? = target;
                let change = target - values.get(parent).ok_or(Error::Shape)?;
                index.replace(parent, Some(change.abs()));
                backups = backups.saturating_add(1);
            }
        }
    }
}
