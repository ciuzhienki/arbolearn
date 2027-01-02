//! One synchronous policy improvement round on a fixed decision graph.

use super::{Error, FiniteModel};
use crate::rl::control::EpsilonGreedy;
use crate::root::TrainingTargets;

impl FiniteModel {
    /// Teach the next search from one target per live MDP state, in any order.
    /// Group repeated proposals by action, then mix the resulting policy with a uniform draw over all legal actions using `exploration.epsilon()`.
    /// Use [`EpsilonGreedy::GREEDY`] to copy the target policy exactly. Positive exploration can restore support for actions missing from the last search.
    ///
    /// Keep the supplied **target** value as the critic, even with exploration.
    /// Recompute chance baselines as in [`Self::update_values`]. Omit terminal states or give each one an empty policy. Its value can be absent or any finite placeholder.
    /// Rewards, discounts, masks, and chance probabilities stay fixed.
    ///
    /// ```
    /// use arbolearn::rl::{control::EpsilonGreedy, mdp::{Branch, Mdp}, planning::FiniteModel};
    /// use arbolearn::root::TrainingTargets;
    /// let mdp = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 1, 2.)], vec![Branch::new(1., 1, 0.)]],
    ///     vec![vec![], vec![]],
    /// ])?;
    /// let mut graph = FiniteModel::new(&mdp, 1., None)?;
    /// let teacher = TrainingTargets { policy: vec![(0, 1.)], value: Some(2.) };
    /// graph.update_targets([(0, &teacher)], EpsilonGreedy::new(0.1)?)?;
    /// assert_eq!(graph.nodes()[0].edges[1].prior, 0.05);
    /// assert_eq!(graph.nodes()[0].value, 2.);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects duplicate, missing or unknown states, invalid policies, positive mass on an unavailable action, absent or non-finite decision values and overflowing chance expectations. No predictions change on error.
    pub fn update_targets<'a>(
        &mut self,
        targets: impl IntoIterator<Item = (usize, &'a TrainingTargets<usize>)>,
        exploration: EpsilonGreedy,
    ) -> Result<(), Error> {
        let mut rows = vec![None; self.states];
        for (state, target) in targets {
            let row = rows.get_mut(state).ok_or(Error::State(state))?;
            if row.replace(target).is_some() {
                return Err(Error::State(state));
            }
        }
        let mut values = Vec::with_capacity(self.states);
        let mut priors = Vec::new();
        let epsilon = exploration.epsilon();
        for (state, (node, target)) in self.nodes.iter().zip(rows).enumerate() {
            let error = Error::State(state);
            if node.edges.is_empty() {
                if target.is_some_and(|t| {
                    !t.policy.is_empty() || t.value.is_some_and(|v| !v.is_finite())
                }) {
                    return Err(error);
                }
                values.push(0.);
                continue;
            }
            let target = target.ok_or(error)?;
            values.push(target.value.filter(|v| v.is_finite()).ok_or(error)?);
            let offset = priors.len();
            priors.resize(offset + node.edges.len(), 0.);
            let (_, row) = priors.split_at_mut(offset);
            target
                .write_policy(row, |_, action| {
                    node.edges.binary_search_by_key(action, |e| e.action).ok()
                })
                .map_err(|_| error)?;
            if epsilon > 0. {
                let uniform = exploration.uniform_mass(row.len()).map_err(|_| error)?;
                for p in row {
                    *p = (1. - epsilon) * *p + uniform;
                }
            }
        }
        // `update_values` validates every afterstate before committing. The remaining writes follow exactly the legal order staged above.
        self.update_values(&values)?;
        for (edge, p) in self
            .nodes
            .iter_mut()
            .take(self.states)
            .flat_map(|n| &mut n.edges)
            .zip(priors)
        {
            edge.prior = p;
        }
        Ok(())
    }
}
