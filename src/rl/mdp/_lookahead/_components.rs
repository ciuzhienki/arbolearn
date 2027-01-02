//! Group mutually dependent states before evaluating full decision backups.

use super::{DecisionRule, Error, Lookahead, Mdp, Rule, Sweep, ValuePolicy, View};

/// A result of [`Mdp::topological_iteration`]. Every state uses the same decision rule, including the final one-step readout.
#[derive(Clone, Debug)]
pub struct TopologicalIteration<R = Rule> {
    pub policy: ValuePolicy<Lookahead, R>,
    /// Number of strongly connected components among live states.
    pub components: usize,
    /// Number of states in the largest component.
    pub largest: usize,
    /// Maximum number of accepted sweeps in any one component.
    pub sweeps: usize,
    /// Individual state assignments, including unchanged members of a sweep.
    pub updates: usize,
    /// Live state targets evaluated, including checks on cyclic components.
    pub backups: usize,
    /// Maximum absolute change one full sweep would make at the returned continuation.
    pub residual: f64,
}

impl Mdp {
    /// Solve strongly connected components in dependency order. Use the same one-visit action scores and full chance backup as [`Self::iterate`].
    /// A state outside a cycle costs one backup. Inside a cycle, apply synchronous sweeps until the residual is at most `tolerance` or
    /// `limit` sweeps have been accepted in that component. Later components use these final estimates even if a cycle reaches the limit.
    ///
    /// All legal actions contribute dependencies. Ignore terminal successors and zero-discount edges. Finding components costs linear time in the model size and one extra index per dependent pair, plus linear scratch in the state count. Traversal uses no recursion. If the entire live graph is one cycle, [`Self::iterate`] avoids the graph analysis.
    ///
    /// Check the returned global residual. The convergence and contraction caveats for [`Self::iterate`] apply to the same decision rule.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// use arbolearn::root::Rule;
    /// let model = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 1, 2.)]],
    ///     vec![vec![Branch::new(1., 1, 1.)]],
    /// ])?;
    /// let result = model.topological_iteration(0.5, 1e-10, 64, Rule::GREEDY, None)?;
    /// assert_eq!(result.components, 2);
    /// assert_eq!(result.largest, 1);
    /// assert!(result.residual <= 1e-10);
    /// assert!((result.policy.source.continuation()[0] - 3.).abs() < 2e-10);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As in [`Self::prioritized_sweeping`]. `leaf` supplies the starting estimates for cycles. Its terminal entries are ignored.
    pub fn topological_iteration<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
        rule: R,
        leaf: Option<&[f64]>,
    ) -> Result<TopologicalIteration<R>, Error> {
        arbolearn_mdp::kernel::validate_iteration(gamma, tolerance, limit)?;
        let mut values = self.start_values(leaf)?;
        let mut sweep = Sweep::new(self, rule)?;
        let mut seen = vec![false; self.states()];
        let mut group = Vec::new();
        let mut next = Vec::new();
        let mut components = 0;
        let mut largest = 0;
        let mut sweeps = 0;
        let mut backups = 0_usize;
        let mut updates = 0_usize;
        let mut residual = 0_f64;
        // Kosaraju on the transposed graph visits sinks of the original graph first. No later component can affect an earlier target.
        for state in self.finish_order(gamma).into_iter().rev() {
            if std::mem::replace(seen.get_mut(state).ok_or(Error::Shape)?, true) {
                continue;
            }
            let cyclic = self.component(gamma, state, &mut group, &mut seen);
            components += 1;
            largest = largest.max(group.len());
            if !cyclic {
                let target = sweep.backup(state, &values, gamma)?;
                *values.get_mut(state).ok_or(Error::Shape)? = target;
                backups = backups.saturating_add(1);
                updates = updates.saturating_add(1);
                sweeps = sweeps.max(1);
                continue;
            }
            let mut accepted = 0;
            loop {
                next.clear();
                let mut change = 0_f64;
                for &member in &group {
                    let new = sweep.backup(member, &values, gamma)?;
                    let old = values.get(member).ok_or(Error::Shape)?;
                    change = change.max((new - old).abs());
                    next.push(new);
                }
                backups = backups.saturating_add(group.len());
                if change <= tolerance || accepted == limit {
                    residual = residual.max(change);
                    sweeps = sweeps.max(accepted);
                    break;
                }
                for (&member, &new) in group.iter().zip(&next) {
                    *values.get_mut(member).ok_or(Error::Shape)? = new;
                }
                updates = updates.saturating_add(group.len());
                accepted += 1;
            }
        }
        Ok(TopologicalIteration {
            policy: self.policy(gamma, sweep.readout, values),
            components,
            largest,
            sweeps,
            updates,
            backups,
            residual,
        })
    }

    // All slot and state indices come from a validated Mdp. Only visit row.legal since a restricted policy may share a larger action array.
    #[allow(clippy::indexing_slicing)]
    fn dependencies(&self, state: usize, gamma: f64) -> impl Iterator<Item = usize> + '_ {
        let row = &self.table.rows()[state];
        row.legal()
            .iter()
            .filter_map(|&a| row.outcomes(a))
            .flatten()
            .filter_map(move |b| {
                (gamma * b.discount != 0. && !self.table.rows()[b.next].legal().is_empty())
                    .then_some(b.next)
            })
    }

    #[allow(clippy::indexing_slicing)]
    pub(super) fn predecessors(&self, gamma: f64) -> Vec<Vec<usize>> {
        let mut incoming = vec![Vec::new(); self.states()];
        for state in 0..self.states() {
            for next in self.dependencies(state, gamma) {
                let parents = &mut incoming[next];
                // Group by parent, including repeated actions and outcomes.
                if parents.last() != Some(&state) {
                    parents.push(state);
                }
            }
        }
        incoming
    }

    #[allow(clippy::indexing_slicing)]
    fn finish_order(&self, gamma: f64) -> Vec<usize> {
        let graph = self.predecessors(gamma);
        let mut marked = vec![false; self.states()];
        let mut stack = Vec::new();
        let mut finished = Vec::with_capacity(self.states());
        for (state, row) in self.table.rows().iter().enumerate() {
            if row.legal().is_empty() || std::mem::replace(&mut marked[state], true) {
                continue;
            }
            stack.push((state, graph[state].iter()));
            while let Some((node, parents)) = stack.last_mut() {
                if let Some(&parent) = parents.next() {
                    if !std::mem::replace(&mut marked[parent], true) {
                        stack.push((parent, graph[parent].iter()));
                    }
                } else {
                    finished.push(*node);
                    stack.pop();
                }
            }
        }
        finished
    }

    #[allow(clippy::indexing_slicing)]
    fn component(
        &self,
        gamma: f64,
        state: usize,
        group: &mut Vec<usize>,
        seen: &mut [bool],
    ) -> bool {
        group.clear();
        group.push(state);
        let mut cyclic = false;
        let mut i = 0;
        while i < group.len() {
            let s = group[i];
            for next in self.dependencies(s, gamma) {
                cyclic |= next == state;
                if !std::mem::replace(&mut seen[next], true) {
                    group.push(next);
                }
            }
            i += 1;
        }
        cyclic
    }
}
