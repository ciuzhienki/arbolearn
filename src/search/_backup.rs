//! Backing up results: evaluations from drivers and immediate results from routing.

use super::_store::{Kind, NONE};
use super::{BatchError, Error, Evaluation, Proof, Reply, Search, Source, StopReason, Token};
use crate::game::{Game, Utility};
use crate::search::Environment;

mod _mean;
#[cfg(test)]
mod _packet_tests;
pub(super) use crate::alloc::Residuals;
pub(super) use _mean::within_inputs;

struct Checked {
    leaf: u32,
    chance: bool,
}

impl<G: Game> Search<G> {
    /// Backs up the result of one request.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidActions`] reports a root action list that differs from the legal moves. The order may differ. Below the root the evaluator supplies the legal list to avoid repeating move generation.
    ///
    /// Returns [`Error::StaleToken`] for a token of an earlier generation, [`Error::UnknownToken`] for one that names no request in flight, [`Error::PriorCount`] when the actions and the priors differ in number, are empty, or differ in number from the edges that the node already has, [`Error::NonFinitePrior`] for a non-finite prior, and [`Error::NonFiniteValue`] for a non-finite utility. Errors leave the search unchanged. A chance node, which the evaluator sees only under [`super::Config::afterstates`], reads the value alone and ignores the actions and priors, since its outcomes and their probabilities come from the game.
    pub fn resolve(
        &mut self,
        token: Token,
        evaluation: Evaluation<'_, G::Action, G::Utility>,
    ) -> Result<(), Error> {
        self.resolve_rules(token, evaluation, None, false)
    }

    /// Validates a batch before backing up any of its replies, in slice order.
    ///
    /// Pair each evaluation with its own token. Replies can arrive out of request order and may cover just part of the outstanding work. An empty batch does nothing. Use [`Self::resolve_exact`] separately for proofs.
    ///
    /// # Errors
    ///
    /// The first invalid row returns [`BatchError`] with the zero-based index and the error of [`Self::resolve`]. A repeated token returns [`Error::UnknownToken`]. On error, every request open before the call stays open and the search is unchanged.
    pub fn resolve_batch(
        &mut self,
        replies: &[Reply<Evaluation<'_, G::Action, G::Utility>>],
    ) -> Result<(), BatchError> {
        if let &[(token, result)] = replies {
            return self
                .resolve(token, result)
                .map_err(|error| BatchError { index: 0, error });
        }
        let ready = self.check_batch(replies, |_, leaf, value| {
            self.check_rules(leaf, *value, None)
        })?;
        let together = self.combine_root(ready.len());
        for (&(token, result), checked) in replies.iter().zip(ready) {
            self.install_rules(token, result, None, checked, together);
        }
        if together {
            self.finish_batch();
        }
        Ok(())
    }

    /// Records a solver's exact value and proof. As with [`Self::resolve`], supply the actions and priors at a decision, even if the solver knows the best move. A later search may exclude that move. A proof and its length survive resets and moves.
    ///
    /// Only use this for values valid on every path to the state. The search trusts the solver to prove optimality and the value for every player.
    ///
    /// # Errors
    ///
    /// In addition to the errors of [`Self::resolve`], returns [`Error::InvalidProof`] without active bounds, for a value inconsistent with the declared range or constant sum, or for an invalid action, length, or variance in the proof. Rejection leaves the request open.
    pub fn resolve_exact(
        &mut self,
        token: Token,
        evaluation: Evaluation<'_, G::Action, G::Utility>,
        proof: &Proof<G::Action>,
    ) -> Result<(), Error> {
        self.resolve_rules(token, evaluation, Some(proof), false)
    }

    pub(crate) fn resolve_rules(
        &mut self,
        token: Token,
        evaluation: Evaluation<'_, G::Action, G::Utility>,
        proof: Option<&Proof<G::Action>>,
        together: bool,
    ) -> Result<(), Error> {
        let checked = self.check_rules(self.requested_leaf(token)?, evaluation, proof)?;
        self.install_rules(token, evaluation, proof, checked, together);
        Ok(())
    }

    fn check_rules(
        &self,
        leaf: u32,
        evaluation: Evaluation<'_, G::Action, G::Utility>,
        proof: Option<&Proof<G::Action>>,
    ) -> Result<Checked, Error> {
        let Some(node) = self.store.node(leaf).filter(|n| n.kind == Kind::Awaiting) else {
            return Err(Error::UnknownToken);
        };
        // A node created by routing has no edges until its evaluation lists them; the root of `new` has them already. A chance node has its outcomes from the game and reads only the value.
        let edges = node.len as usize;
        let chance = node.chance;
        if !chance
            && (evaluation.actions.len() != evaluation.priors.len()
                || evaluation.actions.is_empty()
                || (edges != 0 && edges != evaluation.actions.len()))
        {
            return Err(Error::PriorCount);
        }
        if !chance && !evaluation.priors.iter().all(|p| p.is_finite()) {
            return Err(Error::NonFinitePrior);
        }
        if !crate::root::finite(evaluation.value) {
            return Err(Error::NonFiniteValue);
        }
        if !chance && leaf == self.root {
            let mut generated = Vec::new();
            let legal = if edges == 0 {
                // Advancing into a cancelled request can leave an awaiting root without a static slice.
                self.root_state.legal_actions(&mut generated);
                generated.as_slice()
            } else {
                self.store
                    .actions
                    .get(self.store.edge_range(leaf))
                    .unwrap_or_default()
            };
            if !self.same_actions(legal, evaluation.actions) {
                return Err(Error::InvalidActions);
            }
        }
        if let Some(proof) = proof
            && !self.store.valid_proof(leaf, &evaluation, proof)
        {
            return Err(Error::InvalidProof);
        }
        Ok(Checked { leaf, chance })
    }

    fn install_rules(
        &mut self,
        token: Token,
        evaluation: Evaluation<'_, G::Action, G::Utility>,
        proof: Option<&Proof<G::Action>>,
        Checked { leaf, chance }: Checked,
        together: bool,
    ) {
        if chance {
            self.store.evaluate_chance(leaf, evaluation.value);
        } else {
            self.store.evaluate(
                leaf,
                evaluation.value,
                evaluation.actions,
                evaluation.priors,
            );
        }
        if let Some(proof) = proof {
            self.store.certify(leaf, proof);
        }
        self.complete(token, leaf, together);
    }
}

impl<G: Environment> Search<G> {
    /// Backs up a validated result once the node and its incoming reward are known.
    pub(super) fn complete(&mut self, token: Token, leaf: u32, together: bool) {
        let path = self.close_path(token.index);
        if let Some(n) = self.store.node_mut(leaf) {
            n.visited = true;
            // Terminal utility ends a line in either environment. Only decision and afterstate estimates contribute to the scale, including when a reset replays them from the cache.
            if (n.kind != Kind::Terminal || n.bootstrap) && !n.certified {
                let value = n.eval;
                self.record_noise(&path.steps, value);
            }
        }
        if leaf == self.root {
            // The Gumbel draws belong to the root, even for a budget that its evaluation already spends.
            let len = self.store.node(leaf).map_or(0, |n| n.len) as usize;
            self.root_new.resize(len, 0);
            // Reordering a fully legal set preserves its empty mask. New or restricted action sets need a fresh mask in sorted order.
            if self.root_mask.len() != len || self.root_support != len {
                self.mark_root();
            }
            if self
                .store
                .node(leaf)
                .is_some_and(|n| n.kind == Kind::Terminal)
            {
                self.finished = Some(StopReason::TerminalRoot);
            } else {
                self.prepare_root();
            }
        } else {
            self.backup_result(&path.steps, 1, together);
            self.in_flight = self.in_flight.saturating_sub(1);
        }
        self.recycle_path(token.index, path);
        if !together {
            self.check_budget();
        }
    }

    /// An unshared root has no incoming edge. Descendants cannot read its intermediate values, and without proofs there is no first certificate to preserve.
    pub(crate) fn combine_root(&self, count: usize) -> bool {
        #[cfg(test)]
        if self.probe == super::_experiments::Probe::Packet {
            return false;
        }
        count > 1
            && !self.store.bounded()
            && self.store.node(self.root).is_some_and(|root| !root.shared)
    }

    pub(crate) fn finish_batch(&mut self) {
        self.refresh::<true>(self.root, 0);
        self.check_budget();
    }

    fn record_noise(&mut self, steps: &[(u32, u32)], value: G::Utility) {
        // The difference from the evaluation of the nearest decision node above, for its player, measures the noise of the evaluator; chance nodes are passed over, since their player means nothing and most have no evaluation of their own.
        // With rewards the evaluation is seen from that node through the rewards and discounts of the edges between them.
        if let Some(k) = steps
            .iter()
            .rposition(|&(n, _)| self.store.node(n).is_some_and(|n| !n.chance))
            && let Some(&(above, _)) = steps.get(k)
            && let Some(above) = self.store.node(above)
        {
            let mut seen = value;
            if G::PAID {
                for &(n, e) in steps.get(k..).unwrap_or(&[]).iter().rev() {
                    if let Some(i) = self.store.stat(n, e) {
                        seen = self.store.through(i, seen);
                    }
                }
            }
            self.noise
                .observe(seen.of(above.player), above.eval.of(above.player));
        }
    }

    /// Backs up the immediate results queued during routing.
    pub(super) fn apply_immediate(&mut self) {
        let count = std::mem::take(&mut self.buffers.immediate_len);
        if count == 0 {
            return;
        }
        let together = self.combine_root(count);
        let queued = std::mem::take(&mut self.buffers.immediate);
        for result in queued.iter().take(count) {
            match result.source {
                Source::Child => {}
                Source::PathTerminal(u) => {
                    if let Some(&(node, edge)) = result.steps.last() {
                        self.store.add_path_results(node, edge, result.count, u);
                    }
                }
                Source::Cached(leaf) => {
                    if let Some(node) = self.store.node(leaf) {
                        self.record_noise(&result.steps, node.eval);
                    }
                }
            }
            self.backup_result(&result.steps, result.count, together);
            self.in_flight = self.in_flight.saturating_sub(result.count);
        }
        self.buffers.immediate = queued;
        if together {
            self.refresh::<true>(self.root, 0);
        }
    }

    fn backup_result(&mut self, steps: &[(u32, u32)], count: u32, together: bool) {
        if together && let Some((&(root, edge), tail)) = steps.split_first() {
            debug_assert_eq!(root, self.root);
            self.backup(tail, count);
            self.complete_edge(root, edge, count);
        } else {
            self.backup(steps, count);
        }
    }

    /// Moves `count` visits from in flight to completed on every edge of the path, from the leaf up, and recomputes each node on it from the current values of all its visited children.
    ///
    /// The sum visits every edge with completed visits. Refreshing the path edge and every child that can change through another parent or a proof keeps the cache current on a graph. See `docs/design/details/routing.md` for the comparison with refreshing at powers of two.
    fn backup(&mut self, steps: &[(u32, u32)], count: u32) {
        for &(node, edge) in steps.iter().rev() {
            if let Some(i) = self.complete_edge(node, edge, count) {
                self.refresh::<false>(node, i);
            }
        }
    }

    #[inline]
    fn complete_edge(&mut self, node: u32, edge: u32, count: u32) -> Option<usize> {
        let i = self.store.stat(node, edge)?;
        let s = &mut self.store.stats;
        if let (Some(visits), Some(flight)) = (s.visits.get_mut(i), s.flight.get_mut(i)) {
            *visits += u64::from(count);
            *flight = flight.saturating_sub(u64::from(count));
        }
        if let Some(n) = self.store.node_mut(node) {
            n.count += u64::from(count);
        }
        Some(i)
    }

    /// Recomputes the mean of a node from its evaluation and the current values of all its visited edges, and caches the value of each edge; a chance node weights them by the probabilities of their outcomes instead of their visits.
    ///
    /// The value of an edge mixes its child, over the visits that reached the child, with the path-dependent terminals that the edge reached on other paths: `(N_child * V(child) + S_path) / N`.
    fn refresh<const ALL: bool>(&mut self, node: u32, changed: usize) {
        // Chance nodes take their own loop, so that the loop of decision nodes, the hot one at a wide root, keeps no branch for them.
        if self.is_chance(node) {
            self.refresh_chance(node);
            return;
        }
        // Without proofs or path outcomes the edge depends only on its child and any reward. Refresh only the changed values, preserving the exact slot order of the sum.
        let plain = self.store.bounds.is_empty()
            && self.store.path.is_empty()
            && !(G::PAID && self.store.enclose);
        #[cfg(test)]
        let plain = plain && self.probe != super::_experiments::Probe::Packet;
        if plain && let Some(sum) = self.plain_sum::<ALL>(node, changed) {
            self.save_decision_mean(node, sum);
            if self.store.variance {
                self.refresh_spread(node);
            }
            return;
        }
        let range = self.store.touched(node);
        let mut sum = self
            .store
            .node(node)
            .map_or_else(G::Utility::zero, |n| n.eval);
        let proofs = !self.store.shared_bounds && !self.store.bounds.is_empty();
        for i in range {
            let child = self.store.stats.child.get(i).copied().unwrap_or(NONE);
            let visits = self.store.stats.visits.get(i).copied().unwrap_or(0);
            if visits == 0 {
                continue;
            }
            // Only a shared child can change through a different parent. With proofs, a refresh during routing can also close a sibling without sending it a visit. Keep the original summation order in every case.
            if !ALL
                && i != changed
                && !proofs
                && !self.store.node(child).is_some_and(|n| n.shared)
                && let Some(&q) = self.store.stats.q.get(i)
            {
                debug_assert_eq!(
                    self.edge_value(
                        i,
                        node,
                        self.store.stats.edge.get(i).copied().unwrap_or(NONE),
                        visits,
                        child
                    ),
                    Some(q)
                );
                sum = sum.plus_scaled(q, visits as f64);
                continue;
            }
            let edge = self.store.stats.edge.get(i).copied().unwrap_or(NONE);
            let Some(value) = self.edge_value(i, node, edge, visits, child) else {
                continue;
            };
            if let Some(q) = self.store.stats.q.get_mut(i) {
                *q = value;
            }
            sum = sum.plus_scaled(value, visits as f64);
        }
        self.save_decision_mean(node, sum);
        if self.store.distinct_bounds() {
            self.refresh_bounds(node);
        }
        if self.store.variance {
            self.refresh_spread(node);
        }
    }

    #[inline]
    fn plain_sum<const ALL: bool>(&mut self, node: u32, changed: usize) -> Option<G::Utility> {
        let mut sum = self.store.node(node)?.eval;
        let range = self.store.touched(node);
        let stats = &mut self.store.stats;
        let visits = stats.visits.get(range.clone())?;
        let children = stats.child.get(range.clone())?;
        let values = stats.q.get_mut(range.clone())?;
        for (i, ((&n, &id), q)) in range.zip(visits.iter().zip(children).zip(values)) {
            if n == 0 {
                continue;
            }
            let child = self.store.nodes.get(id as usize)?;
            let through = || {
                if G::PAID {
                    let &(reward, discount) = stats.reward.get(i)?;
                    Some(crate::utility::Backup { reward, discount }.apply(child.mean))
                } else {
                    Some(child.mean)
                }
            };
            if ALL || i == changed || child.shared {
                *q = through()?;
            }
            debug_assert_eq!(Some(*q), through());
            sum = sum.plus_scaled(*q, n as f64);
        }
        Some(sum)
    }

    /// The value of the edge with statistics index `i` and completed visits: `(N_child * V(child) + S_path) / N`, moved by the reward and scaled by the discount of the edge when edges carry them, or `None` when neither its child nor a path-dependent terminal has a result.
    #[inline]
    pub(super) fn edge_value(
        &self,
        i: usize,
        node: u32,
        edge: u32,
        visits: u64,
        child: u32,
    ) -> Option<G::Utility> {
        let Some(path) = self.store.path_results(node, edge) else {
            // Without path results the visit counts cancel. Keep identical terminal values exact.
            return (visits > 0 && child != NONE)
                .then(|| self.store.through(i, self.store.value(child)));
        };
        let through_child = visits.saturating_sub(path.count);
        let after = if through_child > 0 && child != NONE {
            path.with_child(through_child, self.store.value(child))
        } else {
            path.mean()
        };
        Some(self.store.through(i, after))
    }
}
