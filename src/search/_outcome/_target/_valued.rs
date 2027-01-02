//! Read available action values in stored order, including certified moves.

use super::{Environment, Outcome, PricedTargets, TreeEvaluation, Utility};
use crate::root::{self, Branch, TrainingTargets};
use crate::search::NodeKind;
use crate::utility::Player;

type Valued<A, U> = (Branch<A, U>, f64);

// Keep the selection outside the inner loop. A dense read already has
// labels in order, while a sparse read only sorts the touched slots.
fn sort_touched(touched: usize, width: usize) -> bool {
    let levels = usize::BITS - touched.saturating_sub(1).leading_zeros();
    touched.saturating_mul(levels as usize) < width
}

// Nonempty rows are checked by the policy calculation itself. For an
// empty decision, validate parameters and charges independently of width.
fn require_values<A, U: Utility>(
    rule: root::BranchRule,
    values: &[Branch<A, U>],
) -> Result<(), root::Error> {
    if values.is_empty() {
        rule.check_for::<U>()?;
        return Err(root::Error::NoDecision);
    }
    Ok(())
}

impl<G: Environment> Outcome<'_, G> {
    /// Apply a different rule to valued legal actions. Preserve full visit counts, including visits before the last search. Exclude masked moves and leave out actions without an estimate. This does not perform search-specific completion or pruning. Use [`Self::training_targets`] for the actual improved distribution.
    ///
    /// # Errors
    ///
    /// Requires a decision root, a nonempty selection, and a valid rule.
    /// On a decision root, invalid parameters or incompatible charges
    /// take precedence over an empty selection.
    /// Prior updates use the original prior on valued, unmasked edges.
    /// When the mask removes all positive priors, use the same uniform
    /// fallback as search. A prior with no mass on valued edges is invalid.
    pub fn targets_with(
        &self,
        rule: impl Into<root::BranchRule>,
    ) -> Result<TrainingTargets<G::Action, G::Utility>, root::Error> {
        self.targets_with_cost(rule).map(|r| r.0)
    }

    /// Apply a rule to the original root Q values, returning the KL
    /// charge for a recorded decision. The charge is already included
    /// in the returned value. No child is revalued.
    ///
    /// # Errors
    ///
    /// As [`Self::targets_with`].
    pub fn targets_with_cost(
        &self,
        rule: impl Into<root::BranchRule>,
    ) -> Result<PricedTargets<G::Action, G::Utility>, root::Error> {
        let rule = rule.into();
        let NodeKind::Decision(player) = self.root_node().kind() else {
            return Err(root::Error::NoDecision);
        };
        let s = self.search;
        let known = self.known_values::<true>().ok_or(root::Error::NoDecision)?;
        require_values(rule, &known)?;
        // Keep compact edge IDs through the reduction. Copy the action
        // labels only once, after the rule and the charge both succeed.
        rule.with_slot_policy(
            (player, &known, None),
            &mut Vec::new(),
            |b| b.value,
            |b| b.visits,
            known
                .iter()
                .map(|b| self.target_prior(s.store.probability(s.root, b.action))),
            |weights, value, cost| {
                let mut policy = Vec::with_capacity(known.len());
                for (b, &p) in known.iter().zip(weights) {
                    let action = s
                        .store
                        .action(s.root, b.action)
                        .ok_or(root::Error::Dimensions)?;
                    policy.push((action, p));
                }
                Ok((
                    TrainingTargets {
                        policy,
                        value: Some(value),
                    },
                    cost,
                ))
            },
        )?
    }

    /// Audit a recommendation against independent labels without rerunning
    /// search. Include retained visits and omit masked actions, pending work
    /// and unvisited edges, even when they have an exact value.
    ///
    /// # Errors
    ///
    /// Requires a decision root and a unique visited selection. See
    /// [`root::DecisionAudit::from_branches`] for label and value checks.
    pub fn audit_action(
        &self,
        selected: G::Action,
        is_optimal: impl FnMut(&G::Action) -> Option<bool>,
    ) -> Result<root::DecisionAudit, root::Error> {
        let NodeKind::Decision(player) = self.root_node().kind() else {
            return Err(root::Error::NoDecision);
        };
        if let Some(sparse) = self.sparse_valued() {
            return root::DecisionAudit::from_branches(
                player,
                &selected,
                sparse.map(|(branch, _)| branch),
                is_optimal,
            );
        }
        root::DecisionAudit::from_branches(
            player,
            &selected,
            self.dense_valued().map(|(branch, _)| branch),
            is_optimal,
        )
    }

    fn sparse_valued(&self) -> Option<impl Iterator<Item = Valued<G::Action, G::Utility>> + '_> {
        let node = self.root_node();
        if !sort_touched(node.touched_count(), node.edge_count())
            && self.search.root_support_len() != 0
        {
            return None;
        }
        let s = self.search;
        Some(
            self.known_values::<true>()?
                .into_iter()
                .filter_map(move |b| {
                    Some((
                        Branch {
                            action: s.store.action(s.root, b.action)?,
                            value: b.value,
                            visits: b.visits,
                        },
                        s.store.probability(s.root, b.action),
                    ))
                }),
        )
    }

    fn dense_valued(&self) -> impl Iterator<Item = Valued<G::Action, G::Utility>> + '_ {
        self.available_edges().filter_map(|edge| {
            Some((
                Branch {
                    action: edge.action,
                    value: edge.value()?,
                    visits: edge.visits,
                },
                edge.prior,
            ))
        })
    }

    // Restore uniform support only when the mask erased *all* positive
    // priors. Restricting the read to valued edges cannot erase this test.
    fn target_prior(&self, prior: f64) -> f64 {
        if self.search.root_uniform && self.search.root_support_len() > 0 {
            1.
        } else {
            prior
        }
    }

    pub(super) fn read_valued(
        &self,
        player: Player,
        rule: root::BranchRule,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, root::Error> {
        if let Some(sparse) = self.sparse_valued() {
            return self.report_values(player, rule, sparse);
        }
        self.report_values(player, rule, self.dense_valued())
    }

    fn report_values(
        &self,
        player: Player,
        rule: root::BranchRule,
        edges: impl Iterator<Item = Valued<G::Action, G::Utility>>,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, root::Error> {
        // A certified move can carry an exact value without statistics.
        let capacity = self
            .root_node()
            .touched_count()
            .saturating_add(1)
            .min(self.search.root_support_len())
            .min(edges.size_hint().1.unwrap_or(usize::MAX));
        let mut branches = Vec::with_capacity(capacity);
        let priors = if !rule.uses_priors() {
            // Only prior updates need the model weights. Let evaluate_root
            // allocate the output policy at its final length.
            for (branch, _) in edges {
                branches.push(branch);
            }
            None
        } else {
            let mut policy = Vec::with_capacity(capacity);
            for (branch, prior) in edges {
                branches.push(branch);
                policy.push(self.target_prior(prior));
            }
            Some(policy)
        };
        require_values(rule, &branches)?;
        rule.evaluate_root(player, branches, priors)
    }

    // Preserve stored edge order for ties and for every floating-point
    // reduction. A selected action can need its Q even outside the mask.
    pub(super) fn known_values<const MASKED: bool>(&self) -> Option<Vec<Branch<u32, G::Utility>>> {
        let s = self.search;
        let root = s.store.node(s.root)?;
        let certified = s.store.certified_move(s.root).filter(|&e| e < root.len);
        let slots = s.store.touched(s.root);
        let extra = certified.filter(|&e| s.store.stat(s.root, e).is_none());
        let mut capacity = slots.len() + usize::from(extra.is_some());
        if MASKED {
            capacity = capacity.min(s.root_support_len());
        }
        if capacity == 0 {
            return Some(Vec::new());
        }
        let mut known = Vec::with_capacity(capacity);
        let mut add = |e, stat| {
            if MASKED && s.excluded(e) {
                return;
            }
            let data = self.root_node().edge_data(stat, certified == Some(e));
            if let Some(value) = data.value() {
                known.push(Branch {
                    action: e,
                    value,
                    visits: data.visits(),
                });
            }
        };
        // Prefer sorting k touched edges when k log2(k) is below the width. A certified move can lack a slot.
        if sort_touched(slots.len(), root.len as usize) {
            for i in slots {
                add(*s.store.stats.edge.get(i)?, Some(i));
            }
            if let Some(e) = extra {
                add(e, None);
            }
            known.sort_unstable_by_key(|b| b.action);
        } else {
            for e in 0..root.len {
                let stat = s.store.stat(s.root, e);
                if stat.is_some() || certified == Some(e) {
                    add(e, stat);
                }
            }
        }
        Some(known)
    }
}
