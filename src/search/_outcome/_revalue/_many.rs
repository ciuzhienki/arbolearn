//! Compare several policies in one traversal of a search, visiting children before parents.

use super::{
    Branch, EdgeView, Environment, Error, NodeKind, NodeView, Outcome, TrainingTargets,
    TreeReadout, TreeRule, Utility, reduce,
};
use crate::root::{BranchRule, TreeProfile};

/// A visited, available root action with several estimates of its return.
/// Each entry uses the same player coordinates and includes the reward and discount on the incoming edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevaluedAction<A, U, const N: usize> {
    pub action: A,
    pub visits: u64,
    /// The root prior, including the uniform fallback after masking.
    pub prior: f64,
    /// The original value reported by the search.
    pub estimate: U,
    /// Recomputed values in the order supplied to [`Outcome::revalue_many`].
    pub values: [U; N],
}

impl<A: Copy, U: Utility, const N: usize> RevaluedAction<A, U, N> {
    // Preserve the original search estimate separately from all replayed columns, whether the caller collects whole branches or streams features.
    pub(super) fn from_edge(
        edge: EdgeView<'_, A, U>,
        prior: f64,
        values: [U; N],
    ) -> Result<Self, Error> {
        Ok(Self {
            action: edge.action,
            visits: edge.visits,
            prior,
            estimate: edge.value().ok_or(Error::NoDecision)?,
            values,
        })
    }
}

type Readout<A, U, const N: usize> = Result<Vec<RevaluedAction<A, U, N>>, Error>;

type Targets<A, U> = Result<Vec<TrainingTargets<A, U>>, Error>;

impl<'a, G: Environment> Outcome<'a, G> {
    /// Read several interior policies in one traversal of a fixed tree.
    /// The results retain the available root edges with completed visits, in the same order as [`Self::revalue`]. Each column runs its own backups, including its choice of chance rule and trace decay.
    /// All columns share leaf predictions and proof boundaries. No model queries or randomness are needed.
    ///
    /// Identical columns share the same backup, including when other columns switch rules between players.
    ///
    /// Use this to compare search estimates, construct features for an action ranking, or test several backup rules on the same evidence.
    ///
    /// # Errors
    ///
    /// Requires at least one rule. All rules must satisfy the requirements of [`Self::revalue`]. A failure in any column rejects the whole read.
    pub fn revalue_many<const N: usize>(
        &self,
        rules: [TreeRule; N],
    ) -> Readout<G::Action, G::Utility, N> {
        self.revalue_profiles(rules.map(TreeProfile::from))
    }

    /// Compare policy profiles on one frozen tree. Each profile can use different rules for later decisions by the root player and for replies by other players. No additional visits are made.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue_many`]. Each profile also has to pass
    /// [`TreeProfile::check_for`] even when one player never acts.
    pub fn revalue_profiles<const N: usize>(
        &self,
        rules: [TreeProfile; N],
    ) -> Readout<G::Action, G::Utility, N> {
        self.revalue_mapped(rules, |_| Ok(None))
    }

    /// Change value predictions while keeping the allocation fixed.
    ///
    /// Visit each evaluated decision below the root and each decision cutoff in the requested prefix once, visiting children before parents. The callback receives the node and its original prediction in player coordinates. The backup applies the incoming reward and discount afterward. Its result is shared by every profile, including trace and empirical backups. A profile can discard a prediction, for example at a fully covered decision.
    ///
    /// Use [`ModelSearch::node_handle`](crate::model::ModelSearch::node_handle)
    /// to try a second value head without repeating model transitions.
    /// A released cutoff handle can be skipped by returning the original prediction. Search priors, visits, proofs, terminal payoffs, and chance afterstate predictions stay fixed. A partially covered chance backup that corrects a prediction still subtracts the original child estimates. [`RevaluedAction::estimate`] remains the search's original estimate. Only the `values` columns can change.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue_profiles`]. Also propagates a callback error and rejects non-finite predictions before applying any discount.
    pub fn revalue_with_predictions<const N: usize>(
        &self,
        rules: [impl Into<TreeProfile>; N],
        mut predict: impl FnMut(
            NodeView<'a, G::Action, G::Utility>,
            G::Utility,
        ) -> Result<G::Utility, Error>,
    ) -> Readout<G::Action, G::Utility, N> {
        self.revalue_mapped(rules.map(Into::into), |node| {
            let Some(original) = node.decision_prediction() else {
                return Ok(None);
            };
            if node.proof().is_some() {
                return Ok(None);
            }
            let value = predict(node, original)?;
            if !crate::root::finite(value) {
                return Err(Error::NonFinite);
            }
            Ok(Some(value))
        })
    }

    fn revalue_mapped<const N: usize>(
        &self,
        rules: [TreeProfile; N],
        prediction: impl FnMut(NodeView<'a, G::Action, G::Utility>) -> Result<Option<G::Utility>, Error>,
    ) -> Readout<G::Action, G::Utility, N> {
        let mut actions = Vec::new();
        self.read_columns(rules, prediction, |edge, prior, values| {
            actions.push(RevaluedAction::from_edge(edge, prior, values)?);
            Ok(())
        })?;
        Ok(actions)
    }

    /// Compute training labels for several policies on one fixed tree.
    ///
    /// All policies share a traversal. Identical interior rules share their backups too, including when the root rules use different prior tilts.
    /// Results follow the input order and include duplicate policies.
    ///
    /// # Errors
    ///
    /// Requires at least one policy. If any policy fails the requirements of [`Self::tree_targets`], the entire read fails.
    pub fn tree_targets_many(&self, policies: &[TreeReadout]) -> Targets<G::Action, G::Utility> {
        self.sweep_profiles(policies.iter().map(|p| (p.interior().into(), p.root())))
    }

    /// Compare several [`TreeProfile::with_root`] combinations. Policies with the same profile reuse all interior backups even when they select different root actions. The output follows the input order.
    ///
    /// # Errors
    ///
    /// As for [`Self::tree_targets_many`]. Each profile also has to pass
    /// [`TreeProfile::check_for`].
    pub fn profile_targets_many(
        &self,
        policies: &[(TreeProfile, BranchRule)],
    ) -> Targets<G::Action, G::Utility> {
        self.sweep_profiles(policies.iter().copied())
    }

    fn sweep_profiles(
        &self,
        policies: impl ExactSizeIterator<Item = (TreeProfile, BranchRule)>,
    ) -> Targets<G::Action, G::Utility> {
        let NodeKind::Decision(player) = self.root_node().kind() else {
            return Err(Error::NoDecision);
        };
        let mut rules = Vec::new();
        let mut indices = Vec::with_capacity(policies.len());
        for (rule, root) in policies {
            root.check_for::<G::Utility>()?;
            rule.check_for::<G::Utility>()?;
            let column = rules.iter().position(|r| *r == rule).unwrap_or_else(|| {
                rules.push(rule);
                rules.len() - 1
            });
            indices.push((root, column));
        }
        let mut columns = vec![Vec::new(); rules.len()];
        // Every profile sees the same visited root. Keep one immutable
        // prior column only when at least one root rule consults it.
        let mut priors = indices.iter().any(|(r, _)| r.uses_priors()).then(Vec::new);
        self.read_many(
            &rules,
            |_| Ok(None),
            |edge, prior, values| {
                if let Some(row) = &mut priors {
                    row.push(prior);
                }
                for (column, &value) in columns.iter_mut().zip(values) {
                    column.push(Branch {
                        action: edge.action,
                        visits: edge.visits,
                        value,
                    });
                }
                Ok(())
            },
        )?;
        let mut scratch = Vec::new();
        indices
            .into_iter()
            .map(|(root, index)| {
                let branches = columns.get(index).ok_or(Error::Dimensions)?;
                crate::root::with_policy_in(branches.len(), &mut scratch, |policy| {
                    let (value, _) = root.price_slots(
                        player,
                        (branches, None),
                        policy,
                        |b| b.value,
                        |b| b.visits,
                        priors.as_deref(),
                    )?;
                    Ok(super::TreeEvaluation::labels(branches, policy, value))
                })
            })
            .collect()
    }

    // Keep the return of the first policy as well as the original column order, even when a caller repeats a profile for several features.
    pub(super) fn read_columns<const N: usize>(
        &self,
        mut rules: [TreeProfile; N],
        prediction: impl FnMut(NodeView<'a, G::Action, G::Utility>) -> Result<Option<G::Utility>, Error>,
        mut visit: impl FnMut(
            EdgeView<'a, G::Action, G::Utility>,
            f64,
            [G::Utility; N],
        ) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (distinct, index) = TreeProfile::compact(&mut rules);
        self.read_many(distinct, prediction, |edge, prior, values| {
            let result = if values.len() == N {
                values.try_into().map_err(|_| Error::Dimensions)?
            } else {
                let mut columns = [G::Utility::zero(); N];
                for (value, i) in columns.iter_mut().zip(index) {
                    *value = *values.get(i).ok_or(Error::Dimensions)?;
                }
                columns
            };
            visit(edge, prior, result)
        })
    }

    fn read_many(
        &self,
        rules: &[TreeProfile],
        mut prediction: impl FnMut(
            NodeView<'a, G::Action, G::Utility>,
        ) -> Result<Option<G::Utility>, Error>,
        mut visit: impl FnMut(
            EdgeView<'a, G::Action, G::Utility>,
            f64,
            &[G::Utility],
        ) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let NodeKind::Decision(root_player) = self.root_node().kind() else {
            return Err(Error::NoDecision);
        };
        let first = *rules.first().ok_or(Error::Dimensions)?;
        for rule in rules {
            rule.check_for::<G::Utility>()?;
        }
        let support = self.search.root_support_len();
        let uniform = self.search.root_uniform && support > 0;
        let mut columns = vec![Vec::new(); rules.len()];
        let mut values = vec![G::Utility::zero(); rules.len()];
        let mut priors = Vec::new();
        let mut weights = Vec::new();
        let mut scratch = Vec::new();
        // Mixed reads need the entire tree when a policy has no cutoff.
        // When every column has a limit, inspect only the longest prefix.
        let mixed_limits = rules
            .iter()
            .any(|p| p.root_player.horizon != first.root_player.horizon);
        let common_leaf = !mixed_limits
            && rules
                .iter()
                .all(|p| p.root_player.empirical_backup == first.root_player.empirical_backup);
        let horizon = rules
            .iter()
            .try_fold(std::num::NonZeroU32::MIN, |limit, profile| {
                Some(limit.max(profile.root_player.horizon?))
            });
        self.postorder(horizon, mixed_limits, |edge, count, depth, ancestor| {
            let offset = priors.len().checked_sub(count).ok_or(Error::Dimensions)?;
            let replacement = match edge.child {
                Some(node) => prediction(node)?,
                None => None,
            };
            if count == 0 && (common_leaf || edge.child.is_none()) {
                values.fill(reduce(
                    edge,
                    &[],
                    &mut [],
                    first.root_player,
                    depth,
                    replacement,
                    &mut scratch,
                )?);
            } else {
                let local = priors.get(offset..).ok_or(Error::Dimensions)?;
                let other = matches!(
                    edge.child.map(|node| node.kind()),
                    Some(NodeKind::Decision(actor)) if actor != root_player
                );
                for ((column, dst), profile) in columns.iter_mut().zip(&mut values).zip(rules) {
                    let rule = if other {
                        profile.others
                    } else {
                        profile.root_player
                    };
                    if rule.horizon.is_some_and(|h| ancestor >= h.get() as usize) {
                        // A deeper column reached this edge. Its shallower neighbor need not have a valid policy down here.
                        // Keep a slot for alignment. The cutoff discards it.
                        column.truncate(offset);
                        *dst = G::Utility::zero();
                        continue;
                    }
                    let stop = rule.horizon.is_some_and(|h| depth >= h.get() as usize)
                        && edge.child.is_some_and(|n| n.evaluation().is_some());
                    let children = if stop {
                        &[]
                    } else {
                        column.get(offset..).ok_or(Error::Dimensions)?
                    };
                    // Prior updates can overwrite their input. Restore the original probabilities before the next rule.
                    weights.clear();
                    weights.extend_from_slice(local);
                    *dst = reduce(
                        edge,
                        children,
                        &mut weights,
                        rule,
                        depth,
                        replacement,
                        &mut scratch,
                    )?;
                    column.truncate(offset);
                }
                priors.truncate(offset);
            }
            if depth == 1 {
                visit(
                    edge,
                    if uniform {
                        1. / support as f64
                    } else {
                        edge.prior
                    },
                    &values,
                )?;
            } else {
                priors.push(edge.prior);
                for (column, &value) in columns.iter_mut().zip(&values) {
                    column.push(Branch {
                        action: edge.action,
                        visits: edge.visits,
                        value,
                    });
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
