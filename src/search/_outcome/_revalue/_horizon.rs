//! Replay empirical returns on the shared postorder and policy columns.

use super::{
    Branch, Branches, Environment, Error, NodeKind, NodeView, Outcome, TreeRule, Utility, root,
};
use std::num::NonZeroU32;

pub(super) fn conditional<A: Copy, U: Utility>(
    node: NodeView<'_, A, U>,
    rows: impl Iterator<Item = (f64, U)> + Clone,
    prediction: Option<U>,
) -> Option<U> {
    let average = root::conditional_mean(rows.clone())?;
    let mean = prediction.map_or(average, |v| {
        root::with_prediction(v, average, node.visits())
    });
    let values = rows.filter_map(|(p, v)| (p > 0.).then_some(v));
    Some(node.guard_average(mean, prediction.into_iter().chain(values)))
}

// All empirical columns share predictions, coverage and the chance check.
pub(super) fn continuations<A: Copy, U: Utility, T, const N: usize>(
    node: NodeView<'_, A, U>,
    children: &[Branch<A, T>],
    priors: &[f64],
    replacement: Option<U>,
    values: impl Fn(&T) -> &[U; N],
) -> Result<[U; N], Error> {
    if node.proof().is_some() || node.kind() == NodeKind::Terminal {
        // A terminal may carry a model cutoff in place of a payoff.
        // Exact results and real terminals never receive replacements.
        if let Some(v) = replacement {
            return Ok([node.constrain(v); N]);
        }
        return Ok([node.value().ok_or(Error::NoDecision)?; N]);
    }
    let prediction = replacement.or_else(|| node.evaluation());
    if children.is_empty() {
        return Ok([prediction.ok_or(Error::NoDecision)?; N]);
    }
    let chance = node.kind() == NodeKind::Chance;
    if chance {
        // A positive unvisited proof has no transition available to replay.
        super::super::_walk::Weights::at(node).ok_or(Error::NoDecision)?;
    }
    let mut result = [U::zero(); N];
    for (column, dst) in result.iter_mut().enumerate() {
        let rows = children.iter().zip(priors).map(|(child, &prior)| {
            let weight = if chance { prior } else { child.visits as f64 };
            // Both the output and every child have N columns.
            #[allow(clippy::indexing_slicing)]
            (weight, values(&child.value)[column])
        });
        *dst = conditional(node, rows, prediction).ok_or(Error::NoDecision)?;
    }
    Ok(result)
}

impl<G: Environment> Outcome<'_, G> {
    /// Replay the empirical search backup to a shorter horizon. Depth
    /// counts transitions, starting at one for a root action. Replace
    /// the continuation at that depth with the original prediction.
    /// If a chance node has no prediction, continue to the first
    /// prediction, proof or terminal on each branch. Keep proofs exact.
    ///
    /// Each earlier decision weights children by completed visits and
    /// counts its own prediction once. Chance nodes condition on covered
    /// outcomes and also count a supplied afterstate prediction once.
    /// All reward and discount maps remain in force. Returns the visited,
    /// available root actions in stored order with their original counts.
    ///
    /// This isolates the contribution of deeper returns at fixed visit
    /// counts. A search run with a shorter horizon can allocate different
    /// visits. This read makes no evaluator calls and leaves the tree intact.
    ///
    /// As in the empirical backup, a prediction keeps its original weight
    /// even if later evidence tightens the bounds. An edge read can clamp
    /// that average to the child's current interval. Even at full depth the
    /// replayed value can therefore differ from [`crate::search::EdgeView::value`].
    ///
    /// # Errors
    ///
    /// As for [`Self::try_fold_edges`] within the traversed prefix. Also
    /// rejects an unavailable prediction, an incomplete chance backup or
    /// a non-finite return. A longer horizon cannot extend a stored cutoff.
    pub fn replay_horizon(&self, depth: NonZeroU32) -> Branches<G::Action, G::Utility> {
        self.revalue(TreeRule::empirical(depth))
    }

    /// Compare several [empirical horizons](Self::replay_horizon) in one
    /// walk. Each branch holds the corresponding returns in request order.
    /// A depth may occur more than once. The traversal stops at the deepest
    /// requested boundary, even when depths are out of order.
    ///
    /// Each column uses the same arithmetic as the single-depth read.
    /// Duplicate columns and common leaf backups share work. Memory use is
    /// independent of the numeric value of an unreachable depth.
    ///
    /// # Errors
    ///
    /// An empty request returns [`Error::Dimensions`]. A failure in any
    /// column rejects the read as for [`Self::replay_horizon`].
    pub fn replay_horizons<const N: usize>(
        &self,
        depths: [NonZeroU32; N],
    ) -> Branches<G::Action, [G::Utility; N]> {
        let mut rows = Vec::new();
        let rules = depths.map(|h| TreeRule::empirical(h).into());
        self.read_columns(
            rules,
            |_| Ok(None),
            |edge, _, value| {
                rows.push(Branch {
                    action: edge.action,
                    visits: edge.visits,
                    value,
                });
                Ok(())
            },
        )?;
        Ok(rows)
    }
}
