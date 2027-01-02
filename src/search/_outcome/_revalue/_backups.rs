//! Compare reward and discount assignments on the same completed visits.

use super::{_horizon, Branch, EdgeView, Environment, Error, NodeKind, Outcome, root};
use crate::utility::Backup;

struct Frame<S, U, const N: usize> {
    state: S,
    incoming: [Backup<U>; N],
    children: usize,
}

type Replayed<A, U, E, const N: usize> = Result<Vec<Branch<A, [U; N]>>, E>;

impl<'a, G: Environment> Outcome<'a, G> {
    /// Replay several assignments of rewards and discounts on one fixed tree.
    ///
    /// Like [`Self::explain`], carry a caller-defined state down the tree.
    /// For each visited edge, return a successor state and one [`Backup`]
    /// per column. For example, recover raw rewards from a simulator and
    /// compare two bootstrap schedules, counting only decision nodes in
    /// your state. Edge backups stored by the planner can already include
    /// a trace decay. A zero multiplier has no inverse. Preserve any
    /// zero discount that represents a true termination.
    ///
    /// The original predictions, chance probabilities, visited actions and
    /// visit counts are fixed. Recompute the empirical continuation as in
    /// [`Self::replay_horizon`] at full depth. No new visits or model calls
    /// are made by the tree. This measures the direct effect of the changed
    /// backups on the same evidence. Running a new search can change that
    /// evidence. Use a compatible set of predictions for every column.
    ///
    /// The walk calls `next` in preorder and backs up in postorder. The
    /// result contains visited available root actions in stored order.
    /// A callback may have run on earlier edges when a later one fails.
    ///
    /// # Errors
    ///
    /// Propagates callback errors. Rejects zero columns, invalid backups,
    /// nonfinite results, missing predictions, and nondecision or empty
    /// roots. Requires a tree with linked children and no proof bounds.
    /// Path-specific terminal payoffs have no separate continuation, and
    /// proofs for one reward function need not hold for another.
    pub fn try_replay_backups<S, E: From<Error>, const N: usize>(
        &self,
        initial: &S,
        mut next: impl FnMut(
            &S,
            EdgeView<'a, G::Action, G::Utility>,
        ) -> Result<(S, [Backup<G::Utility>; N]), E>,
    ) -> Replayed<G::Action, G::Utility, E, N> {
        if N == 0 {
            return Err(Error::Dimensions.into());
        }
        if self.bounds().is_some() || !matches!(self.root_node().kind(), NodeKind::Decision(_)) {
            return Err(Error::NoDecision.into());
        }
        let mut roots = self
            .available_edges()
            .filter(|edge| edge.visits > 0)
            .peekable();
        if roots.peek().is_none() {
            return Err(Error::NoVisits.into());
        }
        let mut rows = Vec::new();
        let mut priors = Vec::new();
        self.walk(
            roots,
            || E::from(Error::NoDecision),
            None,
            None,
            |parent: Option<&Frame<S, G::Utility, N>>, edge, _, _| {
                let (state, incoming) = next(parent.map_or(initial, |p| &p.state), edge)?;
                for step in &incoming {
                    step.check_edge(Error::InvalidRule, Error::NonFinite)?;
                }
                Ok(Some(Frame {
                    state,
                    incoming,
                    children: 0,
                }))
            },
            |parent, edge, frame, _| {
                let node = edge.child.ok_or(Error::NoDecision)?;
                let offset = rows
                    .len()
                    .checked_sub(frame.children)
                    .ok_or(Error::Dimensions)?;
                let mut value = _horizon::continuations(
                    node,
                    rows.get(offset..).ok_or(Error::Dimensions)?,
                    priors.get(offset..).ok_or(Error::Dimensions)?,
                    None,
                    |values| values,
                )?;
                for (dst, step) in value.iter_mut().zip(frame.incoming) {
                    *dst = step.apply(*dst);
                    if !root::finite(*dst) {
                        return Err(Error::NonFinite.into());
                    }
                }
                rows.truncate(offset);
                priors.truncate(offset);
                rows.push(Branch {
                    action: edge.action,
                    visits: edge.visits,
                    value,
                });
                priors.push(edge.prior);
                if let Some(parent) = parent {
                    parent.children += 1;
                }
                Ok(())
            },
        )?;
        Ok(rows)
    }
}
