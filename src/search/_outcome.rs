//! A read-only view of what a search has found.

mod _breakdown;
pub use _breakdown::ValueBreakdown;
mod _explain;
pub use _explain::{ActionBreakdown, ExplainError};
mod _graph;
#[cfg(test)]
mod _graph_tests;
#[cfg(test)]
mod _halving_tests;
mod _revalue;
pub use _revalue::{
    RevaluedAction, TreeBackend, TreeEvaluation, TreeEvidence, TreeProgram, TreeReader,
    TreeSelector,
};
mod _target;
pub use _target::{CheckpointVote, Checkpoints};
#[cfg(test)]
mod _target_tests;
mod _variation;
mod _walk;

pub use crate::root::TrainingTargets;

pub use _graph::{EdgeView, NodeKind, NodeView};

use super::_store::Kind;
use super::{HalvingView, Search, Spread, StopReason};
use crate::game::{Player, Utility};
use crate::search::Environment;

/// The statistics of one root action.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionStats<A, U> {
    pub action: A,
    /// The prior of the action, or at a chance root the probability of the outcome.
    pub prior: f64,
    /// Completed visits, capped at `u32::MAX`. [`Outcome::action_visits`] returns both counts in full.
    pub visits: u32,
    /// Visits that this search added, capped at `u32::MAX`. Some may still be in flight.
    pub new_visits: u32,
    /// The value for every player after a completed visit, an exact edge or a solver's proof. When the game declares a utility range, the action's bounds constrain the value.
    pub value: Option<U>,
    /// The probability of the action under the improved policy.
    pub improved: f64,
    /// The bounds of the action for player 0, including reward and discount, when the game declares a utility range and the action has a child or a solver's proof.
    pub bounds: Option<(f64, f64)>,
    /// The length of the proof of the action once its value is exact.
    pub proof: Option<u32>,
    /// How far the value spreads for the player to move at the root, or for player 0 at a chance root, once the action has a value, under [`Config::variance`](super::Config::variance). With it a caller can play by the lower confidence bound `value - z * error`.
    pub spread: Option<Spread>,
}

/// A view of a search; every field is computed when asked for.
#[derive(Clone, Copy, Debug)]
pub struct Outcome<'a, G: Environment> {
    search: &'a Search<G>,
}

// Only readers in this private module can skip the root membership check.
// In particular a sparse target keeps its cost proportional to visited slots.
pub struct CheckedActions;

impl<'a, G: Environment> Outcome<'a, G> {
    pub(super) fn new(search: &'a Search<G>) -> Self {
        Self { search }
    }

    /// Why the search finished, if it has.
    #[must_use]
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.search.finished
    }

    /// Borrows the current root schedule without allocating or advancing it. Returns `None` before candidates are drawn, for an empty candidate set, at chance roots, or when the root uses the interior rule.
    #[must_use]
    pub fn halving(&self) -> Option<HalvingView<'a, G::Action, G::Utility>> {
        HalvingView::new(self.search)
    }

    /// Rank the current sequential-halving shortlist by its allocation score.
    ///
    /// Uses the original noise, log prior, and current transformed Q. Ties follow edge order. Distinct standardized scores can round to the same displayed value. The returned order retains their full comparison. A common shift can change between snapshots. Compare scores within each snapshot. This read neither advances the schedule nor draws noise. Returns an empty vector outside halving.
    ///
    /// At a drained phase boundary with equal quotas, the leading entries survive a normal cut. Different visit counts, delayed admission, proofs, and saturation also affect allocation and play. See [`Self::halving`] for the phase.
    #[must_use]
    pub fn survivor_scores(&self) -> Vec<(G::Action, f64)> {
        self.search.survivor_scores()
    }

    /// The current root readout Q multiplier for [`super::Transform::Standardized`] at a supplied maximum visit count. Use the largest completed count among the eligible actions to inspect a decision, or hold the count fixed to isolate changes in prediction errors. The noise estimate spans the tree. It respects [`super::Config::root_scale_limit`]. This scale excludes the log prior and any random noise at the root.
    #[must_use]
    pub fn standardized_scale(&self, max_visits: u64) -> f64 {
        self.search.root_readout_scale(max_visits)
    }

    /// The action to play.
    #[must_use]
    pub fn played_action(&self) -> Option<G::Action> {
        let s = self.search;
        s.played_edge().and_then(|e| s.store.action(s.root, e))
    }

    /// The value of the root for every player, inside its bounds when the game declares a utility range.
    #[must_use]
    pub fn value(&self) -> G::Utility {
        let s = self.search;
        let v = s.store.value(s.root);
        match s.store.bound(s.root) {
            Some(n) => clamp(v, n.lo, n.hi),
            None => v,
        }
    }

    /// The raw decision or afterstate value before backup and clamping. A terminal has utilities but no evaluation.
    #[must_use]
    pub fn evaluation(&self) -> Option<G::Utility> {
        self.root_node().evaluation()
    }

    /// How far the value of the root spreads for player `p`, under [`Config::variance`](super::Config::variance).
    #[must_use]
    pub fn spread(&self, p: Player) -> Option<Spread> {
        self.search.root_spread(p)
    }

    /// The bounds of the exact value of the root for player 0, worst and best, when the game declares a utility range.
    #[must_use]
    pub fn bounds(&self) -> Option<(f64, f64)> {
        self.bounds_for(0)
    }

    /// The root bounds for a player, worst first. Returns `None` without bounds or for a player outside the utility vector.
    #[must_use]
    pub fn bounds_for(&self, player: Player) -> Option<(f64, f64)> {
        self.root_node().bounds_for(player)
    }

    /// The bounds of a root action for a player, including the reward and discount. Returns `None` for an unknown action or player, or when the action has neither a bounded child nor a solver's proof.
    #[must_use]
    pub fn action_bounds(&self, action: G::Action, player: Player) -> Option<(f64, f64)> {
        self.root_node().edge(action)?.bounds_for(player)
    }

    /// The length of the proof of the root value, once it is exact.
    #[must_use]
    pub fn proof(&self) -> Option<u32> {
        self.root_node().proof()
    }

    /// Borrows the current graph for inspection, starting at the root. No state is cloned or replayed.
    ///
    /// Follow [`NodeView::edges`] to inspect alternate continuations. Bound the depth or track [`NodeView::id`] in games with cycles. For a playable line that checks history-dependent legality use [`Self::principal_variation`].
    #[must_use]
    pub fn root_node(&self) -> NodeView<'a, G::Action, G::Utility> {
        NodeView::new(&self.search.store, self.search.root)
    }

    /// The number of nodes in the current graph, including the root and nodes awaiting evaluation. Shared states count once. Moving the root discards unreachable nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.search.store.nodes.len()
    }

    /// Check for a stored terminal other than a model bootstrap.
    /// Scans the current graph, including any reused nodes. This is a
    /// signal for further inspection. A path-specific termination may
    /// have no node, and a predictor can absorb a timeout or a zero
    /// discount into a terminal payoff.
    #[must_use]
    pub fn has_terminal(&self) -> bool {
        self.search
            .store
            .nodes
            .iter()
            .any(|node| node.kind == Kind::Terminal && !node.bootstrap)
    }

    /// The totals `(completed, added)` across all root edges in constant time. Completed visits include kept statistics. Added visits include requests in flight. On cycles, completed visits count each crossing of this node, while added visits count only the first edge of each path. The root evaluation and unplaced visits count toward neither total.
    #[must_use]
    pub fn visits(&self) -> (u64, u64) {
        let s = self.search;
        (s.store.completed_below(s.root), s.total_new)
    }

    /// Iterates over `(action, completed, added)` in the order of [`Self::actions`], with the full counts of [`Self::action_visits`]. This neither allocates nor computes the improved policy.
    pub fn visit_counts(&self) -> impl Iterator<Item = (G::Action, u64, u64)> + '_ {
        let s = self.search;
        let len = s.store.node(s.root).map_or(0, |n| n.len);
        (0..len).filter_map(move |edge| {
            let (completed, added) = self.edge_visits(edge);
            Some((s.store.action(s.root, edge)?, completed, added))
        })
    }

    /// Iterate in stored order over the root edges still allowed by this
    /// request. Includes zero-prior and unvisited actions. Unlike iterating
    /// over the node itself this applies the root's exclusions.
    pub fn allowed_edges(&self) -> impl Iterator<Item = EdgeView<'a, G::Action, G::Utility>> + '_ {
        let node = self.root_node();
        (0..node.edge_count()).filter_map(move |index| {
            if self.search.excluded(u32::try_from(index).ok()?) {
                return None;
            }
            node.edge_at(index)
        })
    }

    /// Does the current root admit this action? A zero prior or no visits
    /// still allows an action. A slot excluded by the search request does not.
    #[must_use]
    pub fn allows(&self, action: G::Action) -> bool {
        self.search
            .root_edge(action)
            .is_some_and(|edge| !self.search.excluded(edge))
    }

    fn check_reader_actions(
        &self,
        row: &TreeEvaluation<G::Action, G::Utility>,
    ) -> Result<(), crate::root::Error> {
        use crate::root::Error;
        if !matches!(self.root_node().kind(), NodeKind::Decision(_)) {
            return Err(Error::NoDecision);
        }
        let s = self.search;
        // A reader may omit slots. Walk both lists once without building
        // an index or requiring Hash or Ord on actions.
        let mut actions = s
            .store
            .actions
            .get(s.store.edge_range(s.root))
            .ok_or(Error::NoDecision)?
            .iter()
            .enumerate();
        for (branch, mass) in row.slots() {
            let (slot, _) = actions
                .find(|(_, a)| **a == branch.action)
                .ok_or(Error::InvalidRule)?;
            if mass > 0. && s.excluded(slot as u32) {
                return Err(Error::InvalidRule);
            }
        }
        Ok(())
    }

    /// The full counts `(completed, added)` of one root action, or `None` for an unknown action. Completed visits include visits kept from earlier searches. Added visits include outstanding requests of the current search. As in [`Self::visits`], a later crossing of the root affects only the completed count.
    #[must_use]
    pub fn action_visits(&self, action: G::Action) -> Option<(u64, u64)> {
        Some(self.edge_visits(self.search.root_edge(action)?))
    }

    fn edge_visits(&self, edge: u32) -> (u64, u64) {
        let s = self.search;
        let completed = s
            .store
            .stat(s.root, edge)
            .and_then(|i| s.store.stats.visits.get(i).copied())
            .unwrap_or(0);
        let added = s.root_new.get(edge as usize).copied().unwrap_or(0);
        (completed, added)
    }

    /// The statistics of every root action in stored order, which is decreasing prior.
    #[must_use]
    pub fn actions(&self) -> Vec<ActionStats<G::Action, G::Utility>> {
        let s = self.search;
        let len = s.store.node(s.root).map_or(0, |n| n.len);
        let improved = s.improved_root();
        let mover = s.store.node(s.root).map_or(0, |n| n.player);
        let certified = s.store.certified_move(s.root);
        (0..len)
            .filter_map(|e| {
                let action = s.store.action(s.root, e)?;
                let stat = s.store.stat(s.root, e);
                let data = self.root_node().edge_data(stat, certified == Some(e));
                let (visits, value) = (data.visits(), data.value());
                let added = s.root_new.get(e as usize).copied().unwrap_or(0);
                let bounds = data.bounds_for(0);
                let proof = data.proof();
                let spread = if certified == Some(e) {
                    self.spread(mover)
                } else {
                    stat.filter(|_| value.is_some())
                        .and_then(|i| s.root_edge_spread(i, mover))
                };
                Some(ActionStats {
                    action,
                    spread,
                    bounds,
                    proof,
                    prior: s.store.probability(s.root, e),
                    visits: u32::try_from(visits).unwrap_or(u32::MAX),
                    new_visits: u32::try_from(added).unwrap_or(u32::MAX),
                    value,
                    improved: improved.get(e as usize).copied().unwrap_or(0.0),
                })
            })
            .collect()
    }
}

/// The utilities `v` with every coordinate clamped into the box with corners `lo` and `hi`.
fn clamp<U: Utility>(v: U, lo: U, hi: U) -> U {
    U::from_coordinates(|p| {
        let (l, u) = super::_bounds::side(lo, hi, p);
        v.of(p).clamp(l, u)
    })
}
