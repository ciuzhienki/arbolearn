//! A borrowing cursor for rendering or diagnosing the current graph.

use crate::game::{Player, Utility};
use crate::search::_store::{Kind, NONE, Store};
use std::fmt;

/// The state of a node at the time of inspection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    /// Still needs a prediction, including an unissued or cancelled request.
    Awaiting,
    /// The given player picks the next action.
    Decision(Player),
    /// Nature picks an outcome.
    Chance,
    /// The line ended at a terminal payoff or a model cutoff. See [`NodeView::bootstrapped`].
    Terminal,
}

/// An edge in the stored graph, including actions excluded from the current root search.
#[derive(Clone, Copy, Debug)]
pub struct EdgeView<'a, A, U> {
    /// Action or chance outcome in the caller's representation.
    pub action: A,
    /// Stored prior or outcome probability. Priors can be zero before evaluation.
    pub prior: f64,
    /// Completed visits through this edge, summed over all histories at the node.
    pub visits: u64,
    /// The linked node, if any. A path-dependent terminal can record a visit without a child.
    pub child: Option<NodeView<'a, A, U>>,
    data: EdgeData<'a, A, U>,
}

impl<A: Copy, U: Utility> EdgeView<'_, A, U> {
    /// Visits currently counted on this edge, including visits held behind an evaluation.
    /// Held visits do not spend the budget and can make this larger than the number of pending requests.
    #[must_use]
    pub fn in_flight(&self) -> u64 {
        self.data
            .stat
            .and_then(|i| self.data.parent.store.stats.flight.get(i))
            .copied()
            .unwrap_or(0)
    }

    /// The backed-up return in player coordinates, including reward and discount.
    /// Exact edges can have a value without completed visits or a linked child.
    #[must_use]
    pub fn value(&self) -> Option<U> {
        self.data.value()
    }

    // A mixed edge can have both a linked child and a terminal payout on another path.
    pub(super) fn path_visits(&self) -> u64 {
        let store = self.data.parent.store;
        if store.path.is_empty() {
            return 0;
        }
        self.data
            .stat
            .and_then(|i| store.stats.edge.get(i))
            .map_or(0, |&edge| store.path_visits(self.data.parent.id, edge))
    }

    /// The stored reward and discount for a linked, visited transition. In a model tree, applying this backup to the child value recovers the edge value. A game can also include path-dependent terminal returns or proof bounds in [`Self::value`]. Unlinked and unvisited edges have no backup here.
    #[must_use]
    pub fn backup(&self) -> Option<crate::utility::Backup<U>> {
        if self.visits == 0 {
            return None;
        }
        self.stored_backup()
    }

    // Statistics::Reset preserves a proven transition and its reward.
    // A public replay still requires a visit in the current statistics.
    pub(super) fn stored_backup(&self) -> Option<crate::utility::Backup<U>> {
        self.child?;
        let (reward, discount) = self.data.parent.store.reward(self.data.stat?);
        Some(crate::utility::Backup { reward, discount })
    }

    /// The return interval for this player, including reward and discount, if known.
    #[must_use]
    pub fn bounds_for(&self, player: Player) -> Option<(f64, f64)> {
        self.data.bounds_for(player)
    }

    /// Remaining moves in the proof after taking this action, if exact.
    #[must_use]
    pub fn proof(&self) -> Option<u32> {
        self.data.proof()
    }
}

/// Shared lazy reads for graph traversal, root reports, and training targets.
#[derive(Clone, Copy, Debug)]
pub(super) struct EdgeData<'a, A, U> {
    parent: NodeView<'a, A, U>,
    stat: Option<usize>,
    child: u32,
    certified: bool,
}

impl<A: Copy, U: Utility> EdgeData<'_, A, U> {
    pub(super) fn visits(&self) -> u64 {
        self.stat
            .and_then(|i| self.parent.store.stats.visits.get(i))
            .copied()
            .unwrap_or(0)
    }

    pub(super) fn proof(&self) -> Option<u32> {
        if self.certified {
            return self.parent.proof().map(|n| n.saturating_sub(1));
        }
        self.parent.store.edge_proof(self.stat?, self.child)
    }

    pub(super) fn bounds_for(&self, player: Player) -> Option<(f64, f64)> {
        if player >= U::PLAYERS {
            return None;
        }
        if self.certified {
            return self.parent.bounds_for(player);
        }
        self.parent
            .store
            .edge_interval(self.stat?, self.child, player)
    }

    pub(super) fn value(&self) -> Option<U> {
        // A solver certifies the entire return, including the reward.
        if self.certified {
            return self.parent.value();
        }
        let i = self.stat?;
        let store = self.parent.store;
        let raw = store.stats.q.get(i).copied().filter(|_| self.visits() > 0);
        match (raw, store.bound(self.child)) {
            (_, Some(b)) if self.proof().is_some() => Some(store.through(i, b.lo)),
            (Some(v), Some(b)) => Some(super::clamp(
                v,
                store.through(i, b.lo),
                store.through(i, b.hi),
            )),
            (v, _) => v,
        }
    }
}

/// A node borrowed from a search. Multiple edges can lead to the same node.
/// Reading this view neither evaluates a position nor changes the search.
#[derive(Clone, Copy)]
pub struct NodeView<'a, A, U> {
    store: &'a Store<A, U>,
    id: u32,
}

impl<A, U> fmt::Debug for NodeView<'_, A, U> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodeView")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl<'a, A: Copy, U: Utility> NodeView<'a, A, U> {
    pub(super) fn new(store: &'a Store<A, U>, id: u32) -> Self {
        Self { store, id }
    }

    pub(in crate::search) fn belongs_to(&self, store: &Store<A, U>) -> bool {
        std::ptr::eq(self.store, store)
    }

    /// A node identifier for comparing paths in this borrowed graph only.
    /// Advancing the root can renumber nodes.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Whether a player or chance acts here, the game ended or a prediction is missing.
    #[must_use]
    pub fn kind(&self) -> NodeKind {
        self.store
            .node(self.id)
            .map_or(NodeKind::Awaiting, |node| match node.kind {
                Kind::Awaiting => NodeKind::Awaiting,
                Kind::Decision => NodeKind::Decision(node.player),
                Kind::Chance => NodeKind::Chance,
                Kind::Terminal => NodeKind::Terminal,
            })
    }

    /// True while the evaluator has an outstanding request for this node.
    /// An awaiting node can also be unissued or have had its request cancelled.
    #[must_use]
    pub fn pending(&self) -> bool {
        self.store
            .node(self.id)
            .is_some_and(|node| node.pending != NONE)
    }

    /// Whether a terminal in this tree is a live model prediction at the search horizon. This is false for an actual terminal payoff.
    #[must_use]
    pub fn bootstrapped(&self) -> bool {
        self.store.node(self.id).is_some_and(|n| n.bootstrap)
    }

    // A horizon closes the node to routing. Keep its prediction type
    // for value-head replay even after the latent handle is released.
    pub(super) fn decision_prediction(&self) -> Option<U> {
        let node = self.store.node(self.id)?;
        (node.kind == Kind::Decision || (node.bootstrap && !node.afterstate)).then_some(node.eval)
    }

    /// The raw prediction at a decision, afterstate, or model cutoff.
    #[must_use]
    pub fn evaluation(&self) -> Option<U> {
        let node = self.store.node(self.id)?;
        (node.bootstrap
            || node.kind == Kind::Decision
            || (node.kind == Kind::Chance && node.afterstate))
            .then_some(node.eval)
    }

    /// The bounds for a player, worst first, if enabled and the player exists.
    #[must_use]
    pub fn bounds_for(&self, player: Player) -> Option<(f64, f64)> {
        (player < U::PLAYERS)
            .then(|| self.store.interval(self.id, player))
            .flatten()
    }

    /// The length of the proof when all players' utilities are exact and bounds are enabled.
    #[must_use]
    pub fn proof(&self) -> Option<u32> {
        let bounds = self.store.bound(self.id)?;
        self.store.exact(self.id).then_some(bounds.proof)
    }

    /// The current estimate in player coordinates, clamped to the node's bounds.
    /// This excludes rewards on incoming edges. An unevaluated node has no estimate.
    #[must_use]
    pub fn value(&self) -> Option<U> {
        if self.kind() == NodeKind::Awaiting {
            return None;
        }
        Some(self.constrain(self.store.value(self.id)))
    }

    #[inline]
    pub(super) fn guard_average(&self, mean: U, values: impl Iterator<Item = U> + Clone) -> U {
        if self.store.guard_returns {
            super::super::_backup::within_inputs(mean, values)
        } else {
            mean
        }
    }

    pub(super) fn constrain(&self, v: U) -> U {
        match self.store.bound(self.id) {
            Some(b) => super::clamp(v, b.lo, b.hi),
            None => v,
        }
    }

    /// Total completed visits through outgoing edges, excluding this node's own evaluation.
    /// Incoming edges can absorb visits at a shared node without descending again.
    #[must_use]
    pub fn visits(&self) -> u64 {
        self.store.completed_below(self.id)
    }

    pub(super) fn edge_data(&self, stat: Option<usize>, certified: bool) -> EdgeData<'a, A, U> {
        let child = stat
            .and_then(|i| self.store.stats.child.get(i))
            .copied()
            .unwrap_or(NONE);
        EdgeData {
            parent: *self,
            stat,
            child,
            certified,
        }
    }

    /// Number of stored actions, including untouched and excluded ones. Takes constant time.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.store.node(self.id).map_or(0, |n| n.len as usize)
    }

    /// Number of allocated statistics slots, including any left empty by cancellation or reset.
    /// This is the length of [`Self::touched_edges`] in constant time.
    #[must_use]
    pub fn touched_count(&self) -> usize {
        self.store.node(self.id).map_or(0, |n| n.stats.len as usize)
    }

    /// Look up one action in stored order. Scans the node's action slice and reads statistics only for the first match. Includes excluded actions like [`Self::edges`].
    #[must_use]
    pub fn edge(&self, action: A) -> Option<EdgeView<'a, A, U>>
    where
        A: PartialEq,
    {
        self.edge_at(self.store.find_edge(self.id, action)? as usize)
    }

    /// Read the edge at a zero-based position in [`Self::edges`] in constant time.
    /// Use the action to identify it across evaluations, which can reorder the edges.
    #[must_use]
    pub fn edge_at(&self, index: usize) -> Option<EdgeView<'a, A, U>> {
        if index >= self.edge_count() {
            return None;
        }
        let edge = u32::try_from(index).ok()?;
        self.read_edge(
            edge,
            self.store.stat(self.id, edge),
            self.store.certified_move(self.id),
        )
    }

    fn read_edge(
        &self,
        edge: u32,
        stat: Option<usize>,
        certified: Option<u32>,
    ) -> Option<EdgeView<'a, A, U>> {
        let data = self.edge_data(stat, certified == Some(edge));
        Some(EdgeView {
            action: self.store.action(self.id, edge)?,
            prior: self.store.probability(self.id, edge),
            visits: data.visits(),
            child: (data.child != NONE).then(|| Self::new(self.store, data.child)),
            data,
        })
    }

    /// Iterates over stored actions in prior order without allocating.
    /// A shared node can include actions illegal on a particular history.
    pub fn edges(&self) -> impl Iterator<Item = EdgeView<'a, A, U>> + use<'a, A, U> {
        let node = *self;
        let len = self.store.node(self.id).map_or(0, |node| node.len);
        let certified = self.store.certified_move(self.id);
        (0..len).filter_map(move |e| node.read_edge(e, node.store.stat(node.id, e), certified))
    }

    /// Iterates only over edges with statistics slots, in order of first touch.
    /// Cancelled requests and resets can leave slots with no completed visits.
    /// Use [`Self::edges`] to include untouched actions such as a solver's unexpanded winning move.
    pub fn touched_edges(
        &self,
    ) -> impl Iterator<Item = EdgeView<'a, A, U>> + Clone + use<'a, A, U> {
        let node = *self;
        let certified = self.store.certified_move(self.id);
        self.store.touched(self.id).filter_map(move |i| {
            let e = *node.store.stats.edge.get(i)?;
            node.read_edge(e, Some(i), certified)
        })
    }
}
