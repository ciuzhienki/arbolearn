//! Fix a bootstrap boundary without discarding the search that measured it.

use super::*;
use crate::search::StopReason;

// Both clocks run from the original root. Advancing through the last
// decision can leave a chance node with zero decisions and outcomes to draw.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Horizon {
    pub(crate) transitions: Option<u32>,
    pub(crate) decisions: Option<u32>,
}

impl Horizon {
    pub(super) fn advance(&mut self, decision: bool) {
        self.transitions = self.transitions.map(|n| n.saturating_sub(1));
        if decision {
            self.decisions = self.decisions.map(|n| n.saturating_sub(1));
        }
    }
}

impl<H: Clone, A: Copy + Eq + Debug, U: Utility> ModelSearch<H, A, U> {
    #[cfg(feature = "rl")]
    pub(crate) fn set_initial_limits(&mut self, horizon: Horizon) {
        self.horizon = horizon;
    }

    fn decisions_on(&self, steps: &[(u32, u32)]) -> usize {
        // Every live chance node owns at least one probability. If there
        // are none, every step on every outstanding path leaves a decision.
        if self.core.store.probabilities.is_empty() {
            return steps.len();
        }
        steps
            .iter()
            .filter(|&&(n, _)| !self.core.is_chance(n))
            .count()
    }

    #[cfg(feature = "rl")]
    pub(crate) fn decision_depth(&self, token: Token) -> Option<std::num::NonZeroUsize> {
        let path = self.core.paths.get(token.index as usize)?;
        std::num::NonZeroUsize::new(self.decisions_on(&path.steps))
    }

    // Only count decisions on paths that can have reached the limit.
    // Draw all intervening outcomes, even across consecutive afterstates.
    pub(super) fn at_cutoff(&self, steps: &[(u32, u32)], child: &Prediction<H, A, U>) -> bool {
        self.horizon
            .transitions
            .is_some_and(|n| steps.len() >= n as usize)
            || self.horizon.decisions.is_some_and(|n| {
                steps.len() >= n as usize
                    && matches!(child, Prediction::Decision { .. })
                    && self.decisions_on(steps) >= n as usize
            })
    }

    /// Limit further search to the deepest prediction already reached.
    ///
    /// Pause at a drained visit boundary, call this once, then resume the
    /// same schedule. All completed visits, predictions and root allocation
    /// decisions still count. As in [`Self::new_with_horizon`], each chance
    /// or decision edge adds one level. Live predictions on the last level
    /// become fixed bootstrap values and release their handles through
    /// [`Self::take_released`]. True terminals remain terminal.
    ///
    /// Returns the new depth from the current root. Without a resolved
    /// child this leaves any existing limit alone and returns `None`.
    /// Cached predictions count even after a statistics reset. Cancelled
    /// requests without predictions do not count. The limit can only
    /// decrease, including when advancing to a child. A tighter boundary
    /// allows another routing attempt after [`StopReason::NodeLimit`].
    /// The next visit may now finish without allocating a node. The
    /// configured node limit and all other stop reasons remain in force.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotDrained`] without changing the search if a
    /// visit or request is still in flight.
    pub fn freeze_horizon(&mut self) -> Result<Option<NonZeroU32>, Error> {
        if !self.drained() {
            return Err(Error::NotDrained);
        }
        let store = &mut self.core.store;
        let mut layer = vec![self.core.root];
        let mut next = Vec::new();
        let mut depth = 0u32;
        // Model predictions form a tree. Walk the links, including
        // resolved edges with reset counts, without recursing on depth.
        loop {
            for &node in &layer {
                for i in store.touched(node) {
                    if let Some(&child) = store.stats.child.get(i)
                        && store.node(child).is_some_and(|n| n.kind != Kind::Awaiting)
                    {
                        next.push(child);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            std::mem::swap(&mut layer, &mut next);
            next.clear();
            depth += 1;
        }
        let Some(depth) = NonZeroU32::new(depth) else {
            return Ok(None);
        };
        if self.horizon.transitions == Some(depth.get()) {
            return Ok(Some(depth));
        }
        let mut detached = false;
        for id in layer {
            if let Some(node) = store.node_mut(id)
                && matches!(node.kind, Kind::Decision | Kind::Chance)
            {
                // Any touched edge here can only lead to an unresolved
                // leaf. Reclaim such slots against the node budget.
                detached |= node.stats.len != 0;
                node.end_prediction(node.eval, node.kind);
                if let Some(handle) = self.handles.get_mut(id as usize).and_then(Option::take) {
                    self.released.push(handle);
                }
            }
        }
        if detached {
            self.handles = self.compact_handles(self.core.root);
        }
        self.horizon.transitions = Some(depth.get());
        self.core.node_limit_hit = false;
        if self.core.finished == Some(StopReason::NodeLimit) {
            self.core.finished = None;
        }
        Ok(Some(depth))
    }

    pub(super) fn compact_handles(&mut self, root: u32) -> Vec<Option<H>> {
        let (store, order) = self.core.store.compact(root);
        self.core.store = store;
        order
            .into_iter()
            .map(|old| self.handles.get_mut(old as usize).and_then(Option::take))
            .collect()
    }
}
