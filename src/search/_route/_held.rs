//! Visits held under [`crate::search::Spill::Root`]: counted in flight on the path of the request they met until it resolves, and returned unplaced to the driver (`docs/design/allocation.md`, support and capacities).

use super::super::Search;
use crate::search::Environment;

impl<G: Environment> Search<G> {
    /// The visits in flight through an edge, held ones included.
    pub(in crate::search) fn flight_of(&self, node: u32, edge: u32) -> u64 {
        self.store
            .stat(node, edge)
            .and_then(|i| self.store.stats.flight.get(i).copied())
            .unwrap_or(0)
    }

    /// Under [`crate::search::Spill::Root`], counts `x` visits in flight on every edge of `path` and records them with the request in flight at `leaf`, which removes them when it resolves; the visits return to the driver unplaced.
    pub(in crate::search) fn hold_on(&mut self, leaf: u32, path: &[(u32, u32)], x: u32) {
        if x == 0 {
            return;
        }
        let Some(slot) = self
            .store
            .node(leaf)
            .and_then(|n| self.paths.get_mut(n.pending as usize))
        else {
            return;
        };
        for &(n, e) in path {
            if let Some(f) = self
                .store
                .stat(n, e)
                .and_then(|i| self.store.stats.flight.get_mut(i))
            {
                *f += u64::from(x);
            }
            slot.held.push((n, e, x));
        }
        self.held += x;
    }

    /// Removes the visits held with a request from the edges they were counted on.
    pub(in crate::search) fn release_held(&mut self, held: &[(u32, u32, u32)]) {
        for &(n, e, x) in held {
            if let Some(f) = self
                .store
                .stat(n, e)
                .and_then(|i| self.store.stats.flight.get_mut(i))
            {
                *f = f.saturating_sub(u64::from(x));
            }
        }
    }
}
