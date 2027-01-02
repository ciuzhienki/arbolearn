//! Routing a packet of visits below a node, and the tracker that allocates it at interior nodes.

use super::_store::{Kind, NONE};
use super::{Immediate, Interior, Request, RootPolicy, Search, Source, Spill};

mod _buffers;
#[cfg(test)]
mod _cycle_tests;
#[cfg(test)]
mod _deep_tests;
mod _environment;
mod _held;
mod _index;
#[cfg(test)]
mod _limit_tests;
mod _packet;
pub(super) use _buffers::Buffers;
use _packet::Branch;
use _packet::Packet;
mod _single;
#[cfg(test)]
mod _single_tests;
mod _tracker;
mod _values;
#[cfg(test)]
mod _widening_tests;

use crate::game::Step;
pub use _environment::{Classification, Environment};
pub(super) use _values::{Completed, Scope};

/// Scratch space for allocation, reused from node to node so that routing allocates nothing once it has grown.
#[derive(Debug, Default)]
pub(super) struct Scratch {
    completed: Completed,
    candidates: Vec<_index::Candidate>,
    counts: Vec<u32>,
    pub(super) chance: Vec<(u32, f64, u64)>,
    untouched: Vec<(usize, f64)>,
    units: Vec<(usize, u32)>,
}

impl<G: Environment> Search<G> {
    /// The shortest prefix containing the requested number of available decisions. Recompute on spill so an illegal, pruned or blocked prefix cannot stall the search.
    fn decision_len(&self, node: u32, at_root: bool, k: u32, blocked: &[u32]) -> u32 {
        let Some(info) = self.store.node(node) else {
            return 0;
        };
        if at_root || !self.config.progressive_widening || k >= info.len {
            return info.len;
        }
        // Leave room for distinct requests, including visits already placed before an illegal edge caused a spill. Otherwise a retry with fewer units could shrink the prefix to a single pending edge.
        let flight: u64 = self
            .store
            .touched(node)
            .filter_map(|i| self.store.stats.flight.get(i))
            .sum();
        // The initial evaluation has no outgoing selection.
        let base = crate::alloc::sqrt_width(info.count.saturating_sub(1));
        let width = base.max(flight.saturating_add(u64::from(k)));
        let width = u32::try_from(width).unwrap_or(u32::MAX);
        if blocked.is_empty() || width >= info.len {
            return width.min(info.len);
        }
        (0..info.len)
            .filter(|edge| blocked.binary_search(edge).is_err())
            .nth(width as usize - 1)
            .map_or(info.len, |edge| edge + 1)
    }

    // A depth cutoff acts like a terminal for routing. On its first visit after a reset, replay its cached prediction exactly once for the scale.
    fn queue_terminal(&mut self, stack: &[(u32, u32)], count: u32, node: u32) {
        let source = if let Some(n) = self.store.node_mut(node)
            && n.bootstrap
            && !n.visited
            && count > 0
        {
            n.visited = true;
            Source::Cached(node)
        } else {
            Source::Child
        };
        self.queue(stack, count, source);
    }

    /// Queues a result for backup once routing ends.
    fn queue(&mut self, stack: &[(u32, u32)], count: u32, source: Source<G::Utility>) {
        if count == 0 {
            return;
        }
        match self.buffers.immediate.get_mut(self.buffers.immediate_len) {
            Some(slot) => {
                slot.steps.clear();
                slot.steps.extend_from_slice(stack);
                slot.count = count;
                slot.source = source;
            }
            None => self.buffers.immediate.push(Immediate {
                steps: stack.to_vec(),
                count,
                source,
            }),
        }
        self.buffers.immediate_len += 1;
    }

    /// Whether `child` awaits an evaluation that is already requested.
    fn awaits_request(&self, child: u32) -> bool {
        self.store.node(child).is_some_and(|c| c.pending != NONE)
    }

    /// A check on the full action set stays valid until a bound changes.
    /// Never read or write its stamp for a masked root.
    fn quiet(&self, node: u32, full_support: bool) -> bool {
        full_support
            && self
                .store
                .bound(node)
                .is_some_and(|b| b.quiet == self.store.bound_epoch)
    }

    /// The child of an edge of `node`, or [`NONE`].
    pub(super) fn child_of(&self, node: u32, edge: u32) -> u32 {
        self.store
            .stat(node, edge)
            .and_then(|i| self.store.stats.child.get(i).copied())
            .unwrap_or(NONE)
    }

    fn mark_placed(&mut self, node: u32, edge: u32, placed: u32, at_root: bool) {
        // The index is looked up again: a block that moved during routing leaves `i` stale.
        if let Some(f) = self
            .store
            .stat(node, edge)
            .and_then(|i| self.store.stats.flight.get_mut(i))
        {
            *f += u64::from(placed);
        }
        if at_root {
            self.in_flight += placed;
            if let Some(r) = self.root_new.get_mut(edge as usize) {
                *r += u64::from(placed);
            }
        }
    }

    /// Sends `x` visits through the edge with statistics index `i`, the last edge on `stack`, into its existing `child`: first the visits that catch the edge up with a transposed child, then the rest by routing.
    fn descend(&mut self, i: usize, child: u32, x: u32, stack: &[(u32, u32)]) -> Branch {
        let caught = self.catch_up(i, child, x, stack);
        self.queue(stack, caught, Source::Child);
        if x == caught {
            return Branch::Done(0);
        }
        Branch::Enter(child, x - caught)
    }

    /// Stop up to `m` visits here, using the shared child's lead.
    /// The credit is `min(N(c), limit) - N_child(e) - absorbed`, floored
    /// at zero. No credit for terminals, ancestors or unvisited children.
    fn catch_up(&mut self, i: usize, child: u32, m: u32, stack: &[(u32, u32)]) -> u32 {
        if self.config.catch_up_limit == Some(0) {
            return 0;
        }
        // Only a second incoming edge can put the child ahead of this edge. A cached evaluation already consumed its own visit in this packet.
        let shared = self.store.node(child).is_some_and(|n| n.shared);
        if !shared && !cfg!(debug_assertions) {
            return 0;
        }
        let n_child = self
            .store
            .visits_in_search(child)
            .min(self.config.catch_up_limit.map_or(u64::MAX, u64::from));
        let Some(&at) = stack.last() else { return 0 };
        // Visits that ended at path-dependent terminals never reached the child.
        let sent = self
            .store
            .stats
            .visits
            .get(i)
            .copied()
            .unwrap_or(0)
            .saturating_sub(self.store.path_visits(at.0, at.1));
        // A visit absorbed on a back edge also increases the ancestor's count. Its lead can never close that way, hiding a later repetition from the path rule.
        if n_child <= sent || stack.iter().rev().any(|&(node, _)| node == child) {
            return 0;
        }
        let caught = self.buffers.absorbed.claim(at, n_child - sent, m);
        debug_assert!(
            shared || caught == 0,
            "an unshared child cannot get ahead of its parent"
        );
        caught
    }

    /// Creates or finds the child of the edge with statistics index `i` from the stepped state `s`, and returns the visits of `x` it did not place. A transposition routes into the existing node, a terminal usually absorbs every visit, a chance node without an afterstate value routes them into its outcomes, and any other new node takes one and emits its request.
    fn expand(&mut self, i: usize, x: u32, s: &G, stack: &[(u32, u32)]) -> Branch {
        let key = s.markov_key();
        if let Some(existing) = key.and_then(|k| self.store.find(k)) {
            if let Some(child) = self.store.node_mut(existing) {
                child.shared = true;
            }
            if let Some(slot) = self.store.stats.child.get_mut(i) {
                *slot = existing;
            }
            // A transposed child may bring bounds narrower than the declared range to a parent that has not seen them, as any child does through an edge with a reward.
            if self
                .store
                .bound(existing)
                .is_some_and(|b| G::PAID || self.store.range != Some((b.lo, b.hi)))
            {
                self.store.bump_bounds();
            }
            if self.awaits_request(existing) {
                if self.config.spill == Spill::Root {
                    self.hold_on(existing, stack, x);
                }
                return Branch::Done(x);
            }
            return self.descend(i, existing, x, stack);
        }
        // A transposition above needs no new slot, even at the limit.
        if self
            .config
            .node_limit
            .is_some_and(|cap| self.store.nodes.len() >= cap.max(1) as usize)
        {
            self.node_limit_hit = true;
            return Branch::Done(x);
        }
        let child = self.create(s);
        if let Some(k) = key {
            self.store.register(child, k);
        }
        if let Some(slot) = self.store.stats.child.get_mut(i) {
            *slot = child;
        }
        // A terminal absorbs the visits, and a chance node without an afterstate value routes them straight into its outcomes.
        match self.store.node(child).map(|c| c.kind) {
            Some(Kind::Terminal) => {
                // Match the capacity of a fresh model request when requested.
                // The payoff is already known, so no token or pending path is needed. Under root spill reserve the surplus for the next packet, including at a halving boundary.
                let left = if self.config.limit_new_terminals {
                    x - 1
                } else {
                    0
                };
                if self.config.spill == Spill::Root {
                    self.held += left;
                }
                self.queue(stack, x - left, Source::Child);
                return Branch::Done(left);
            }
            Some(Kind::Chance) => return Branch::Enter(child, x),
            _ => {}
        }
        let token = self.open_path(stack, child);
        if self.config.spill == Spill::Root {
            self.hold_on(child, stack, x - 1);
        }
        Branch::Request(token)
    }
}
