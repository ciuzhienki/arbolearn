//! Route one visit in place at a decision or chance node.

use super::{Branch, Environment, Interior, Kind, NONE, Request, RootPolicy, Search, Step};

impl<G: Environment> Search<G> {
    /// A halving root chooses a survivor before descending. The direct path for interior rules requires the whole support.
    pub(in crate::search) fn route_root(
        &mut self,
        room: u32,
        stack: &mut Vec<(u32, u32)>,
        requests: &mut Vec<Request<G>>,
    ) -> u32 {
        if room == 1
            && self.can_follow()
            && self.store.node(self.root).is_some_and(|n| match n.kind {
                Kind::Decision => {
                    matches!(self.spec.root, RootPolicy::Halving { .. })
                        || self.root_support_len() == n.len as usize
                }
                Kind::Chance => !self.store.bounded(),
                _ => false,
            })
        {
            return self.route_single(self.root, self.root_state.clone(), stack, requests);
        }
        self.route(self.root, room, None, stack, requests)
    }

    pub(super) fn can_follow(&self) -> bool {
        #[cfg(test)]
        if self.probe != crate::search::_experiments::Probe::Control
            || self.chance_rule != crate::search::_chance::ChanceRule::Library
        {
            return false;
        }
        !self.has_requests() && self.buffers.immediate_len == 0 && !self.store.distinct_bounds()
    }

    /// A single visit needs no sibling states along the selected line.
    pub(super) fn route_single(
        &mut self,
        start: u32,
        state: G,
        stack: &mut Vec<(u32, u32)>,
        requests: &mut Vec<Request<G>>,
    ) -> u32 {
        let prefix = stack.len();
        let unused = self.follow(start, state, stack, requests);
        if stack.len() == prefix {
            return unused;
        }
        if unused != 0 {
            // The suffix exhausted all of its legal moves. Replay the first step to retry with spill at every decision, preserving the root allocation.
            debug_assert!(
                !self.has_requests() && self.buffers.immediate_len == 0 && self.held == 0
            );
            stack.truncate(prefix);
            if self.node_limit_hit {
                return unused;
            }
            if prefix == 0 {
                return self.route(start, 1, None, stack, requests);
            }
            let Some(action) = stack
                .first()
                .and_then(|&(node, edge)| self.store.action(node, edge))
            else {
                return unused;
            };
            let mut state = self.root_state.clone();
            if state.apply(action) != Step::Legal {
                return unused;
            }
            return self.route(start, 1, Some(state), stack, requests);
        }
        for (depth, &(parent, edge)) in stack.iter().enumerate().skip(prefix).rev() {
            self.mark_placed(parent, edge, 1, depth == 0);
        }
        stack.truncate(prefix);
        0
    }

    /// Use the same allocators and scratch space as a packet. Index rules can also return a winner directly when the whole list is eligible.
    fn next_edge(
        &mut self,
        node: u32,
        at_root: bool,
        scale: impl FnOnce(u64) -> f64,
    ) -> Option<u32> {
        let info = self.store.node(node)?;
        if !info.visited {
            return None;
        }
        if info.kind == Kind::Chance && !self.store.bounded() {
            let mut units = std::mem::take(&mut self.buffers.single_units);
            self.allocate_chance(node, at_root, 1, &[], &mut units);
            let next = units.pop().map(|(edge, _)| edge);
            self.buffers.single_units = units;
            return next;
        }
        if info.kind != Kind::Decision {
            return None;
        }
        if at_root && matches!(self.spec.root, RootPolicy::Halving { .. }) {
            return self.next_halving();
        }
        // The direct path covers the entire support. A singleton has
        // no competing deficit or index, even after a reset.
        if info.len == 1 {
            return Some(0);
        }
        if at_root || !self.config.progressive_widening {
            match self.config.interior {
                Interior::Tracking
                    if info.len == 2
                        && self.config.transform == crate::search::Transform::Standardized
                        && !(at_root && self.root_uniform) =>
                {
                    if let Some(edge) = self.pair_one(node, info, scale) {
                        return Some(edge);
                    }
                }
                Interior::Puct { c, fpu, .. } => return self.index_one(node, info, c, fpu, false),
                Interior::Uct { c } => return self.index_one(node, info, c, 0.0, true),
                _ => {}
            }
        }
        let mut units = std::mem::take(&mut self.buffers.single_units);
        if self.config.interior.uses_index() {
            self.allocate_index(node, at_root, 1, &[], &[], &mut units);
        } else {
            self.allocate_tracker(node, at_root, 1, &[], &[], &mut units);
        }
        let next = units.pop().map(|(edge, _)| edge);
        self.buffers.single_units = units;
        next
    }

    /// Return with the prefix left on the stack, including the edge that expands a new child.
    fn follow(
        &mut self,
        mut node: u32,
        mut state: G,
        stack: &mut Vec<(u32, u32)>,
        requests: &mut Vec<Request<G>>,
    ) -> u32 {
        let scale = self.noise.standardizer();
        while let Some(edge) = self.next_edge(node, stack.is_empty(), scale) {
            let child = self.child_of(node, edge);
            let Some(action) = self.store.action(node, edge) else {
                break;
            };
            // Keep a parent only at a paid frontier. A latent state
            // is zero-sized and supplies its reward on resolution.
            let parent = (child == NONE && G::PAID).then(|| state.clone());
            // A path answer leaves the state unchanged. The general router handles the resulting spill or path-specific return.
            if state.apply(action) != Step::Legal {
                break;
            }
            stack.push((node, edge));
            if child == NONE {
                let Some(i) = self.store.touch(node, edge) else {
                    return 1;
                };
                if let Some(payment) = parent.and_then(|s| s.payment(action)) {
                    self.store.set_reward(i, payment);
                }
                match self.expand(i, 1, &state, stack) {
                    Branch::Done(unused) => return unused,
                    Branch::Request(token) => {
                        requests.push(Request { token, state });
                        return 0;
                    }
                    Branch::Enter(child, _) => {
                        node = child;
                        continue;
                    }
                }
            }
            // A second parent can put the child ahead. A catch-up visit ends at this edge.
            if self.store.node(child).is_some_and(|n| n.shared)
                && let Some(i) = self.store.stat(node, edge)
                && self.catch_up(i, child, 1, stack) != 0
            {
                self.queue(stack, 1, super::Source::Child);
                return 0;
            }
            node = child;
        }
        if self
            .store
            .node(node)
            .is_some_and(|n| n.kind == Kind::Terminal)
        {
            self.queue_terminal(stack, 1, node);
            return 0;
        }

        self.route(
            node,
            1,
            (!stack.is_empty()).then_some(state),
            stack,
            requests,
        )
    }
}
