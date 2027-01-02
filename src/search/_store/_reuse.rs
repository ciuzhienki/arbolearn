//! Reuse of the store between searches: resetting statistics and compacting to a subtree.

use super::{Block, Bound, Kind, NONE, Node, Priors, Stats, Store};
use crate::game::Utility;

/// Relocates a slice of one node's edge data. The action, policy, and slot arenas have independent offsets.
fn relocate<T: Copy>(src: &[T], dst: &mut Vec<T>, off: u32, len: u32) -> u32 {
    if off == NONE {
        return NONE;
    }
    let start = off as usize;
    let Some(slice) = src.get(start..start + len as usize) else {
        return NONE;
    };
    let at = u32::try_from(dst.len()).unwrap_or(NONE);
    dst.extend_from_slice(slice);
    at
}

impl<U: Utility> Stats<U> {
    fn reserve_blocks(&mut self, slots: usize, rewards: bool) {
        self.edge.reserve_exact(slots);
        self.visits.reserve_exact(slots);
        self.flight.reserve_exact(slots);
        self.q.reserve_exact(slots);
        self.child.reserve_exact(slots);
        if rewards {
            self.reward.reserve_exact(slots);
        }
    }

    /// Append only occupied slots. Initialize padding once, and keep slot numbers stable.
    fn append_block(&mut self, src: &Self, block: Block, map: &[u32], rewards: bool) -> Block {
        if block.off == NONE {
            return block;
        }
        let off = u32::try_from(self.edge.len()).unwrap_or(NONE);
        let end = self.edge.len() + (1_usize << block.class());
        let from = block.off as usize..block.off as usize + block.len as usize;
        fn append<T: Copy>(
            dst: &mut Vec<T>,
            src: &[T],
            from: std::ops::Range<usize>,
            end: usize,
            pad: T,
        ) {
            dst.extend_from_slice(src.get(from).unwrap_or_default());
            dst.resize(end, pad);
        }
        append(&mut self.edge, &src.edge, from.clone(), end, NONE);
        append(&mut self.visits, &src.visits, from.clone(), end, 0);
        append(&mut self.flight, &src.flight, from.clone(), end, 0);
        append(&mut self.q, &src.q, from.clone(), end, U::zero());
        if rewards {
            append(
                &mut self.reward,
                &src.reward,
                from.clone(),
                end,
                (U::zero(), 1.0),
            );
        }
        self.child.extend(
            src.child
                .get(from)
                .unwrap_or_default()
                .iter()
                .map(|&child| map.get(child as usize).copied().unwrap_or(NONE)),
        );
        self.child.resize(end, NONE);
        Block { off, ..block }
    }
}

impl<U: Copy> Node<U> {
    // A learned leaf may arrive already at the boundary or become the boundary after a pilot. Its first residual is counted once. The caller detaches any cancelled requests below this node.
    pub(in crate::search) fn end_prediction(&mut self, value: U, source: Kind) {
        *self = Self {
            visited: self.visited,
            bootstrap: matches!(source, Kind::Decision | Kind::Chance),
            afterstate: source == Kind::Chance,
            ..Self::new(Kind::Terminal, 0, value, self.edges, 0)
        };
    }
}

impl<A: Copy, U: Utility> Store<A, U> {
    /// Resets search statistics: every edge count and visit in flight becomes zero, every node value its evaluation, and every evaluated node unvisited; a chance node without an afterstate value stays visited with no visits. Slots, child links, keys, and bounds, which are proofs, stay, and so does the variance of a proven value.
    pub fn reset_statistics(&mut self) {
        let s = &mut self.stats;
        s.visits.iter_mut().for_each(|v| *v = 0);
        s.flight.iter_mut().for_each(|f| *f = 0);
        s.q.iter_mut().for_each(|q| *q = U::zero());
        for node in &mut self.nodes {
            match node.kind {
                // A chance node without an afterstate value has no evaluation to fall back on: it stays visited with no visits.
                Kind::Chance if !node.afterstate => {
                    node.mean = U::zero();
                    node.count = 0;
                }
                Kind::Decision | Kind::Chance => {
                    node.mean = node.eval;
                    node.count = 1;
                    node.visited = false;
                }
                Kind::Terminal if node.bootstrap => node.visited = false,
                Kind::Awaiting | Kind::Terminal => {}
            }
            debug_assert_eq!(node.pending, NONE);
        }
        self.path.clear();
        self.reset_spreads();
    }

    /// Copies the part of the graph reachable from `root` into a fresh store, in breadth-first order so that the new root and its descendants lie close together, and returns it; the new root has index 0.
    pub fn compact(&self, root: u32) -> (Self, Vec<u32>) {
        let mut out = Self::new().after(self);
        out.range = self.range;
        out.shared_bounds = self.shared_bounds;
        out.sum = self.sum;
        out.rewards = self.rewards;
        out.guard_returns = self.guard_returns;
        out.enclose = self.enclose;
        out.variance = self.variance;
        let mut map = vec![NONE; self.nodes.len()];
        let mut order = Vec::new();
        if let Some(m) = map.get_mut(root as usize) {
            *m = 0;
            order.push(root);
        }
        let (mut edges, mut slots) = (0, 0);
        let mut next = 0;
        let mut root_in_cycle = false;
        while let Some(&old) = order.get(next) {
            next += 1;
            let Some(node) = self.node(old) else {
                continue;
            };
            edges += node.len as usize;
            let block = node.stats;
            if block.off == NONE {
                continue;
            }
            slots += 1_usize << block.class();
            let from = block.off as usize..block.off as usize + block.len as usize;
            for &child in self.stats.child.get(from).unwrap_or_default() {
                root_in_cycle |= child == root;
                if let Some(m) = map.get_mut(child as usize)
                    && *m == NONE
                {
                    *m = u32::try_from(order.len()).unwrap_or(NONE);
                    order.push(child);
                }
            }
        }

        // Reachability gives the exact sizes of the main arenas without scanning discarded nodes.
        out.nodes.reserve_exact(order.len());
        out.actions.reserve_exact(edges);
        out.stats.reserve_blocks(slots, self.rewards);
        if self.bounded() {
            out.bounds
                .reserve_exact(if self.shared_bounds { 1 } else { order.len() });
        }
        let players = usize::from(U::PLAYERS);
        if self.variance {
            out.spreads.reserve_exact(order.len() * players);
        }
        for &old in &order {
            let Some(node) = self.node(old) else {
                continue;
            };
            let edges = relocate(&self.actions, &mut out.actions, node.edges, node.len);
            let slots = super::_slots::relocate(&self.slot, &mut out.slot, node.slots, node.len)
                .unwrap_or(NONE);
            let priors = match node.priors {
                Priors::Uniform(p) => Priors::Uniform(p),
                Priors::Policy(off) => {
                    Priors::Policy(relocate(&self.priors, &mut out.priors, off, node.len))
                }
                Priors::Outcomes(off) => Priors::Outcomes(relocate(
                    &self.probabilities,
                    &mut out.probabilities,
                    off,
                    node.len,
                )),
            };
            let stats = out
                .stats
                .append_block(&self.stats, node.stats, &map, self.rewards);
            // Only a cycle retains an incoming edge to this root. Other children can have stale caches if a path answer disabled proofs.
            let shared = if old == root {
                root_in_cycle
            } else {
                node.shared || (self.range.is_none() && !self.bounds.is_empty())
            };
            debug_assert_eq!(node.pending, NONE);
            out.nodes.push(Node {
                edges,
                slots,
                priors,
                stats,
                shared,
                pending: NONE,
                ..node.clone()
            });
            if (!self.shared_bounds || out.bounds.is_empty())
                && let Some(&bound) = self.bound(old)
            {
                // Stamps are local to the original store. Every retained node must refresh once.
                out.bounds.push(Bound {
                    seen: 0,
                    quiet: 0,
                    ..bound
                });
            }
            if self.variance {
                let offset = old as usize * players;
                out.spreads.extend_from_slice(
                    self.spreads
                        .get(offset..offset + players)
                        .unwrap_or_default(),
                );
            }
        }
        // The transposition table owns each full key once. The same remapping that rewrites child links discards keys outside the new graph.
        if self.table.len() == self.nodes.len() {
            out.table.reserve(order.len());
        }
        for (&key, &old) in &self.table {
            if let Some(&n) = map.get(old as usize).filter(|&&n| n != NONE) {
                out.table.insert(key, n);
            }
        }
        for (&(old, edge), results) in &self.path {
            if let Some(&n) = map.get(old as usize).filter(|&&n| n != NONE) {
                out.path.insert((n, edge), results.clone());
            }
        }
        // The order maps new indices to old ones for caller-owned data such as model handles.
        (out, order)
    }
}
