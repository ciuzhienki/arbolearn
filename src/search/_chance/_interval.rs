//! Exact normalization for chance bounds on games that certify real
//! returns. Do not multiply already rounded endpoint sums by 1 / mass.
use super::*;
use crate::root::MeanBounds;

impl<G: Environment> Search<G> {
    pub(super) fn enclose_chance(&mut self, node: u32) {
        let (Some(range), Some(&old), Some(info)) = (
            self.store.range,
            self.store.bound(node),
            self.store.node(node),
        ) else {
            return;
        };
        let len = info.len;
        let mut proof = 0;
        let (lo, hi, closed) = self.collect_bounds(None, |s, player| {
            let (lo, hi) = side(range.0, range.1, player);
            let mut mean = MeanBounds::new();
            for edge in 0..len {
                let p = s.store.probability(node, edge);
                if p <= 0. {
                    continue;
                }
                let mut bounds = (lo, hi);
                if let Some(i) = s.store.stat(node, edge)
                    && let Some(&child) = s.store.stats.child.get(i)
                    && let Some((l, h)) = s.store.edge_interval(i, child, player)
                {
                    bounds = (l.clamp(lo, hi), h.clamp(lo, hi));
                    if player == 0
                        && let Some(n) = s.store.edge_proof(i, child)
                    {
                        proof = proof.max(n);
                    }
                }
                mean.add(p, bounds);
            }
            let previous = side(old.lo, old.hi, player);
            let (l, h) = mean.finish().unwrap_or(previous);
            (l.max(previous.0), h.min(previous.1))
        });
        if let Some(b) = self.store.bound_mut(node) {
            b.lo = lo;
            b.hi = hi;
            if closed {
                b.proof = proof.saturating_add(1);
            }
        }
    }
}
