//! The same survivor ordering and phase barriers for single visits and full packets.

use super::{Environment, Halving, Ranking, Search, Utility};
use crate::alloc::{eliminate, full_rounds};
use crate::search::Transform;

// Keep the best k edges at the front. Scan backwards so a discarded
// challenger or displaced winner never participates in selection again.
// Finding the worst winner costs k - 1 comparisons. Spend at most one
// input length on those scans before falling back to linear selection.
fn rank_prefix(edges: &mut [u32], k: usize, rank: impl Fn(u32, u32) -> std::cmp::Ordering) {
    if k == 0 || k >= edges.len() {
        return;
    }
    let passes = edges.len() / (k - 1).max(1);
    let (winners, rest) = edges.split_at_mut(k);
    let mut challengers = rest.iter_mut().rev();
    for _ in 0..passes {
        let Some(worst) = winners.iter_mut().max_by(|a, b| rank(**a, **b)) else {
            return;
        };
        let Some(better) = challengers.find(|e| rank(**e, *worst).is_lt()) else {
            return;
        };
        std::mem::swap(worst, better);
    }
    let left = challengers.len();
    if left > 0
        && let Some(prefix) = edges.get_mut(..k + left)
    {
        prefix.select_nth_unstable_by(k, |&a, &b| rank(a, b));
    }
}

impl Halving {
    fn quota(&self) -> u32 {
        // After the last phase, the survivors share the rest of the budget.
        self.phases.get(self.phase).map_or(u32::MAX, |&(_, q)| q)
    }

    /// Return the per-edge quota and the number of units that can still
    /// be assigned in this phase. A cancellation reopens an admission.
    fn limits(&self, packet: u32, count: impl Fn(u32) -> u32) -> (u32, u32) {
        let Some((width, before)) = self.admission else {
            return (self.quota(), packet);
        };
        let mut open = width as u32;
        let mut catch_up = 0_u32;
        for &e in &self.survivors {
            let n = count(e);
            if n > before {
                open = open.saturating_sub(1);
            } else if n < before && self.saturated.get(e as usize) == Some(&false) {
                // Any lagging edges reach the old quota before a new slot is awarded.
                catch_up = catch_up.saturating_add(before - n);
            }
        }
        let available = if open > 0 {
            open.saturating_add(catch_up)
        } else {
            0
        };
        (before + 1, packet.min(available))
    }

    // Find the highest affordable level, the edges tied there, and
    // how many may receive another unit. Most packets fit entirely
    // on the current minima and need no search for a higher level.
    fn equalize(&mut self, quota: u32, packet: u32, count: impl Fn(u32) -> u32) -> (u32, usize) {
        let active = self
            .survivors
            .iter()
            .copied()
            .filter(|&e| self.saturated.get(e as usize) == Some(&false));
        let mut level = quota;
        self.tied.clear();
        for e in active.clone() {
            let n = count(e);
            if n < level {
                level = n;
                self.tied.clear();
            }
            if n == level && n < quota {
                self.tied.push(e);
            }
        }
        if self.tied.is_empty() {
            return (quota, 0);
        }
        if packet as usize <= self.tied.len() {
            return (level, packet as usize);
        }
        level = full_rounds(active.clone().map(&count), quota, packet);
        self.tied.clear();
        let mut tail = packet;
        for e in active {
            if let Some(extra) = level.checked_sub(count(e)) {
                tail -= extra;
                self.tied.push(e);
            }
        }
        (level, if level == quota { 0 } else { tail as usize })
    }

    /// Fill the smallest count first. A score matters only at a tie.
    fn next(&self, order: Ranking, count: impl Fn(u32) -> u32) -> Option<u32> {
        let (quota, available) = self.limits(1, &count);
        if available == 0 {
            return None;
        }
        self.survivors
            .iter()
            .copied()
            .filter_map(|e| {
                let n = count(e);
                (n < quota && self.saturated.get(e as usize) == Some(&false)).then_some((e, n))
            })
            .min_by(|&(a, n), &(b, m)| {
                n.cmp(&m)
                    .then_with(|| order.rank(&self.base, &self.values, a, b))
            })
            .map(|(e, _)| e)
    }

    /// Advance only at a drained barrier. If nothing fits at unlimited quota, every survivor is saturated.
    fn advance(&mut self, order: Ranking, reconsider: bool, count: impl Fn(u32) -> u32) -> bool {
        let rank = |a, b| order.rank(&self.base, &self.values, a, b);
        if let Some((width, _)) = self.admission.take() {
            // The winners lead by one visit. If some slots could not be filled, use the usual score order for the remaining ties.
            eliminate(&mut self.survivors, width, |a, b| {
                count(b).cmp(&count(a)).then_with(|| rank(a, b))
            });
            return true;
        }
        let before = self.quota();
        self.phase += 1;
        if let Some(&(width, _)) = self.phases.get(self.phase) {
            if reconsider && width > 1 && width < self.survivors.len() {
                self.admission = Some((width, before));
            } else {
                eliminate(&mut self.survivors, width, rank);
            }
        }
        self.phase <= self.phases.len()
    }
}

impl<G: Environment> Search<G> {
    fn score_survivors(&self, h: &mut Halving) -> Ranking {
        self.score_visited(h).unwrap_or_else(|| {
            self.write_root_values(h.survivors.iter().copied(), &mut h.completed, &mut h.values)
        })
    }

    // Halving always has a u32 budget, even when the graph has accumulated more visits through reuse.
    fn new_count(&self, edge: u32) -> u32 {
        u32::try_from(self.root_new.get(edge as usize).copied().unwrap_or(0)).unwrap_or(u32::MAX)
    }

    // When an entire shortlist has fixed returns, visits can fill
    // whole rounds without scoring any intermediate tie. The last
    // partial round and every admission still need live scores.
    pub(in crate::search) fn fixed_rounds(&self, fixed: impl Fn(u32) -> bool) -> Option<u32> {
        let h = self.halving.as_deref()?;
        if h.admission.is_some() || h.survivors.is_empty() {
            return None;
        }
        let mut total = 0_u64;
        let mut high = 0_u32;
        for &edge in &h.survivors {
            let count = self.new_count(edge);
            if count == 0 || *h.saturated.get(edge as usize)? || !fixed(edge) {
                return None;
            }
            total += u64::from(count);
            high = high.max(count);
        }
        let width = h.survivors.len() as u64;
        let level = ((total + u64::from(self.remaining())) / width).min(u64::from(h.quota()));
        if level < u64::from(high) {
            return None;
        }
        u32::try_from(level * width - total).ok()
    }

    // A zero count is not enough after reuse, cancellation or a cycle. If
    // every touched edge has a new root visit, every zero-count survivor
    // gets the same missing Q. Keep non-finite inputs on the full path:
    // a shared NaN would fail the equality test in Ranking::compare.
    fn first_unvisited(&self, h: &Halving) -> Option<u32> {
        let root = self.store.node(self.root)?;
        if root.stats.len as usize >= h.survivors.len()
            || self.store.distinct_bounds()
            || !root.eval.of(root.player).is_finite()
            || self.store.range.is_some_and(|(lo, hi)| {
                !lo.of(root.player).is_finite() || !hi.of(root.player).is_finite()
            })
        {
            return None;
        }
        let stats = &self.store.stats;
        for i in self.store.touched(self.root) {
            if self.new_count(*stats.edge.get(i)?) == 0
                || !stats.q.get(i)?.of(root.player).is_finite()
            {
                return None;
            }
        }
        // Zero scale compares the stored draws alone, including edge ties.
        // A positive minimum or an empty set still needs normal processing.
        let order = Ranking::new(Transform::Standardized, 0.);
        h.next(order, |e| self.new_count(e))
            .filter(|&e| self.new_count(e) == 0)
    }

    /// A single visit has no partial packet. Read the placed counts without touching the units buffer.
    pub(in crate::search) fn next_halving(&mut self) -> Option<u32> {
        let h = self.halving.as_deref()?;
        // Every other visit between two finalists has a unique destination.
        if h.admission.is_none()
            && let &[a, b] = h.survivors.as_slice()
        {
            let (na, nb) = (self.new_count(a), self.new_count(b));
            let next = if na < nb { a } else { b };
            if na != nb && na.min(nb) < h.quota() && h.saturated.get(next as usize) == Some(&false)
            {
                return Some(next);
            }
        }
        if h.phase == 0
            && h.admission.is_none()
            && self.config.transform == Transform::Standardized
            && let Some(edge) = self.first_unvisited(h)
        {
            return Some(edge);
        }
        let mut h = self.halving.take()?;
        let order = self.score_survivors(&mut h);
        let next = loop {
            let edge = h.next(order, |e| self.new_count(e));
            if edge.is_some()
                || self.in_flight > 0
                || !h.advance(order, self.config.reconsider, |e| self.new_count(e))
            {
                break edge;
            }
        };
        self.halving = Some(h);
        next
    }

    /// Distribute a packet up to the next phase barrier. Sort edges to keep request order independent of the rankings.
    pub(in crate::search) fn allocate_halving(&mut self, k: u32, out: &mut Vec<(u32, u32)>) {
        out.clear();
        if k == 1 {
            if let Some(next) = self.next_halving() {
                out.push((next, 1));
            }
            return;
        }
        let Some(h) = &self.halving else {
            return;
        };
        // A packet of whole rounds from a common count does not need Q, the noise estimate, or tie breaking. Never cross an elimination barrier.
        let width = h.survivors.len() as u32;
        if h.admission.is_none() && width > 0 && k >= width && k.is_multiple_of(width) {
            let rounds = k / width;
            let quota = h.quota();
            if let Some(&n) = h
                .survivors
                .first()
                .and_then(|&e| self.root_new.get(e as usize))
                && n.saturating_add(u64::from(rounds)) <= u64::from(quota)
                && h.survivors.iter().all(|&e| {
                    self.root_new.get(e as usize) == Some(&n)
                        && h.saturated.get(e as usize) == Some(&false)
                })
            {
                out.extend(h.survivors.iter().map(|&e| (e, rounds)));
                out.sort_unstable_by_key(|&(e, _)| e);
                return;
            }
        }
        if let Some(mut h) = self.halving.take() {
            self.allocate_scored(&mut h, k, out);
            self.halving = Some(h);
        }
    }

    pub(super) fn allocate_scored(&self, h: &mut Halving, k: u32, out: &mut Vec<(u32, u32)>) {
        if k == 0 {
            return;
        }
        let order = self.score_survivors(h);
        let count = |e| self.new_count(e);
        loop {
            let (quota, packet) = h.limits(k, count);
            if packet != 0 {
                let (level, tail) = h.equalize(quota, packet, count);
                rank_prefix(&mut h.tied, tail, |a, b| {
                    order.rank(&h.base, &h.values, a, b)
                });
                if tail == packet as usize {
                    h.tied.truncate(tail);
                }
                for (i, e) in h.tied.drain(..).enumerate() {
                    let extra = level - count(e) + u32::from(i < tail);
                    if extra != 0 {
                        out.push((e, extra));
                    }
                }
            }
            if !out.is_empty()
                || self.in_flight > 0
                || !h.advance(order, self.config.reconsider, count)
            {
                break;
            }
        }
        out.sort_unstable_by_key(|&(e, _)| e);
    }
}
