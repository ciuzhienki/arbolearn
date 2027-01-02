//! Sufficient conditions for a fixed decision under UCT, PUCT, and sequential halving.

use super::Ranking;
use crate::game::Step;
use crate::search::_route::Scope;
use crate::search::_store::Kind;
use crate::search::{Environment, RootPolicy, Search, Transform};
use std::cmp::Reverse;

impl<G: Environment> Search<G> {
    // One path spends one unit of budget even if it crosses the root several times. Every crossing updates the edge counts. An unexplored edge can introduce the first cycle.
    fn root_may_recur(&self) -> bool {
        !G::KEYS_ARE_ACYCLIC && self.root_state.markov_key().is_some()
    }

    /// Whether the remaining budget can no longer change the played action.
    pub(in crate::search) fn decided(&self) -> bool {
        if self.spec.budget.is_none() {
            return false;
        }
        // With bounds, the remaining visits may still prove the leader no better than a rival and prune it, or free an action that bounds prune now, so no count of visits settles the decision.
        if !self.config.stop_when_decided || self.is_chance(self.root) || self.store.bounded() {
            return false;
        }
        if self.spec.root != RootPolicy::Interior {
            return self.config.lower_bound.is_none() && self.halving_decided();
        }
        if !self.config.interior.uses_index() {
            return false;
        }
        let remaining = u64::from(self.remaining());
        let below_share = |visits, most| {
            self.config
                .lower_bound
                .is_none_or(|rule| rule.below_share(visits, most))
        };
        // Skip the scan if even a unanimous leader could lose or face a rival eligible for the lower-bound comparison.
        if self.root_support > 1 {
            let placed = self
                .store
                .completed_below(self.root)
                .saturating_add(u64::from(self.in_flight));
            if placed < remaining || !below_share(remaining, placed) {
                return false;
            }
        }
        // The strongest rival is the only one that needs the remaining budget. Held visits never count as placed.
        let stats = &self.store.stats;
        let ranks = self.store.touched(self.root).filter_map(|i| {
            let edge = *stats.edge.get(i)?;
            let visits = *stats.visits.get(i)?;
            if self.excluded(edge) {
                return None;
            }
            let pending = self.placed_in_flight(edge);
            Some((visits + u64::from(pending), Reverse(edge)))
        });
        let empty = (0, Reverse(u32::MAX));
        let Some((_, (lead, Reverse(edge)), rival)) =
            crate::root::first_with_rival(ranks, empty, |&rank| rank)
        else {
            return false;
        };
        if lead == 0 || self.root_support == 1 {
            return lead > 0;
        }
        let gap = lead - rival.0;
        let fixed = if gap != remaining {
            gap > remaining
        } else if rival.0 == 0 {
            // A zero-visit rival can also be an untouched edge. Only a lower index wins a tie.
            (0..edge).all(|e| self.excluded(e))
        } else {
            Reverse(edge) > rival.1
        };
        // A fixed lead guarantees `rival.0 + remaining <= lead`, so the addition fits. A rival below the current threshold even with every remaining visit can never qualify.
        fixed && !self.root_may_recur() && below_share(rival.0 + remaining, lead)
    }

    fn halving_decided(&self) -> bool {
        let Some(h) = &self.halving else {
            return false;
        };
        if self.in_flight != 0 || self.total_new == 0 || h.admission.is_some() {
            return false;
        }
        if let &[only] = h.survivors.as_slice() {
            return h.phase == 0 && self.root_new.get(only as usize).is_some_and(|&n| n > 0);
        }
        if self.config.transform == Transform::Gumbel && self.dominates_all_completions() {
            return true;
        }
        let &[a, b] = h.survivors.as_slice() else {
            return false;
        };
        let Some(&(2, quota)) = h.phases.get(h.phase) else {
            return false;
        };
        self.final_pair(a, b, u64::from(quota))
            .is_some_and(|winner| self.played_edge() == Some(winner))
    }

    /// Bound every future normalized score in `[base, base + max_scale]`. Each simulation can add at most one to the largest count if the root cannot recur. Require finite, nonnegative scales.
    fn dominates_all_completions(&self) -> bool {
        let Some(h) = &self.halving else { return false };
        let sigma = self.config.sigma;
        if self.root_may_recur() || sigma.c_visit < 0. || sigma.c_scale < 0. {
            return false;
        }
        let Some(&leader) = h.survivors.iter().max_by(|&&a, &&b| {
            h.base
                .get(a as usize)
                .copied()
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&h.base.get(b as usize).copied().unwrap_or(f64::NEG_INFINITY))
        }) else {
            return false;
        };
        let Some(&lower) = h.base.get(leader as usize) else {
            return false;
        };
        let Some(&count) = self.root_new.get(leader as usize) else {
            return false;
        };
        if count == 0 || !lower.is_finite() || h.saturated.get(leader as usize) != Some(&false) {
            return false;
        }
        let remaining = u64::from(self.remaining());
        let Some(max_count) = self
            .max_root_visits()
            .and_then(|n| n.checked_add(remaining))
        else {
            return false;
        };
        let bonus = sigma.scale_wide(max_count);
        if !bonus.is_finite() {
            return false;
        }
        // Include eliminated candidates, since the final report still ranks them.
        let mut rival = 0;
        for (i, &candidate) in h.candidate.iter().enumerate() {
            if !candidate || i == leader as usize {
                continue;
            }
            let Some(&base) = h.base.get(i) else {
                return false;
            };
            if !base.is_finite() || lower <= base + bonus {
                return false;
            }
            rival = rival.max(self.root_new.get(i).copied().unwrap_or(u64::MAX));
        }
        if count < rival {
            return false;
        }
        // Even if the leader blocks, no completion could overtake it.
        if count >= rival.saturating_add(remaining) {
            return true;
        }
        // Packets visit edges in index order. An earlier rival can hit the node limit partway through its share and cancel the leader's turn.
        if self.config.node_limit.is_some() && h.survivors.iter().any(|&e| e < leader) {
            return false;
        }
        // The leader wins each equal-count allocation and survives every elimination, provided it can absorb every assigned unit.
        self.accepts_every_visit(leader)
    }

    fn accepts_every_visit(&self, leader: u32) -> bool {
        let child = self.child_of(self.root, leader);
        let Some(n) = self.store.node(child) else {
            return false;
        };
        if n.kind == Kind::Terminal {
            return true;
        }
        if n.kind != Kind::Decision || !n.visited || n.len != n.stats.len {
            return false;
        }
        if !(0..n.len).all(|e| {
            self.store
                .node(self.child_of(child, e))
                .is_some_and(|reply| reply.kind == Kind::Terminal)
        }) {
            return false;
        }
        // Another history can have populated every terminal reply, even through a shared ancestor that advancing the root discarded.
        let Some(action) = self.store.action(self.root, leader) else {
            return false;
        };
        let mut state = self.root_state.clone();
        match state.apply(action) {
            Step::Illegal => false,
            Step::Terminal(_) => true,
            // An illegal move leaves this copy unchanged. Stop at the first usable reply, including a path-only terminal.
            Step::Legal => (0..n.len).any(|e| {
                self.store
                    .action(child, e)
                    .is_some_and(|reply| state.apply(reply) != Step::Illegal)
            }),
        }
    }

    /// Both finalists lead all eliminated actions at the last complete round.
    /// The higher score then wins either the tie or the sole remaining visit.
    /// Terminal edges accept their entire quotas without another evaluation.
    fn final_pair(&self, a: u32, b: u32, quota: u64) -> Option<u32> {
        let h = self.halving.as_ref()?;
        let stats = &self.store.stats;
        let finish = |edge: u32| {
            let placed = *self.root_new.get(edge as usize)?;
            let i = self.store.stat(self.root, edge)?;
            let child = *stats.child.get(i)?;
            if placed == 0
                || self.excluded(edge)
                || *h.saturated.get(edge as usize)?
                || self.store.node(child)?.kind != Kind::Terminal
                || self.store.path_visits(self.root, edge) != 0
            {
                return None;
            }
            let extra = quota.checked_sub(placed)?;
            let visits = stats.visits.get(i)?.checked_add(extra)?;
            // With no path results a visited terminal always returns
            // the same reward and discounted utility, at any quota.
            debug_assert_eq!(
                self.edge_value(i, self.root, edge, visits, child),
                stats.q.get(i).copied()
            );
            Some((extra, visits, i))
        };
        let (da, na, ia) = finish(a)?;
        let (db, nb, ib) = finish(b)?;
        let remaining = u64::from(self.remaining()).checked_sub(da + db)?;
        if remaining > 1
            || self
                .root_new
                .iter()
                .enumerate()
                .any(|(e, &n)| e != a as usize && e != b as usize && n >= quota)
        {
            return None;
        }
        // A partial round allocates the last visit without the readout cap.
        let scope = if remaining == 1 {
            Scope::Root
        } else {
            Scope::Readout
        };
        let (scale, q) = self.halving_values(scope, na.max(nb))?;
        let (qa, qb) = (q(ia)?, q(ib)?);
        if !scale.is_finite() || !qa.is_finite() || !qb.is_finite() {
            return None;
        }
        let order = Ranking::new(self.config.transform, scale);
        Some(if order.compare(&h.base, (a, qa), (b, qb)).is_gt() {
            a
        } else {
            b
        })
    }
}
