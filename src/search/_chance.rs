//! Chance nodes: their creation, the allocation of visits that tracks the probabilities of their outcomes, their values, and their bounds. See `docs/design/estimation.md` and `docs/design/details/bounds-algebra.md`.

#[cfg(test)]
mod _ewn;
#[cfg(test)]
mod _experiments;
#[cfg(test)]
mod _informed;
mod _interval;
#[cfg(test)]
mod _lotteries;
#[cfg(test)]
mod _retained;
#[cfg(test)]
mod _rules;
#[cfg(test)]
mod _tests;
#[cfg(test)]
mod _yahtzee;

use super::_bounds::side;
use super::_store::{Kind, NONE};
use super::{Classification, Search};
use crate::game::{Player, Utility};
use crate::search::Environment;
#[cfg(test)]
pub(super) use _rules::ChanceRule;

impl<G: Environment> Search<G> {
    /// Creates the node of a new state that no key names: a terminal, a chance node, which awaits its afterstate value if the evaluator scores afterstates, or a decision node awaiting its evaluation, whose actions the evaluation lists.
    pub(super) fn create(&mut self, s: &G) -> u32 {
        self.buffers.outcomes.clear();
        match s.classify(&mut self.buffers.outcomes) {
            Classification::Terminal(u) => self.store.push(Kind::Terminal, 0, u, &[]),
            Classification::Chance => self
                .store
                .push_chance(&self.buffers.outcomes, self.config.afterstates),
            Classification::Decision(player) => {
                self.store
                    .push(Kind::Awaiting, player, G::Utility::zero(), &[])
            }
            Classification::Pending => self.store.push(Kind::Awaiting, 0, G::Utility::zero(), &[]),
        }
    }

    /// Whether a node is a chance node.
    pub(super) fn is_chance(&self, node: u32) -> bool {
        self.store.node(node).is_some_and(|n| n.chance)
    }

    /// Excluding outcomes with zero probability leaves the original distribution intact.
    pub(super) fn conditioned_chance(&self, len: u32) -> bool {
        self.root_support_len() < len as usize
            && (0..len).any(|e| self.excluded(e) && self.store.probability(self.root, e) > 0.)
    }

    /// A proof of the full expectation does not identify a conditional expectation.
    /// Keep the former in the graph and check the remaining outcomes at the root.
    pub(super) fn chance_root_proven(&self, len: u32) -> bool {
        if !self.conditioned_chance(len) {
            return self.store.exact(self.root);
        }
        let mut positive = false;
        for edge in 0..len {
            if self.excluded(edge) || self.store.probability(self.root, edge) <= 0. {
                continue;
            }
            positive = true;
            let proof = self
                .store
                .stat(self.root, edge)
                .and_then(|i| self.store.edge_proof(i, *self.store.stats.child.get(i)?));
            if proof.is_none() {
                return false;
            }
        }
        positive
    }

    /// Appends the support edges of a chance node whose return is exact: they need no visits.
    pub(super) fn exact_outcomes_into(&self, node: u32, at_root: bool, out: &mut Vec<u32>) {
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            let (Some(&edge), Some(&child)) = (s.edge.get(i), s.child.get(i)) else {
                continue;
            };
            if self.in_support(at_root, edge) && self.store.edge_proof(i, child).is_some() {
                out.push(edge);
            }
        }
    }

    /// Allocates `k` visits among the outcomes of a chance node by largest deficit against their probabilities, renormalized over the support without the edges in `blocked`, counting completed visits and visits in flight; writes `(edge, units)` into `out` in increasing edge order.
    ///
    /// The frequencies of the outcomes then follow the probabilities at rate `1 / n` (`docs/design/allocation.md`, target trackers). Outcomes of probability zero never take a visit. Untouched edges are sorted by probability, so only the first `k` can take a unit. A root mask or severe cancellation after blocking can require a scan of the remaining support to recover its mass.
    pub(super) fn allocate_chance(
        &mut self,
        node: u32,
        at_root: bool,
        k: u32,
        blocked: &[u32],
        out: &mut Vec<(u32, u32)>,
    ) {
        out.clear();
        #[cfg(test)]
        if self.allocate_by_rule(node, at_root, k, blocked, out) {
            return;
        }
        let Some(info) = self.store.node(node) else {
            return;
        };
        let len = info.len;
        let mut scratch = self.buffers.allocation.take().unwrap_or_default();
        let open = |e: u32| self.in_support(at_root, e) && blocked.binary_search(&e).is_err();
        // (edge, probability, visits completed and in flight)
        let candidates = &mut scratch.chance;
        candidates.clear();
        let (mut mass, mut counted) = (0.0, 0_u64);
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            let (Some(&edge), Some(&visits), Some(&flight)) =
                (s.edge.get(i), s.visits.get(i), s.flight.get(i))
            else {
                continue;
            };
            let p = self.store.probability(node, edge);
            if !open(edge) || p <= 0.0 {
                continue;
            }
            mass += p;
            counted += visits + flight;
            candidates.push((edge, p, visits + flight));
        }
        let limit = k.min(len - info.stats.len);
        let mut reach_mass = 0.0;
        for e in self
            .store
            .untouched(node, len)
            .filter(|&e| open(e))
            .take(limit as usize)
        {
            let p = self.store.probability(node, e);
            if p <= 0.0 {
                break;
            }
            candidates.push((e, p, 0));
            reach_mass += p;
        }
        // The untouched edges that a unit can reach belong to the untouched mass, whatever rounding gave the node.
        let untouched_mass = if reach_mass > 0. {
            self.open_tail_mass(node, info, at_root, len, blocked)
                .max(reach_mass)
        } else {
            0.
        };
        let mass = mass + untouched_mass;
        if mass > 0.0 {
            let total = counted as f64 + f64::from(k);
            let deficits = candidates
                .iter()
                .map(|&(edge, p, n)| (edge as usize, p / mass * total - n as f64));
            self.buffers.waterfill.track_sparse(deficits, k, |edge, n| {
                out.push((u32::try_from(edge).unwrap_or(NONE), n));
            });
        }
        self.buffers.allocation = Some(scratch);
    }

    /// Recomputes the mean of a chance node from the current values of its outcomes and caches the value of each edge, as `refresh` does for a decision node.
    pub(super) fn refresh_chance(&mut self, node: u32) {
        let mut outcomes = std::mem::take(&mut self.buffers.chance_values);
        outcomes.clear();
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            let child = s.child.get(i).copied().unwrap_or(NONE);
            let visits = s.visits.get(i).copied().unwrap_or(0);
            let edge = s.edge.get(i).copied().unwrap_or(NONE);
            let p = self.store.probability(node, edge);
            if visits == 0 {
                // An exact outcome keeps its weight in the expectation without visits, as after statistics are reset.
                if self.store.edge_proof(i, child).is_some() {
                    outcomes.push((p, self.store.through(i, self.store.value(child)), 0));
                }
                continue;
            }
            let Some(value) = self.edge_value(i, node, edge, visits, child) else {
                continue;
            };
            if let Some(q) = self.store.stats.q.get_mut(i) {
                *q = value;
            }
            outcomes.push((p, value, visits));
        }
        let mean = self.chance_mean(node, &outcomes);
        #[cfg(test)]
        let mean = self
            .chance_rule_sum(node, &outcomes)
            .filter(|&sum| crate::root::finite(sum))
            .and_then(|sum| Some(sum.scaled(1. / self.store.node(node)?.count.max(1) as f64)))
            .unwrap_or(mean);
        if let Some(info) = self.store.node_mut(node) {
            info.mean = mean;
        }
        self.guard_mean(node);
        self.buffers.chance_values = outcomes;
        if self.store.bounded() {
            self.refresh_bounds(node);
        }
        if self.store.variance {
            self.refresh_spread(node);
        }
    }

    // Each recorded outcome supplies a probability, a value, and the
    // number of completed visits. An exact child may retain a value after
    // its visits are reset. Condition on the whole valued support.
    fn chance_mean(&self, node: u32, outcomes: &[(f64, G::Utility, u64)]) -> G::Utility {
        let Some(info) = self.store.node(node) else {
            return G::Utility::zero();
        };
        let base = if info.afterstate {
            info.eval
        } else {
            G::Utility::zero()
        };
        let visits: u64 = outcomes.iter().map(|o| o.2).sum();
        if visits == 0 {
            return base;
        }
        let Some(mean) = crate::root::conditional_mean(outcomes.iter().map(|&(w, q, _)| (w, q)))
        else {
            return base;
        };
        if info.afterstate {
            crate::root::with_prediction(base, mean, visits)
        } else {
            mean
        }
    }

    /// Check a newly closed coordinate only when all outcomes have children and some child still has an open box.
    fn open_outcome(&self, node: u32, player: Player) -> bool {
        self.store.touched(node).any(|i| {
            let s = &self.store.stats;
            let (Some(&edge), Some(&child)) = (s.edge.get(i), s.child.get(i)) else {
                return false;
            };
            self.store.probability(node, edge) > 0.0
                && self.store.reward(i).1 > 0.0
                && self
                    .store
                    .interval(child, player)
                    .is_some_and(|(l, u)| l < u)
        })
    }

    /// Recomputes the bounds of a chance node from its outcomes: every bound is the probability-weighted mean of the bounds of the outcomes, with outcomes that have no child at the declared range, the Star1 bound of `docs/design/details/bounds-algebra.md`. Bounds only tighten. A node whose bounds meet records one more than the longest proof of its outcomes.
    pub(super) fn refresh_chance_bounds(&mut self, node: u32) {
        if self.store.enclose {
            self.enclose_chance(node);
            return;
        }
        let Some((range_lo, range_hi)) = self.store.range else {
            return;
        };
        let Some(info) = self.store.node(node) else {
            return;
        };
        let len = info.len;
        let (mut lo, mut hi, mut mass) = (G::Utility::zero(), G::Utility::zero(), 0.0);
        let mut proof = 0;
        let mut unexpanded = false;
        let mut unresolved = false;
        for e in 0..len {
            let p = self.store.probability(node, e);
            if p <= 0.0 {
                continue;
            }
            let slot = self.store.stat(node, e);
            let child = slot
                .and_then(|i| self.store.stats.child.get(i).copied())
                .unwrap_or(NONE);
            let (l, h) = match (self.store.bound(child), slot) {
                (Some(b), Some(i)) if child != NONE => {
                    if let Some(length) = self.store.edge_proof(i, child) {
                        proof = proof.max(length);
                    } else {
                        unresolved = true;
                    }
                    // The corners move through the reward of the outcome; a discount is not negative, so they stay in order.
                    (self.store.through(i, b.lo), self.store.through(i, b.hi))
                }
                _ => {
                    unexpanded = true;
                    (range_lo, range_hi)
                }
            };
            lo = lo.plus_scaled(l, p);
            hi = hi.plus_scaled(h, p);
            mass += p;
        }
        if mass <= 0.0 {
            return;
        }
        let (lo, hi) = (lo.scaled(1.0 / mass), hi.scaled(1.0 / mass));
        let Some(&old) = self.store.bound(node) else {
            return;
        };
        // Convex combinations preserve the constant sum. Narrowing by subtraction here could exclude a later exact outcome by rounding.
        let (lo, hi, exact) = self.collect_bounds(None, |search, j| {
            let ((l, u), (old_l, old_u)) = (side(lo, hi, j), side(old.lo, old.hi, j));
            // A weighted endpoint can round just outside the previous interval.
            let (l, u) = (l.clamp(old_l, old_u), u.clamp(old_l, old_u));
            // A tiny positive weight can round an open interval to a point. Keep the previous bounds until every contributing outcome fixes this coordinate.
            if l == u
                && old_l < old_u
                && (unexpanded || (unresolved && search.open_outcome(node, j)))
            {
                (old_l, old_u)
            } else {
                (l, u)
            }
        });
        if let Some(b) = self.store.bound_mut(node) {
            b.lo = lo;
            b.hi = hi;
            if exact {
                b.proof = proof.saturating_add(1);
            }
        }
    }
}
