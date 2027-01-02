//! PUCT and UCT by water-filling.

use crate::alloc::Index;
use crate::game::Utility;
use crate::search::_bounds::side;
use crate::search::_store::{NONE, Node};
use crate::search::{Environment, Interior, Search};

/// One eligible edge with its frozen value and counts.
#[derive(Clone, Copy, Debug)]
pub(in crate::search) struct Candidate {
    edge: u32,
    q: f64,
    prior: f64,
    visits: u64,
    flight: u64,
}

fn index(uct: bool, c: f64, fpu: f64, parent: f64) -> Index {
    if uct {
        Index::uct(c, parent.ln())
    } else {
        Index::puct(c, parent, fpu)
    }
}

impl Candidate {
    #[inline]
    fn marginal(&self, rule: Index, loss: Option<f64>, t: u32) -> f64 {
        let n = self.visits + self.flight;
        let Some(loss) = loss else {
            return rule.score(self.q, self.prior, n, t);
        };
        let score = |t: u32| {
            let pending = self.flight + u64::from(t);
            let q = if pending == 0 {
                self.q
            } else if self.visits == 0 {
                loss
            } else {
                crate::root::combine(self.q, self.visits as f64, loss, pending as f64)
            };
            rule.score(q, self.prior, n, t)
        };
        let current = score(t);
        if t > 0 && loss > self.q {
            // An optimistic pending value can make the sequence rise
            // before it falls. Water filling needs the running minimum,
            // attained at an endpoint. See design/details/water-filling.
            let first = score(0);
            if current.total_cmp(&first).is_gt() {
                return first;
            }
        }
        current
    }
}

impl<G: Environment> Search<G> {
    /// With no visits in flight the parent count is known before scanning the children. Score visited edges as we go, then the first untouched edge using the final visited prior mass.
    ///
    /// Return to the packet allocator if a reset or cancellation left an unvisited slot. Such a slot may already have an exact value.
    pub(super) fn index_one(
        &self,
        node: u32,
        info: &Node<G::Utility>,
        c: f64,
        fpu: f64,
        uct: bool,
    ) -> Option<u32> {
        if info.stats.len == 0 {
            return (info.len != 0).then_some(0);
        }
        // Only unvisited UCT edges can score +infinity. A reset or
        // cancellation can leave an earlier zero-count slot.
        if uct
            && info.stats.len < info.len
            && !self
                .store
                .stats
                .visits
                .get(self.store.touched(node))?
                .contains(&0)
        {
            return self.store.untouched(node, info.len).next();
        }
        let rule = index(uct, c, fpu, info.count as f64);
        let player = info.player;
        let common = self.store.range.map(|(lo, hi)| side(lo, hi, player));
        let distinct = self.store.distinct_bounds();
        let uniform = info.uniform_prior();
        let stats = &self.store.stats;
        let mut prior_mass = 0.0;
        let mut best = (NONE, f64::NEG_INFINITY);
        let mut consider = |edge: u32, score: f64| {
            if score.total_cmp(&best.1).then(best.0.cmp(&edge)).is_gt() {
                best = (edge, score);
            }
        };
        // The three parallel arrays span the same block. Check each slice once before entering the hot loop.
        let slots = self.store.touched(node);
        let visits = stats.visits.get(slots.clone())?;
        let edges = stats.edge.get(slots.clone())?;
        let values = stats.q.get(slots.clone())?;
        for (i, ((&visits, &edge), q)) in slots.zip(visits.iter().zip(edges).zip(values)) {
            if visits == 0 {
                return None;
            }
            debug_assert_eq!(stats.flight.get(i), Some(&0));
            let interval = if distinct {
                self.store.edge_interval(i, *stats.child.get(i)?, player)
            } else {
                common
            };
            let q = q.of(player);
            let q = interval.map_or(q, |(w, b)| q.clamp(w, b));
            if q.is_nan() {
                return None;
            }
            let prior = if uct {
                0.
            } else {
                let p = uniform.unwrap_or_else(|| self.store.prior(node, edge));
                prior_mass += p;
                p
            };
            let score = rule.score(rule.scaled(q), prior, visits, 0);
            consider(edge, score);
        }
        if info.stats.len < info.len {
            let edge = self.store.untouched(node, info.len).next()?;
            let score = if uct {
                f64::INFINITY
            } else {
                let q = rule.first(self.store.value(node).of(player), prior_mass);
                rule.score(q, self.store.prior(node, edge), 0, 0)
            };
            consider(edge, score);
        }
        (best.0 != NONE).then_some(best.0)
    }

    /// Allocates `k` visits in increasing edge order. Blocked edges take nothing and illegal edges leave the support.
    ///
    /// Both rules freeze the parent count and values for a packet. The first scores of untouched edges decrease in prior order under PUCT and tie at infinity under UCT, so only the first `k` can take a unit.
    pub(in crate::search) fn allocate_index(
        &mut self,
        node: u32,
        at_root: bool,
        k: u32,
        blocked: &[u32],
        illegal: &[u32],
        out: &mut Vec<(u32, u32)>,
    ) {
        out.clear();
        let uct = matches!(self.config.interior, Interior::Uct { .. });
        let (c, fpu, loss) = match self.config.interior {
            Interior::Puct { c, fpu, loss } => (c, fpu, loss),
            Interior::Uct { c } => (c, 0.0, None),
            Interior::Tracking | Interior::Regularized => return,
        };
        #[cfg(test)]
        if self.probe.alternate_index() {
            assert!(!uct && !at_root && k == 1 && blocked.is_empty() && illegal.is_empty());
            out.push((self.probe_index(node, c), 1));
            return;
        }
        let Some(info) = self.store.node(node) else {
            return;
        };
        let len = self.decision_len(node, at_root, k, blocked);
        if k == 1
            && len == info.len
            && self.support_len(at_root, len) == len as usize
            && blocked.is_empty()
            && illegal.is_empty()
            && self.buffers.immediate_len == 0
            && !self.has_requests()
            && let Some(edge) = self.index_one(node, info, c, fpu, uct)
        {
            out.push((edge, 1));
            return;
        }
        let (player, count) = (info.player, info.count);
        let parent = self.store.value(node).of(player);
        // The scratch moves out by its pointer, so that a node of routing copies none of its buffers.
        let mut scratch = self.buffers.allocation.take().unwrap_or_default();
        let candidates = &mut scratch.candidates;
        candidates.clear();
        let s = &self.store.stats;
        let (mut flight_total, mut visited_prior) = (0_u64, 0.0);
        // Values not yet known are NaN until the value of unvisited edges is.
        for i in self.store.touched(node) {
            let (Some(&edge), Some(&visits), Some(&flight), Some(q)) =
                (s.edge.get(i), s.visits.get(i), s.flight.get(i), s.q.get(i))
            else {
                continue;
            };
            flight_total += flight;
            if edge >= len
                || !self.in_support(at_root, edge)
                || illegal.binary_search(&edge).is_ok()
            {
                continue;
            }
            let prior = if uct {
                0.0
            } else {
                self.search_prior(node, edge, at_root)
            };
            let child = s.child.get(i).copied().unwrap_or(NONE);
            let interval = self.store.edge_interval(i, child, player);
            let exact = interval.is_some_and(|(w, b)| w >= b);
            if visits > 0 {
                visited_prior += prior;
            }
            let value = if visits > 0 || exact {
                let q = q.of(player);
                interval.map_or(q, |(w, b)| q.clamp(w, b))
            } else {
                f64::NAN
            };
            if blocked.binary_search(&edge).is_err() {
                candidates.push(Candidate {
                    edge,
                    q: value,
                    prior,
                    visits,
                    flight,
                });
            }
        }
        // For units after the first but before feedback, UCT uses the parent value. Only PUCT reduces it by the prior mass already visited.
        let rule = index(uct, c, fpu, (count + flight_total) as f64);
        let loss = loss.map(|v| rule.scaled(v));
        let unvisited = rule.first(parent, visited_prior);
        for x in candidates.iter_mut() {
            x.q = if x.q.is_nan() {
                unvisited
            } else {
                rule.scaled(x.q)
            };
        }
        // A fully touched node has no static slice left to scan.
        let limit = k.min(info.len - info.stats.len);
        for e in self
            .store
            .untouched(node, len)
            .filter(|&e| self.in_support(at_root, e) && blocked.binary_search(&e).is_err())
            .take(limit as usize)
        {
            candidates.push(Candidate {
                edge: e,
                q: unvisited,
                prior: self.search_prior(node, e, at_root),
                visits: 0,
                flight: 0,
            });
        }
        if k == 1 {
            // Touched edges need not be in prior order. Compare their indices directly to break ties without sorting.
            let best = candidates
                .iter()
                .map(|x| (x.edge, x.marginal(rule, loss, 0)))
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
            if let Some((edge, _)) = best {
                out.push((edge, 1));
            }
            self.buffers.allocation = Some(scratch);
            return;
        }
        // The allocator breaks ties by position. Each candidate has a distinct edge.
        candidates.sort_unstable_by_key(|x| x.edge);
        let counts = &mut scratch.counts;
        counts.clear();
        counts.resize(candidates.len(), 0);
        let list = &*candidates;
        self.buffers.waterfill.assign(counts, k, |i, t| {
            list.get(i)
                .map_or(f64::NEG_INFINITY, |x| x.marginal(rule, loss, t))
        });
        out.extend(
            list.iter()
                .zip(counts.iter())
                .filter(|&(_, &u)| u > 0)
                .map(|(x, &u)| (x.edge, u)),
        );
        self.buffers.allocation = Some(scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::Waterfill;
    use crate::rng::Rng;

    /// No rank queries or score caps. Each decision reads the actual
    /// virtual return and only changes the winner's pending count.
    fn greedy(arms: &[Candidate], c: f64, loss: f64, k: u32) -> Vec<u32> {
        let mut counts = vec![0; arms.len()];
        for _ in 0..k {
            let mut best = (0, f64::NEG_INFINITY);
            for (i, x) in arms.iter().enumerate() {
                let v = x.visits;
                let pending = x.flight + u64::from(counts[i]);
                let q = match (v, pending) {
                    (_, 0) => x.q,
                    (0, _) => loss,
                    _ => crate::root::combine(x.q, v as f64, loss, pending as f64),
                };
                let score = q + c * x.prior / (1.0 + v as f64 + pending as f64);
                if score.total_cmp(&best.1).is_gt() {
                    best = (i, score);
                }
            }
            counts[best.0] += 1;
        }
        counts
    }

    #[test]
    fn virtual_value_packets_match_uncapped_sequential_winners() {
        let mut rng = Rng::new(1203);
        let mut scratch = Waterfill::new();
        // Exercise binary splitting, tournament selection, and rank
        // queries, including zero priors and the first pending visit.
        for width in [2, 3, 7] {
            for case in 0..240 {
                let mut arms = Vec::new();
                let mut parent = 1;
                for edge in 0..width {
                    let visits = rng.next_u64() % 6;
                    let flight = rng.next_u64() % 3;
                    let q = 2. * rng.open01() - 1.;
                    let prior = if case % 4 == 0 {
                        0.
                    } else {
                        rng.open01() / f64::from(width)
                    };
                    parent += visits + flight;
                    arms.push(Candidate {
                        edge,
                        q,
                        prior,
                        visits,
                        flight,
                    });
                }
                let c = [0., 0.015625, 0.5, 2., 16.][case % 5];
                let loss = [-1., -0.25, 0., 0.75, 1., 2.][case % 6];
                let k = if case % 13 == 0 {
                    2048 * width
                } else {
                    1 + (rng.next_u64() % 65) as u32
                };
                let rule = Index::puct(c, parent as f64, 0.);
                let expected = greedy(&arms, c * (parent as f64).sqrt(), loss, k);
                let mut out = vec![0; arms.len()];
                scratch.assign(&mut out, k, |i, t| arms[i].marginal(rule, Some(loss), t));
                assert_eq!(out, expected, "loss={loss} c={c} k={k} arms={arms:?}");
            }
        }
    }
}
