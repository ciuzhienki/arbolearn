//! Allocation by the improved policy over the support of a decision node.

use crate::alloc::{Touched, regularize, track_improved_wide};
use crate::search::_store::{NONE, Node};
use crate::search::{Environment, Interior, Search};

impl super::Completed {
    /// With identical priors and completed values all deficits have the same first term. The lowest count wins, with ties in prior order.
    fn uniform_choice(&self, untouched: Option<usize>) -> Option<u32> {
        let first = self.touched.first()?;
        if !(self.scale * first.q).is_finite()
            || (untouched.is_some() && self.q_unvisited != first.q)
        {
            return None;
        }
        let mut best = (first.count, first.edge);
        let mut total = 0_u64;
        for t in &self.touched {
            if t.q != first.q {
                return None;
            }
            best = best.min((t.count, t.edge));
            total = total.saturating_add(t.count);
        }
        // Leave very large counts to the floating-point comparison used by the packet allocator.
        if total >= 1 << 52 {
            return None;
        }
        if let Some(edge) = untouched {
            best = best.min((0, edge));
        }
        u32::try_from(best.1).ok()
    }
}

impl<G: Environment> Search<G> {
    // A single visit with no pending work can often bypass completion,
    // the sparse vectors, and the unvisited-mass pass entirely. This
    // entry is only used on a full support with no distinct child bounds.
    pub(super) fn pair_one(
        &self,
        node: u32,
        info: &Node<G::Utility>,
        scale: impl FnOnce(u64) -> f64,
    ) -> Option<u32> {
        use crate::{alloc::track_pair, game::Utility, search::_bounds::side};
        if info.stats.len == 0 {
            return Some(0);
        }
        let stats = &self.store.stats;
        let start = self.store.touched(node).start;
        let player = info.player;
        let bounds = self
            .store
            .range
            .filter(|_| self.store.shared_bounds)
            .map(|(lo, hi)| side(lo, hi, player));
        let arm = |i: usize| {
            let edge = *stats.edge.get(i)?;
            let count = *stats.visits.get(i)?;
            // A reset or cancellation can leave a zero-count slot.
            if count == 0 {
                return None;
            }
            let q = stats.q.get(i)?.of(player);
            Some(Touched {
                edge: edge as usize,
                prior: self.store.prior(node, edge),
                count,
                q: bounds.map_or(q, |(lo, hi)| q.clamp(lo, hi)),
            })
        };
        let a = arm(start)?;
        let b = if info.stats.len == 2 {
            arm(start + 1)?
        } else {
            let edge = 1 - a.edge;
            let prior = self.store.prior(node, edge as u32);
            // The packet path normalizes using at least the untouched
            // prior. A tiny rounding surplus belongs to the whole tail,
            // so leave that case to the full allocator.
            if prior > 0. && info.untouched_mass > prior {
                return None;
            }
            let mut mixed = crate::alloc::Mixture::default();
            mixed.add(a.prior, a.count, a.q);
            Touched {
                edge,
                count: 0,
                prior,
                q: mixed.value(info.eval.of(player)),
            }
        };
        let scale = scale(a.count.max(b.count));
        u32::try_from(track_pair(a, b, scale)).ok()
    }

    /// Mass of the whole eligible untouched tail, including edges beyond
    /// the first k. A path-local mask must never change the shared cache.
    #[inline]
    pub(in crate::search) fn open_tail_mass(
        &self,
        node: u32,
        info: &Node<G::Utility>,
        at_root: bool,
        len: u32,
        blocked: &[u32],
    ) -> f64 {
        let probability = |edge| {
            if info.chance {
                self.store.probability(node, edge)
            } else {
                self.search_prior(node, edge, at_root)
            }
        };
        if len == info.len && (!at_root || self.root_support_len() == len as usize) {
            if blocked.is_empty() {
                return info.untouched_mass;
            }
            let removed = blocked
                .iter()
                .copied()
                .filter(|&e| e < len && self.store.stat(node, e).is_none())
                .map(probability)
                .sum();
            if let Some(mass) = info.mass_after_removing(removed) {
                return mass;
            }
        }
        // A restricted prefix, a root mask, or severe cancellation calls
        // for summing the surviving probabilities directly in stored order.
        self.store
            .untouched(node, len)
            .filter(|&e| self.in_support(at_root, e) && blocked.binary_search(&e).is_err())
            .map(probability)
            .take_while(|&p| p > 0.)
            .sum()
    }

    /// Allocates `k` visits among the support edges of `node` by tracking the improved policy, writing `(edge, units)` into `out`. Edges in `blocked`, touched or not, leave the target, which renormalizes over the rest; those of them in `illegal` also leave the support.
    pub(in crate::search) fn allocate_tracker(
        &mut self,
        node: u32,
        at_root: bool,
        k: u32,
        blocked: &[u32],
        illegal: &[u32],
        out: &mut Vec<(u32, u32)>,
    ) {
        out.clear();
        let Some(info) = self.store.node(node) else {
            return;
        };
        let len = self.decision_len(node, at_root, k, blocked);
        // A fresh decision has one completed value for every action. Its largest deficit is the largest prior, first in stored order.
        if k == 1
            && info.stats.len == 0
            && len > 0
            && blocked.is_empty()
            && self.in_support(at_root, 0)
        {
            out.push((0, 1));
            return;
        }
        // The scratch moves out by its pointer, so that a node of routing copies none of its buffers.
        let mut scratch = self.buffers.allocation.take().unwrap_or_default();
        let scope = if at_root {
            super::Scope::Root
        } else {
            super::Scope::Interior
        };
        self.completed_into(node, len, scope, illegal, &mut scratch.completed);
        if !blocked.is_empty() {
            scratch
                .completed
                .touched
                .retain(|t| blocked.binary_search(&(t.edge as u32)).is_err());
        }
        scratch.untouched.clear();
        let limit = k.min(info.len - info.stats.len);
        let available = || {
            self.store
                .untouched(node, len)
                .filter(|&e| self.in_support(at_root, e) && blocked.binary_search(&e).is_err())
        };
        scratch.untouched.extend(
            available()
                .take(limit as usize)
                .map(|e| (e as usize, self.search_prior(node, e, at_root))),
        );
        if k == 1
            && info.uniform_prior().is_some()
            && let Some(edge) = scratch
                .completed
                .uniform_choice(scratch.untouched.first().map(|x| x.0))
        {
            out.push((edge, 1));
            self.buffers.allocation = Some(scratch);
            return;
        }
        // The first remaining untouched edge has the largest prior. Subtraction can leave a rounding residue even when every such edge has zero prior.
        let positive = scratch.untouched.first().is_some_and(|&(_, p)| p > 0.0);
        let mut untouched_mass = if positive {
            self.open_tail_mass(node, info, at_root, len, blocked)
        } else {
            0.
        };
        // Path checks, bounds, or spill can remove all positive priors. Give every remaining edge equal prior weight, counting even the untouched ones beyond the first k.
        if !blocked.is_empty()
            && !positive
            && scratch.completed.touched.iter().all(|t| t.prior <= 0.0)
            && (!scratch.completed.touched.is_empty() || !scratch.untouched.is_empty())
        {
            for t in &mut scratch.completed.touched {
                t.prior = 1.0;
            }
            for u in &mut scratch.untouched {
                u.1 = 1.0;
            }
            untouched_mass = available().count() as f64;
        }
        if self.config.interior == Interior::Regularized {
            let restricted = len < info.len || (at_root && self.root_support_len() < len as usize);
            let unvisited = if restricted || !blocked.is_empty() {
                available().count()
            } else {
                (info.len - info.stats.len) as usize
            };
            let arms = &mut scratch.completed.touched;
            let width = arms.len() + unvisited;
            // The untreated tail contributes one term to the normalizer.
            // Only its first k moves can have a winning deficit.
            arms.push(Touched {
                edge: usize::MAX,
                prior: untouched_mass,
                q: scratch.completed.q_unvisited,
                count: 0,
            });
            regularize(arms, width, info.count);
            let tail = arms.pop().map_or(0., |a| a.prior);
            let total = f64::from(k) + arms.iter().map(|a| a.count as f64).sum::<f64>();
            let known = arms
                .iter()
                .filter(|a| a.prior > 0.)
                .map(|a| (a.edge, a.prior * total - a.count as f64));
            let unseen = scratch
                .untouched
                .iter()
                .filter(|(_, p)| *p > 0.)
                .map(|&(e, p)| (e, (p / untouched_mass) * tail * total));
            self.buffers
                .waterfill
                .track_sparse(known.chain(unseen), k, |edge, units| {
                    out.push((u32::try_from(edge).unwrap_or(NONE), units));
                });
            self.buffers.allocation = Some(scratch);
            return;
        }
        track_improved_wide(
            &mut self.buffers.waterfill,
            &scratch.completed.touched,
            &scratch.untouched,
            untouched_mass,
            scratch.completed.q_unvisited,
            scratch.completed.scale,
            k,
            &mut scratch.units,
        );
        out.extend(
            scratch
                .units
                .iter()
                .map(|&(e, u)| (u32::try_from(e).unwrap_or(NONE), u)),
        );
        self.buffers.allocation = Some(scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::super::Completed;
    use crate::_testing::tictactoe::TicTacToe;
    use crate::alloc::{Sigma, Touched, Waterfill, track_improved_wide};
    use crate::game::ZeroSum;
    use crate::search::{Config, Evaluation, Interior, RootPolicy, Search, Spec, Transform};

    #[test]
    fn tiny_untouched_tail_changes_the_next_move_after_removing_a_dominant_prior() {
        let eps = f64::EPSILON as f32;
        for (tiny, weight) in [
            (2_f32.powi(-60), 4.),
            (f32::from_bits(1), 4.),
            (1.25 * eps, 8.75),
            (0.625 * eps, 12.),
        ] {
            for blocked in [false, true] {
                // One completed visit with Q=0. The unseen actions share a
                // larger value, rescaled to 1. Choose sigma so that the
                // visited action's final weight is `weight` times each
                // small prior. Its next deficit wins iff weight > tail + 2.
                let head: f32 = if blocked { 0.5 } else { 1. };
                let mut search = Search::new(
                    TicTacToe::default(),
                    Config {
                        interior: Interior::Tracking,
                        transform: Transform::Gumbel,
                        sigma: Sigma {
                            c_visit: 0.,
                            c_scale: (f64::from(head) / (weight * f64::from(tiny))).ln(),
                        },
                        ..Config::default()
                    },
                );
                search
                    .begin(Spec {
                        root: RootPolicy::Interior,
                        ..Spec::halving(8)
                    })
                    .unwrap();
                let mut requests = Vec::new();
                for value in [0.75, 0.] {
                    search.step(1, &mut requests);
                    let request = requests.pop().unwrap();
                    let actions = crate::_testing::legal(&request.state);
                    let mut priors = vec![tiny; actions.len()];
                    priors[0] = head;
                    if blocked {
                        priors[1] = head;
                    }
                    search
                        .resolve(
                            request.token,
                            Evaluation {
                                actions: &actions,
                                priors: &priors,
                                value: ZeroSum(value),
                            },
                        )
                        .unwrap();
                }
                let root = search.root;
                let skip: &[u32] = if blocked { &[1] } else { &[] };
                let mut units = Vec::new();
                search.allocate_tracker(root, true, 1, skip, skip, &mut units);
                let first = 1 + u32::from(blocked);
                let tail = 9 - first;
                let winner = if weight > f64::from(tail + 2) {
                    0
                } else {
                    first
                };
                assert_eq!(units, [(winner, 1)], "tiny={tiny}, blocked={blocked}");
                if blocked {
                    // A path-local exclusion must leave the shared node intact.
                    search.allocate_tracker(root, true, 1, &[], &[], &mut units);
                    assert_eq!(units, [(1, 1)]);
                }
            }
        }
    }

    #[test]
    fn equal_targets_match_sparse_deficits_even_out_of_order() {
        let mut completed = Completed::default();
        completed.scale = 3.0;
        completed.q_unvisited = 0.25;
        let mut scratch = Waterfill::new();
        let mut units = Vec::new();
        for (edge, count) in [(5, 3), (3, 1), (4, 1), (1, 1), (0, 0)] {
            completed.touched.push(Touched {
                edge,
                count,
                prior: 0.125,
                q: 0.25,
            });
            for untouched in [&[][..], &[(2, 0.125)][..]] {
                track_improved_wide(
                    &mut scratch,
                    &completed.touched,
                    untouched,
                    0.125 * untouched.len() as f64,
                    completed.q_unvisited,
                    completed.scale,
                    1,
                    &mut units,
                );
                let one = completed.uniform_choice(untouched.first().map(|x| x.0));
                assert_eq!(units, [(one.unwrap() as usize, 1)]);
            }
        }
        completed.q_unvisited = 0.5;
        assert_eq!(completed.uniform_choice(Some(2)), None);
        completed.touched[1].count = 1 << 52;
        assert_eq!(completed.uniform_choice(None), None);
        completed.touched[1].count = 1;
        completed.touched[1].q = 0.5;
        assert_eq!(completed.uniform_choice(None), None);
    }
}
