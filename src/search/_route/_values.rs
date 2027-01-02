//! The completed values of the support edges of a node, from which trackers and the root read the improved policy.

use crate::alloc::{Mixture, Touched, improve_touched, regularize, rescaler};
use crate::game::Utility;
use crate::search::_bounds::side;
use crate::search::{Environment, Interior, Pruning};
use crate::search::{RootPolicy, Search, Transform};

/// A final recommendation can use a different scale from the allocation that produced it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::search) enum Scope {
    Interior,
    Root,
    Readout,
}

/// The completed values of the support edges of one node, rescaled for the player to move; the buffers are reused between nodes.
#[derive(Clone, Debug, Default)]
pub(in crate::search) struct Completed {
    /// Touched support edges, with rescaled completed values and counts including visits in flight.
    pub touched: Vec<Touched<u64>>,
    /// The rescaled value shared by edges without completed visits.
    pub q_unvisited: f64,
    /// `sigma` at the largest number of completed visits.
    pub scale: f64,
    /// Positions in `touched` without a completed visit or an exact child.
    missing: Vec<usize>,
}

impl<G: Environment> Search<G> {
    /// Whether an edge belongs to the support of the current search at a node: every edge, except at the search root, where the root mask excludes some. The search root is the bottom of the routing stack, not a node index, because keys with cycles can bring its node back deeper in a path.
    pub(in crate::search) fn in_support(&self, at_root: bool, edge: u32) -> bool {
        !at_root || !self.excluded(edge)
    }

    /// The number of support edges of a node whose static slice has `len` edges.
    pub(in crate::search) fn support_len(&self, at_root: bool, len: u32) -> usize {
        if at_root {
            self.root_support_len()
        } else {
            len as usize
        }
    }

    // UCT covers every legal action, even at zero network probability.
    // A multiplicative update from the network would make those visits
    // unable to change the training policy. Use one reference for the
    // soft improvement and for all coordinates of the missing value.
    // Explicit prior updates and root halving still use the model prior.
    pub(in crate::search) fn uniform_readout(&self) -> Option<f64> {
        let uct = self.spec.root == RootPolicy::Interior
            && matches!(self.config.interior, Interior::Uct { .. });
        if (uct || self.root_uniform) && self.root_support > 0 {
            Some(1. / self.root_support as f64)
        } else {
            None
        }
    }

    /// Fills `out` with the completed and rescaled values of the touched support edges of `node`, clamped into the bounds of their children, in the time of its touched edges rather than its branching factor. Edges in `illegal`, illegal on the current path, leave the support, so they count neither for `v_mix` nor for the rescaling.
    pub(in crate::search) fn completed_into(
        &self,
        node: u32,
        len: u32,
        scope: Scope,
        illegal: &[u32],
        out: &mut Completed,
    ) {
        let Some(info) = self.store.node(node) else {
            *out = Completed::default();
            return;
        };
        let player = info.player;
        let eval = info.eval.of(player);
        let at_root = scope != Scope::Interior;
        let masked = at_root && self.root_support_len() < info.len as usize;
        let uniform = match scope {
            Scope::Readout => self.uniform_readout().or_else(|| info.uniform_prior()),
            Scope::Root if self.root_uniform && self.root_support > 0 => {
                Some(1. / self.root_support as f64)
            }
            _ => info.uniform_prior(),
        };
        let s = &self.store.stats;
        // Values are read inside the bounds of their children at every node, which the experiments of the fourth stage found no worse than at the root only; the sums of the backup stay raw.
        let common = if self.store.shared_bounds {
            self.store.range.map(|(lo, hi)| side(lo, hi, player))
        } else {
            None
        };
        let clamp = self.store.distinct_bounds();
        out.touched.clear();
        out.missing.clear();
        let mut mix = Mixture::default();
        let mut max_visits = 0;
        for i in self.store.touched(node) {
            let (Some(&edge), Some(&visits), Some(&flight), Some(q)) =
                (s.edge.get(i), s.visits.get(i), s.flight.get(i), s.q.get(i))
            else {
                continue;
            };
            if edge >= len
                || (masked && self.excluded(edge))
                || illegal.binary_search(&edge).is_ok()
            {
                continue;
            }
            max_visits = max_visits.max(visits);
            let mut q = q.of(player);
            let mut valued = visits > 0;
            if let Some((w, b)) = common {
                q = q.clamp(w, b);
            } else if clamp
                && let Some(&child) = s.child.get(i)
                && let Some((w, b)) = self.store.edge_interval(i, child, player)
            {
                q = q.clamp(w, b);
                valued |= w >= b;
            }
            let prior = uniform.unwrap_or_else(|| self.store.prior(node, edge));
            mix.add(prior, visits, q);
            if !valued {
                out.missing.push(out.touched.len());
            }
            out.touched.push(Touched {
                edge: edge as usize,
                prior,
                q,
                count: visits + flight,
            });
        }
        let valued = out.touched.len() - out.missing.len();
        let removed = illegal.iter().filter(|&&e| e < len).count();
        let incomplete = self.support_len(at_root, len).saturating_sub(removed) > valued;
        out.q_unvisited = if incomplete { mix.value(eval) } else { 0.0 };
        for &i in &out.missing {
            if let Some(t) = out.touched.get_mut(i) {
                t.q = out.q_unvisited;
            }
        }
        if self.config.transform == Transform::Gumbel {
            let scale = rescaler(
                out.touched
                    .iter()
                    .map(|t| t.q)
                    .chain(incomplete.then_some(out.q_unvisited)),
            );
            for t in &mut out.touched {
                t.q = scale.apply(t.q);
            }
            if incomplete {
                out.q_unvisited = scale.apply(out.q_unvisited);
            }
        }
        out.scale = self.visit_multiplier(scope, max_visits);
    }

    #[inline]
    pub(in crate::search) fn visit_multiplier(&self, scope: Scope, most: u64) -> f64 {
        match self.config.transform {
            Transform::Standardized if scope == Scope::Readout => self.root_readout_scale(most),
            Transform::Standardized => self.noise.scale(most),
            Transform::Gumbel => self.config.sigma.scale_wide(most),
        }
    }

    /// The factor of [`Transform::Standardized`], `sqrt(max N) / s` with the optional cap on the root count, where `s` is the root mean square of the differences between evaluated nodes and the nearest decision nodes above them, divided by the square root of 2, and floored as the rescaling floors a range. Before any difference exists, the completed values come from terminals and exact children, which carry no noise, so `s` takes the floor.
    pub(in crate::search) fn root_readout_scale(&self, max_visits: u64) -> f64 {
        let n = self
            .config
            .root_scale_limit
            .map_or(max_visits, |k| max_visits.min(u64::from(k.get())));
        self.noise.scale(n)
    }

    /// The prior restricted to the root target. Equal proofs can train together even when the allocator only needed one of them.
    pub(in crate::search) fn target_priors(&self, len: u32, pruning: &Pruning) -> Vec<f64> {
        let uniform = self.uniform_readout();
        if !pruning.settled && pruning.pruned.is_empty() && self.root_support_len() == len as usize
        {
            if let Some(p) = uniform {
                return vec![p; len as usize];
            }
            if let Some(priors) = self.store.decision_priors(self.root) {
                return priors;
            }
        }
        let proof = |edge| {
            let i = self.store.stat(self.root, edge)?;
            let child = self.child_of(self.root, edge);
            let p = self.store.node(self.root)?.player;
            let bound = self.store.bound(child)?;
            let length = self.store.edge_proof(i, child)?;
            Some((self.store.through(i, bound.lo).of(p), length))
        };
        let best = pruning.settled.then(|| proof(pruning.keeper)).flatten();
        let eligible = |e| {
            self.in_support(true, e)
                && if pruning.settled {
                    e == pruning.keeper || (best.is_some() && proof(e) == best)
                } else {
                    pruning.pruned.binary_search(&e).is_err()
                }
        };
        let mut priors: Vec<f64> = (0..len)
            .map(|e| {
                if eligible(e) {
                    uniform.unwrap_or_else(|| self.store.prior(self.root, e))
                } else {
                    0.0
                }
            })
            .collect();
        if !priors.iter().any(|&p| p > 0.0) {
            for (p, e) in priors.iter_mut().zip(0..len) {
                if eligible(e) {
                    *p = 1.0;
                }
            }
        }
        priors
    }

    /// The improved policy over the support of a decision root or the probabilities at a chance root.
    pub(in crate::search) fn improved_root(&self) -> Vec<f64> {
        self.root_policy(&mut Pruning::default())
    }

    /// Keep the pruning result for callers computing both training targets.
    pub(in crate::search) fn root_policy(&self, pruning: &mut Pruning) -> Vec<f64> {
        let len = self.store.node(self.root).map_or(0, |n| n.len);
        // At a chance root the search improves nothing: the policy is the distribution of the outcomes over the support.
        if self.is_chance(self.root) {
            let mut p: Vec<f64> = (0..len)
                .map(|e| {
                    if self.in_support(true, e) {
                        self.store.probability(self.root, e)
                    } else {
                        0.0
                    }
                })
                .collect();
            let total: f64 = p.iter().sum();
            if total > 0.0 {
                for value in &mut p {
                    *value /= total;
                }
            }
            return p;
        }
        // Actions that bounds prove no better than another leave the target.
        self.prune_into(self.root, true, pruning);
        let mut priors = self.target_priors(len, pruning);
        if pruning.settled {
            let sum: f64 = priors.iter().sum();
            for p in &mut priors {
                *p /= sum;
            }
            return priors;
        }
        let mut completed = Completed::default();
        self.completed_into(
            self.root,
            len,
            Scope::Readout,
            &pruning.pruned,
            &mut completed,
        );
        if self.config.interior == Interior::Regularized {
            let mut arms: Vec<_> = priors
                .iter()
                .enumerate()
                .map(|(edge, &prior)| Touched {
                    edge,
                    prior,
                    q: completed.q_unvisited,
                    count: 0,
                })
                .collect();
            for t in &completed.touched {
                if let Some(a) = arms.get_mut(t.edge) {
                    a.q = t.q;
                }
            }
            let n = self.store.node(self.root).map_or(1, |info| info.count);
            let width = self.root_support_len().saturating_sub(pruning.pruned.len());
            regularize(&mut arms, width, n);
            return arms.into_iter().map(|a| a.prior).collect();
        }
        improve_touched(
            &mut priors,
            &mut completed.touched,
            completed.q_unvisited,
            completed.scale,
        );
        priors
    }
}
