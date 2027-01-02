//! Bounds on exact values, a box with an interval for every player: their backup, the pruned edges of a node, proofs at the root, and proof lengths. See `docs/design/bounds.md` and `docs/design/details/bounds-algebra.md`.

#[cfg(test)]
mod _concrete_tests;
#[cfg(test)]
mod _exact_tests;
#[cfg(test)]
mod _sum_tests;

use super::_store::{Kind, NONE};
use super::Search;
use crate::game::{Player, Utility};
use crate::search::Environment;
use crate::utility::Backup;

/// The bounds of player `p` in a box stored as two corners, worst first.
pub(super) fn side<U: Utility>(lo: U, hi: U, p: Player) -> (f64, f64) {
    let (a, b) = (lo.of(p), hi.of(p));
    if a <= b { (a, b) } else { (b, a) }
}

/// The two corners of the box whose bounds for player `p` are `boxes[p]`.
fn corners<U: Utility>(boxes: &[(f64, f64)]) -> (U, U) {
    let at = |p: Player| boxes.get(usize::from(p)).copied().unwrap_or((0.0, 0.0));
    (
        U::from_coordinates(|p| at(p).0),
        U::from_coordinates(|p| at(p).1),
    )
}

/// Narrows the bounds of every player by those of the others under a constant sum `s`: the value of a player is `s` less the values of the others.
fn narrow(boxes: &mut [(f64, f64)], before: &mut [(f64, f64)], s: f64) {
    if boxes.iter().all(|&(l, u)| l == u) {
        return;
    }
    before.copy_from_slice(boxes);
    'player: for (i, (l, u)) in boxes.iter_mut().enumerate() {
        // Recomputing a point by subtraction can only lose precision, as when three equally likely outcomes each pay a different player.
        if *l == *u {
            continue;
        }
        // Even a sum of two exact lower endpoints can round up. Enclose each subtraction and keep the original interval on intermediate overflow.
        let (mut low, mut high) = (s, s);
        for (j, &(a, b)) in before.iter().enumerate() {
            if i != j {
                let minus = |x: f64| Backup {
                    reward: -x,
                    discount: 1.,
                };
                low = minus(b).enclose((low, low)).0;
                high = minus(a).enclose((high, high)).1;
                if !low.is_finite() || !high.is_finite() {
                    continue 'player;
                }
            }
        }
        *u = u.min(high);
        *l = l.max(low);
    }
}

/// Whether one exact child of value `v` should prove its parent before another: the shorter proof, except for a certain loss of the player `p` to move, where the longer, as chess engines prefer the shortest mate and the longest defence.
fn prefer_proof(loss: bool, length: u32, than: u32) -> bool {
    if loss { length > than } else { length < than }
}

/// The best guaranteed value and the highest upper bound among its rivals.
/// An unseen move can hold the guarantee without having a statistics slot.
struct Leader {
    edge: u32,
    low: f64,
    rival: f64,
    unknown: usize,
}

/// The edges of a node that bounds remove from its support, and the edge they keep among those with the best lower bound.
#[derive(Clone, Debug, Default)]
pub(super) struct Pruning {
    /// Sorted for membership checks even when children arrived out of order.
    pub pruned: Vec<u32>,
    /// The support edges, not pruned, whose return is exact: they keep their values for the comparison but take no more visits.
    pub frozen: Vec<u32>,
    /// The kept edge with the best lower bound for the player to move, or [`NONE`] when an edge without a child holds it.
    pub keeper: u32,
    /// The keeper guarantees the mover as much as any rival can attain. Other players may still have open bounds.
    pub settled: bool,
}

impl<G: Environment> Search<G> {
    /// Turns bounds off for good after a path answer, because a bound on a shared node cannot yet tell on which paths it holds (`docs/open-questions.md`, path-dependence bit).
    pub(super) fn path_answer(&mut self) {
        self.store.range = None;
    }

    /// Recomputes the bounds of a decision or chance node from its children, unless no bounds changed anywhere since it last did: the bounds of a node depend only on those of its children and on its own, and a child that starts with the declared range changes nothing, so the bound epoch of the store tells when the work would repeat itself. Bounds only tighten, so a parent whose child tightened through another parent stays sound until it is visited.
    pub(super) fn refresh_bounds(&mut self, node: u32) {
        if !self.store.distinct_bounds() {
            return;
        }
        let Some(info) = self.store.node(node) else {
            return;
        };
        let kind = info.kind;
        if !matches!(kind, Kind::Decision | Kind::Chance) || self.store.exact(node) {
            return;
        }
        let Some(&before) = self.store.bound(node) else {
            return;
        };
        let skip = before.seen == self.store.bound_epoch;
        // Release builds trust the stamp; debug builds recompute anyway and check that the skip would have changed nothing.
        if skip && !cfg!(debug_assertions) {
            return;
        }
        if kind == Kind::Chance {
            self.refresh_chance_bounds(node);
        } else {
            self.refresh_decision_bounds(node);
        }
        if skip {
            debug_assert!(
                self.store
                    .bound(node)
                    .is_some_and(|after| after.lo == before.lo && after.hi == before.hi),
                "a refresh skipped by the bound epoch would have changed the bounds"
            );
            return;
        }
        if self
            .store
            .bound(node)
            .is_some_and(|after| after.lo != before.lo || after.hi != before.hi)
        {
            self.store.bump_bounds();
            // A proof replaces the variance of the visits by that of the proven line, wherever it closes the bounds.
            if self.store.variance && self.store.exact(node) {
                self.refresh_spread(node);
            }
        }
        let epoch = self.store.bound_epoch;
        if let Some(b) = self.store.bound_mut(node) {
            b.seen = epoch;
        }
    }

    /// Collect all coordinates before intersecting them with a constant sum. Both passes must see the original endpoints for the other players.
    #[inline]
    pub(super) fn collect_bounds(
        &mut self,
        sum: Option<f64>,
        mut interval: impl FnMut(&Self, Player) -> (f64, f64),
    ) -> (G::Utility, G::Utility, bool) {
        let players = usize::from(G::Utility::PLAYERS);
        // Four players and a copy for narrowing fit on the stack. Larger games reuse their buffer across backups.
        let mut local = [(0.0, 0.0); 8];
        let mut extra = Vec::new();
        let count = players * 2;
        let space = if let Some(slots) = local.get_mut(..count) {
            slots
        } else {
            extra = std::mem::take(&mut self.buffers.boxes);
            extra.resize(count, (0.0, 0.0));
            extra.as_mut_slice()
        };
        let (boxes, before) = space.split_at_mut(players);
        for (slot, player) in boxes.iter_mut().zip(0..G::Utility::PLAYERS) {
            *slot = interval(self, player);
        }
        if let Some(s) = sum {
            narrow(boxes, before, s);
        }
        debug_assert!(
            boxes.iter().all(|&(l, u)| l <= u),
            "bounds crossed: {boxes:?}"
        );
        let exact = boxes.iter().all(|&(l, u)| l == u);
        let (lo, hi) = corners(boxes);
        if !extra.is_empty() {
            self.buffers.boxes = extra;
        }
        (lo, hi, exact)
    }

    /// Recomputes the box of a decision node from its children, by the rule of `docs/design/details/bounds-algebra.md`: for the player `p` to move, the lower bound is the best lower bound of a child and the upper bound the best upper bound; for every other player, the bounds span those of the children that `p` might still choose, whose upper bound for `p` reaches the lower bound of the node. An edge without a child counts as the declared range. The box only narrows, and a constant sum narrows each player by the others. A node that becomes exact for every player records the child that proves it and the length of the proof.
    fn refresh_decision_bounds(&mut self, node: u32) {
        let (Some((range_lo, range_hi)), Some(info)) = (self.store.range, self.store.node(node))
        else {
            return;
        };
        let p = info.player;
        let (worst, best) = side(range_lo, range_hi, p);
        let mut unknown = info.stats.len < info.len;
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for i in self.store.touched(node) {
            let child = self.store.stats.child.get(i).copied().unwrap_or(NONE);
            let Some((w, b)) = self.store.edge_interval(i, child, p) else {
                unknown = true;
                continue;
            };
            low = low.max(w);
            high = high.max(b);
        }
        if unknown {
            high = high.max(best);
        }
        let Some((old_low, old_high)) = self.store.interval(node, p) else {
            return;
        };
        let (low, high) = (low.max(old_low), high.min(old_high));
        let sum = self.proof_sum();
        // Only negation recovers the other interval without rounding.
        let paired = G::Utility::PLAYERS == 2 && sum == Some(0.);
        let (lo, hi, exact) = self.collect_bounds(sum.filter(|_| !paired), |search, j| {
            if j == p {
                return (low, high);
            }
            let (old_l, old_u) = search.store.interval(node, j).unwrap_or((worst, best));
            if paired {
                return ((-high).max(old_l), (-low).min(old_u));
            }
            let (mut l, mut u) = if unknown {
                side(range_lo, range_hi, j)
            } else {
                (f64::INFINITY, f64::NEG_INFINITY)
            };
            for i in search.store.touched(node) {
                let child = search.store.stats.child.get(i).copied().unwrap_or(NONE);
                if search
                    .store
                    .edge_interval(i, child, p)
                    .is_some_and(|(_, b)| b >= low)
                    && let Some((cl, cu)) = search.store.edge_interval(i, child, j)
                {
                    l = l.min(cl);
                    u = u.max(cu);
                }
            }
            (l.max(old_l), u.min(old_u))
        });
        let proof = if exact {
            self.proving_child(node, p, low, worst)
        } else {
            None
        };
        if let Some(n) = self.store.bound_mut(node) {
            n.lo = lo;
            n.hi = hi;
            if let Some((edge, length)) = proof {
                n.proof_edge = edge;
                n.proof = length.saturating_add(1);
            }
        }
    }

    /// The exact edge of value `v` for player `p` that proves a node, by the rule of proof lengths, ties to the lower edge, and the length of its proof.
    fn proving_child(&self, node: u32, p: Player, v: f64, worst: f64) -> Option<(u32, u32)> {
        let loss = v <= worst;
        let mut chosen: Option<(u32, u32)> = None;
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            let (Some(&edge), Some(&child)) = (s.edge.get(i), s.child.get(i)) else {
                continue;
            };
            let Some(length) = self.store.edge_proof(i, child) else {
                continue;
            };
            if self.store.through(i, self.store.value(child)).of(p) != v {
                continue;
            }
            let take = match chosen {
                None => true,
                Some((e, l)) => prefer_proof(loss, length, l) || (length == l && edge < e),
            };
            if take {
                chosen = Some((edge, length));
            }
        }
        chosen
    }

    /// Find the move to keep in one pass. A displaced leader becomes a rival, so checking the stopping condition needs no list of moves.
    fn leader(&self, node: u32, at_root: bool) -> Option<Leader> {
        let (range_lo, range_hi) = self.store.range?;
        let info = self.store.node(node)?;
        let p = info.player;
        let (worst, best) = side(range_lo, range_hi, p);
        let mut known = 0;
        let mut rival = f64::NEG_INFINITY;
        // The best lower bound, and the keeper: (edge, upper bound, proof length).
        let mut low = f64::NEG_INFINITY;
        let mut keeper: Option<(u32, f64, u32)> = None;
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            let (Some(&edge), Some(&child)) = (s.edge.get(i), s.child.get(i)) else {
                continue;
            };
            if !self.in_support(at_root, edge) {
                continue;
            }
            let Some((w, b)) = self.store.edge_interval(i, child, p) else {
                continue;
            };
            known += 1;
            let length = self.store.edge_proof(i, child).unwrap_or(0);
            let take = match keeper {
                None => true,
                Some((e, kb, kl)) => {
                    w > low
                        || (w == low
                            && (b > kb
                                || (b == kb
                                    && (prefer_proof(w <= worst, length, kl)
                                        || (length == kl && edge < e)))))
                }
            };
            if take {
                if let Some((_, upper, _)) = keeper {
                    rival = rival.max(upper);
                }
                keeper = Some((edge, b, length));
            } else {
                rival = rival.max(b);
            }
            low = low.max(w);
        }
        let unknown = self.support_len(at_root, info.len).saturating_sub(known);
        if unknown > 0 {
            // Every unexpanded move has the declared interval.
            if worst >= low
                && best > worst
                && let Some((_, upper, _)) = keeper.take()
            {
                rival = rival.max(upper);
            }
            low = low.max(worst);
            if keeper.is_some() || unknown > 1 {
                rival = rival.max(best);
            }
        }
        Some(Leader {
            edge: keeper.map_or(NONE, |(e, _, _)| e),
            low,
            rival,
            unknown,
        })
    }

    /// Rounded chance coordinates can lose the total even when each terminal satisfies it exactly. Keep a declared total for checking supplied proofs.
    fn proof_sum(&self) -> Option<f64> {
        self.store.sum.filter(|&s| {
            s.is_finite()
                && (self.store.enclose
                    || (G::Utility::PLAYERS == 2 && s == 0. && G::Utility::fixed_sum() == Some(0.)))
        })
    }

    /// Ties may still decide other players' utilities in general-sum games.
    fn prune_ties(&self) -> bool {
        G::Utility::PLAYERS == 2 && self.proof_sum().is_some()
    }

    /// Fills `out` with the support edges of `node` that bounds prove no better than another support edge for the player to move: an edge is pruned when its upper bound is at most the best lower bound among the others, with two players and a preserved constant sum, and below it otherwise. Of the edges that attain the best lower bound, the one with the best upper bound stays, then the shorter proof, then the lower edge, so two equal edges never prune each other. Edges without a child carry the declared range.
    pub(super) fn prune_into(&self, node: u32, at_root: bool, out: &mut Pruning) {
        out.pruned.clear();
        out.frozen.clear();
        out.keeper = NONE;
        out.settled = false;
        let (Some((range_lo, range_hi)), Some(info)) = (self.store.range, self.store.node(node))
        else {
            return;
        };
        // Nature does not optimize: a chance node prunes nothing, and its exact outcomes are frozen.
        if info.kind == Kind::Chance {
            self.exact_outcomes_into(node, at_root, &mut out.frozen);
            return;
        }
        if at_root
            && let Some(edge) = self
                .store
                .certified_move(node)
                .filter(|&e| !self.excluded(e))
        {
            out.keeper = edge;
            out.settled = true;
            return;
        }
        let p = info.player;
        let Some(leader) = self.leader(node, at_root) else {
            return;
        };
        let ties = self.prune_ties();
        out.keeper = leader.edge;
        out.settled = at_root && leader.edge != NONE && leader.rival <= leader.low;
        // Classify each child once. Looking up every exact child in the growing list of pruned moves would take quadratic time.
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            let (Some(&edge), Some(&child)) = (s.edge.get(i), s.child.get(i)) else {
                continue;
            };
            if !self.in_support(at_root, edge) {
                continue;
            }
            if edge != leader.edge
                && let Some((_, upper)) = self.store.edge_interval(i, child, p)
                && (upper < leader.low || (ties && upper == leader.low))
            {
                out.pruned.push(edge);
            } else if self.store.edge_proof(i, child).is_some() {
                out.frozen.push(edge);
            }
        }
        // A proven maximum also dominates every move without a child.
        if leader.unknown > 0
            && ties
            && leader.edge != NONE
            && leader.low >= side(range_lo, range_hi, p).1
        {
            for e in 0..info.len {
                if self.child_of(node, e) == NONE && self.in_support(at_root, e) {
                    out.pruned.push(e);
                }
            }
        }
        out.pruned.sort_unstable();
    }

    pub(super) fn refine_move(&self) -> bool {
        self.config.search_single_action
            && self.spec.budget.is_some()
            && !matches!(self.spec.root, super::RootPolicy::Halving { candidates: 0 })
            && self.root_support_len() > 1
    }

    /// Whether bounds settle the decision and any requested payoff at the root.
    pub(super) fn root_proven(&self) -> bool {
        let support = self.root_support_len();
        // A forced move can still need a value target. An exact root proves the decision only when no action is excluded, since the proof may run through one.
        if !self.store.distinct_bounds() || support == 0 {
            return false;
        }
        let Some(root) = self.store.node(self.root) else {
            return false;
        };
        if root.chance {
            return self.chance_root_proven(root.len);
        }
        if support == 1 {
            return false;
        }
        if support == root.len as usize && self.store.exact(self.root) {
            return true;
        }
        if self
            .store
            .certified_move(self.root)
            .is_some_and(|e| !self.excluded(e))
        {
            return true;
        }
        // A teacher may refine the payoff even after the decision is certain. With a mask, the chosen edge can be exact while the full root is open.
        let refine = self.refine_move();
        self.leader(self.root, true).is_some_and(|leader| {
            if leader.edge != NONE {
                leader.rival <= leader.low
                    && (!refine
                        || self.store.stat(self.root, leader.edge).is_some_and(|i| {
                            self.store
                                .stats
                                .child
                                .get(i)
                                .is_some_and(|&child| self.store.edge_proof(i, child).is_some())
                        }))
            } else if refine {
                false
            } else {
                // The only remaining move need not have been expanded.
                leader.unknown == 1
                    && (leader.rival < leader.low
                        || (self.prune_ties() && leader.rival == leader.low))
            }
        })
    }
}
