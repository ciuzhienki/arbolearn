//! The bounds of the store: whether they are on, and the bounds, exactness, and interval of a node.

use super::{Bound, Kind, NONE, Parts, Store};
use crate::game::{Player, Utility};
use crate::search::_bounds::side;
use crate::search::{Evaluation, Proof};

impl<A: Copy + Eq, U: Utility> Store<A, U> {
    /// Check everything the search can verify before changing the pending node. Optimality itself is the solver's responsibility.
    pub fn valid_proof(
        &self,
        leaf: u32,
        evaluation: &Evaluation<'_, A, U>,
        proof: &Proof<A>,
    ) -> bool {
        if !self.bounded() {
            return false;
        }
        let chance = self.node(leaf).is_some_and(|node| node.chance);
        let valid_action = match proof.action {
            Some(a) => !chance && evaluation.actions.contains(&a),
            None => chance,
        };
        let valid_luck = proof.luck.is_empty()
            || (proof.luck.len() == usize::from(U::PLAYERS)
                && proof.luck.iter().all(|&v| v.is_finite() && v >= 0.0));
        if !valid_action || !valid_luck || proof.length == 0 {
            return false;
        }
        let mut scale = 0.0_f64;
        for p in 0..U::PLAYERS {
            let x = evaluation.value.of(p);
            let Some((lo, hi)) = self.interval(leaf, p) else {
                return false;
            };
            if !(lo..=hi).contains(&x) {
                return false;
            }
            scale = scale.max(x.abs());
        }
        let Some(sum) = self.sum else {
            return true;
        };
        if self.enclose {
            if !sum.is_finite() {
                return false;
            }
            let mut residual = crate::root::Products::zero();
            residual.add(-1., sum);
            for p in 0..U::PLAYERS {
                residual.add(1., evaluation.value.of(p));
            }
            return residual.sign().is_eq();
        }
        if scale == 0.0 {
            return sum == 0.0;
        }
        // Scale before adding to avoid overflow. Allow rounding of the individual expectations and their sum, as in a lottery with equally likely winners.
        let (mut total, mut magnitude) = (0.0, 0.0);
        for p in 0..U::PLAYERS {
            let x = evaluation.value.of(p) / scale;
            total += x;
            magnitude += x.abs();
        }
        (total - sum / scale).abs() <= f64::EPSILON * f64::from(U::PLAYERS) * magnitude
    }

    /// Close the box after the evaluation has sorted its actions into their final order.
    pub fn certify(&mut self, leaf: u32, proof: &Proof<A>) {
        let edge = proof.action.and_then(|a| {
            self.actions
                .get(self.edge_range(leaf))?
                .iter()
                .position(|&b| a == b)
        });
        let Some(node) = self.node_mut(leaf) else {
            return;
        };
        node.certified = true;
        let value = node.eval;
        if let Some(b) = self.bound_mut(leaf) {
            b.lo = value;
            b.hi = value;
            b.proof = proof.length;
            b.proof_edge = edge.and_then(|i| u32::try_from(i).ok()).unwrap_or(NONE);
        }
        self.bump_bounds();
        if self.variance {
            for (p, &luck) in (0..U::PLAYERS).zip(&proof.luck) {
                self.set_spread(leaf, p, Parts { noise: 0.0, luck });
            }
        }
    }
}

impl<A: Copy, U: Utility> Store<A, U> {
    /// A solver can certify one move without creating its child. Other moves still need a search when the caller excludes that move.
    pub fn certified_move(&self, node: u32) -> Option<u32> {
        let info = self.node(node)?;
        if !info.certified || info.kind != Kind::Decision {
            return None;
        }
        Some(self.bound(node)?.proof_edge)
    }

    /// Order the corners for every player before deciding whether they can be shared. A terminal or chance root splits the range on insertion.
    pub fn initialize_bounds(&mut self, range: Option<(U, U)>) {
        self.range = range.map(|(a, b)| {
            (
                U::from_coordinates(|p| a.of(p).min(b.of(p))),
                U::from_coordinates(|p| a.of(p).max(b.of(p))),
            )
        });
        self.shared_bounds = self.can_share_bounds();
    }

    /// Ordinary decisions preserve the declared box until the first terminal, chance node, or solver proof. Rewards and constant sums that could narrow the box need separate bounds from the start.
    fn can_share_bounds(&self) -> bool {
        let Some((lo, hi)) = self.range else {
            return false;
        };
        if self.rewards || !(0..U::PLAYERS).all(|p| lo.of(p) != hi.of(p)) {
            return false;
        }
        self.sum.is_none_or(|sum| {
            U::PLAYERS == 2
                && (0..2).all(|p| {
                    let (a, b) = side(lo, hi, p);
                    let (x, y) = side(lo, hi, 1 - p);
                    sum - b == x && sum - a == y
                })
        })
    }

    /// Give every existing node its own copy before the first change.
    pub(super) fn split_bounds(&mut self) {
        if self.shared_bounds {
            if self.bounded()
                && let Some(&initial) = self.bounds.first()
            {
                self.bounds.resize(self.nodes.len(), initial);
            }
            self.shared_bounds = false;
        }
    }

    /// Whether proofs can currently affect allocation or stopping.
    #[inline]
    pub fn distinct_bounds(&self) -> bool {
        self.bounded() && !self.shared_bounds
    }

    /// Whether bounds are on: the game declared a utility range and no path answer turned them off.
    #[inline]
    pub fn bounded(&self) -> bool {
        self.range.is_some()
    }

    /// The bounds of a node while bounds are on.
    pub fn bound(&self, n: u32) -> Option<&Bound<U>> {
        self.range?;
        if self.shared_bounds {
            self.node(n)?;
            self.bounds.first()
        } else {
            self.bounds.get(n as usize)
        }
    }

    pub fn bound_mut(&mut self, n: u32) -> Option<&mut Bound<U>> {
        self.range?;
        self.split_bounds();
        self.bounds.get_mut(n as usize)
    }

    /// Starts a new bound epoch, after the bounds of a node changed; before the counter would wrap, every stamp returns to zero, which no epoch equals.
    pub fn bump_bounds(&mut self) {
        if self.bound_epoch == u32::MAX {
            for b in &mut self.bounds {
                b.seen = 0;
                b.quiet = 0;
            }
            self.bound_epoch = 0;
        }
        self.bound_epoch += 1;
    }

    /// Whether a node has an exact value: a terminal, or, while bounds are on, a decision or chance node whose bounds met for every player.
    pub fn exact(&self, n: u32) -> bool {
        self.node(n).is_some_and(|node| match node.kind {
            Kind::Terminal => true,
            Kind::Decision | Kind::Chance => {
                !self.shared_bounds && self.bound(n).is_some_and(Self::closed)
            }
            Kind::Awaiting => false,
        })
    }

    /// Whether a box has met for every player.
    pub fn closed(b: &Bound<U>) -> bool {
        (0..U::PLAYERS).all(|p| b.lo.of(p) == b.hi.of(p))
    }

    /// The reward and the discount of the edge with statistics index `i`: nothing and one unless edges carry rewards.
    #[inline]
    pub fn reward(&self, i: usize) -> (U, f64) {
        if self.rewards {
            self.stats
                .reward
                .get(i)
                .copied()
                .unwrap_or((U::zero(), 1.0))
        } else {
            (U::zero(), 1.0)
        }
    }

    /// Games supply this on legal expansion. Models supply it when
    /// the evaluator returns the successor.
    pub fn set_reward(&mut self, i: usize, payment: (U, f64)) {
        debug_assert!((0.0..=1.0).contains(&payment.1));
        if let Some(slot) = self.stats.reward.get_mut(i) {
            *slot = payment;
        }
    }

    /// The value through the edge with statistics index `i` of a value `v` of its child: `reward + discount * v`, or `v` when edges carry no rewards.
    #[inline]
    pub fn through(&self, i: usize, v: U) -> U {
        if self.rewards {
            let (reward, discount) = self.reward(i);
            // Rank candidates using the same rounding as model expansion,
            // stored revaluation and device backups, including exact ties.
            crate::utility::Backup { reward, discount }.apply(v)
        } else {
            v
        }
    }

    /// Remaining proof length after this move. A zero discount fixes the return at the immediate reward even when the child is still open.
    pub fn edge_proof(&self, i: usize, child: u32) -> Option<u32> {
        let bound = self.bound(child)?;
        if self.rewards && self.reward(i).1 == 0.0 {
            Some(0)
        } else {
            if !self.exact(child) {
                return None;
            }
            if self.rewards
                && self.enclose
                && (0..U::PLAYERS)
                    .any(|p| self.edge_interval(i, child, p).is_some_and(|(l, h)| l < h))
            {
                return None;
            }
            Some(bound.proof)
        }
    }

    /// The bounds for player `p` of the value through the edge with statistics index `i` into `child`, worst first: those of the child, moved by the reward and scaled by the discount, which keeps their order since a discount is not negative.
    #[inline]
    pub fn edge_interval(&self, i: usize, child: u32, p: Player) -> Option<(f64, f64)> {
        let (w, b) = self.interval(child, p)?;
        if self.rewards {
            let (r, g) = self.reward(i);
            let edge = crate::utility::Backup {
                reward: r.of(p),
                discount: g,
            };
            Some(if self.enclose {
                edge.enclose((w, b))
            } else {
                (edge.apply(w), edge.apply(b))
            })
        } else {
            Some((w, b))
        }
    }

    /// The proof interval for player `p`, worst first. Terminals have point bounds only while proofs are enabled. Otherwise a path terminal on the same edge can have a different value.
    pub fn interval(&self, n: u32, p: Player) -> Option<(f64, f64)> {
        let bound = self.bound(n)?;
        Some(side(bound.lo, bound.hi, p))
    }
}

#[cfg(test)]
#[test]
fn strict_external_proofs_respect_the_declared_constant_sum_exactly() {
    use crate::game::GeneralSum;
    let mut store = Store::<u8, GeneralSum<2>>::new();
    store.enclose = true;
    store.sum = Some(0.);
    store.initialize_bounds(Some((GeneralSum([-2.; 2]), GeneralSum([2.; 2]))));
    let leaf = store.push(Kind::Awaiting, 0, GeneralSum::zero(), &[0]);
    let valid = |v| {
        store.valid_proof(
            leaf,
            &Evaluation {
                actions: &[0],
                priors: &[1.],
                value: GeneralSum([1., v]),
            },
            &Proof::decision(0, 1),
        )
    };
    assert!(valid(-1.));
    assert!(!valid(-1_f64.next_up()));
}
