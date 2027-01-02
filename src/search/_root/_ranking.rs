//! One score order for a frozen halving comparison.

use super::{Environment, Scope, Search, Utility};
use crate::alloc::Extrema;
use crate::root::Products;
use crate::search::Transform;
use std::cmp::Ordering;

impl<G: Environment> Search<G> {
    // With no bounds, the scale depends on all unmasked moves, even
    // those eliminated earlier. An unseen Q may change the Gumbel
    // range through v_mix, so leave incomplete rows to full completion.
    #[inline(always)]
    pub(super) fn halving_values(
        &self,
        scope: Scope,
        projected_max: u64,
    ) -> Option<(f64, impl Fn(usize) -> Option<f64>)> {
        let root = self.store.node(self.root)?;
        let stats = &self.store.stats;
        let raw = move |i: usize| Some(stats.q.get(i)?.of(root.player));
        let support = self.root_support_len();
        let masked = support < root.len as usize;
        let normalize = self.config.transform == Transform::Gumbel;
        let mut range = Extrema::EMPTY;
        let mut most = projected_max;
        if !normalize && !masked {
            most = most.max(self.max_root_visits()?);
        } else {
            let slots = self.store.touched(self.root);
            if normalize && slots.len() < support {
                return None;
            }
            let mut valued = 0;
            for i in slots {
                let n = *stats.visits.get(i)?;
                if n == 0 || (masked && self.excluded(*stats.edge.get(i)?)) {
                    continue;
                }
                most = most.max(n);
                if normalize {
                    range = range.include(raw(i)?);
                    valued += 1;
                }
            }
            if normalize && valued != support {
                return None;
            }
        }
        let rescale = normalize.then(|| range.rescaler());
        Some((self.visit_multiplier(scope, most), move |i| {
            let q = raw(i)?;
            Some(rescale.as_ref().map_or(q, |s| s.apply(q)))
        }))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Ranking {
    transform: Transform,
    scale: f64,
}

impl Ranking {
    pub(super) fn new(transform: Transform, scale: f64) -> Self {
        Self { transform, scale }
    }

    #[inline]
    fn score(self, base: f64, q: f64) -> f64 {
        match self.transform {
            Transform::Standardized => self.scale.mul_add(q, base),
            // Keep the rounded product on range-normalized Q, including
            // the tie convention used by the Gumbel stopping bound.
            Transform::Gumbel => base + self.scale * q,
        }
    }

    // Greater wins. Compare the same affine scores regardless of which
    // other candidates survived. A pair-dependent shift can break transitivity.
    #[inline]
    pub(super) fn compare(
        self,
        base: &[f64],
        (a, qa): (u32, f64),
        (b, qb): (u32, f64),
    ) -> Ordering {
        let draw = |e: u32| base.get(e as usize).copied().unwrap_or(f64::NEG_INFINITY);
        let (x, y) = (draw(a), draw(b));
        let order = if self.transform == Transform::Gumbel {
            self.score(x, qa).total_cmp(&self.score(y, qb))
        } else if qa == qb || self.scale == 0. {
            if x == y {
                Ordering::Equal
            } else {
                x.total_cmp(&y)
            }
        } else if x == y {
            // Standardization has positive scale after the first visit.
            qa.total_cmp(&qb)
        } else {
            let (left, right) = (self.score(x, qa), self.score(y, qb));
            // FMA is monotone. A rounded tie, even at infinity, is
            // the only case that can hide a different exact order.
            if left == right && [x, y, qa, qb, self.scale].into_iter().all(f64::is_finite) {
                exact_order(self.scale, x, qa, y, qb)
            } else {
                left.total_cmp(&right)
            }
        };
        order.then(b.cmp(&a))
    }

    // Best first for cuts, packet allocation and the public shortlist.
    #[inline]
    pub(super) fn rank(self, base: &[f64], values: &[f64], a: u32, b: u32) -> Ordering {
        let value = |e: u32| (e, values.get(e as usize).copied().unwrap_or(0.));
        self.compare(base, value(b), value(a))
    }

    // Remove a large common offset for display only. When all values
    // lie within a factor of two, Sterbenz's lemma guarantees exact
    // subtraction. Otherwise a distant leader could reverse two scores.
    pub(super) fn display(
        self,
        base: &[f64],
        edges: impl Iterator<Item = u32> + Clone,
        values: &mut [f64],
    ) {
        let mut origin = 0.;
        if self.transform == Transform::Standardized {
            let Extrema { lo, hi } = edges
                .clone()
                .filter_map(|e| values.get(e as usize).copied())
                .fold(Extrema::EMPTY, Extrema::include);
            if lo >= 0.5 * hi || hi <= 0.5 * lo {
                origin = hi;
            }
        }
        for i in edges.map(|e| e as usize) {
            if let (Some(q), Some(&draw)) = (values.get_mut(i), base.get(i)) {
                *q = self.score(draw, *q - origin);
            }
        }
    }
}

#[cold]
fn exact_order(scale: f64, x: f64, qa: f64, y: f64, qb: f64) -> Ordering {
    let mut difference = Products::zero();
    difference.add(1., x);
    difference.add(-1., y);
    difference.add(scale, qa);
    difference.add(-scale, qb);
    difference.sign()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::model::{ModelSearch, Prediction, Transition};
    use crate::search::{Config, Noise, RootPolicy, Spec, Statistics, Status, StopReason};

    #[test]
    fn exact_ties_follow_edge_order_even_when_other_scores_overflow() {
        let m = f64::MAX;
        let tiny = f64::from_bits(1);
        let q = [
            m.next_down(),
            m,
            m,
            0.25,
            0.5,
            -0.,
            tiny,
            -m,
            -m.next_down(),
        ];
        let base = [0., -1., -1., -1., -2., 0., -0., 0., -1.];
        let order = Ranking::new(Transform::Standardized, 4.);
        let expected = [1, 2, 0, 6, 3, 4, 5, 8, 7];
        for (i, &a) in expected.iter().enumerate() {
            for (j, &b) in expected.iter().enumerate() {
                assert_eq!(order.rank(&base, &q, a, b), i.cmp(&j));
            }
        }
        // 1 - tiny and 1 round to the same score. The range-normalized
        // Gumbel rule still breaks this rounded tie by edge.
        let base = [-tiny, -1.];
        let q = [0.25, 0.5];
        assert_eq!(order.rank(&base, &q, 0, 1), Ordering::Greater);
        let gumbel = Ranking::new(Transform::Gumbel, 4.);
        assert_eq!(gumbel.rank(&base, &q, 0, 1), Ordering::Less);
    }

    type Tree = ModelSearch<(), usize, f64>;

    fn first_round<const N: usize>(
        priors: [f32; N],
        rewards: [f64; N],
        config: Config,
        budget: u32,
    ) -> Tree {
        let root = Prediction::Decision {
            handle: (),
            player: 0,
            value: 0.,
            actions: (0..N).collect(),
            priors: priors.to_vec(),
        };
        let mut tree = Tree::new(&root, config).unwrap();
        tree.begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
        let mut requests = Vec::new();
        tree.step(N as u32, &mut requests);
        assert_eq!(requests.len(), N);
        for request in requests {
            tree.resolve(
                request.token,
                &Transition {
                    reward: rewards[request.state.action],
                    discount: 1.,
                    child: Prediction::Terminal(0.),
                },
            )
            .unwrap();
        }
        tree
    }

    fn finish(tree: &mut Tree, packet: u32) {
        let mut requests = Vec::new();
        for _ in 0..16 {
            let report = tree.step(packet, &mut requests);
            assert!(requests.is_empty());
            if matches!(report.status, Status::Finished(_)) {
                return;
            }
        }
        panic!("terminal candidates did not finish");
    }

    #[test]
    fn a_distant_leader_cannot_break_the_tie_for_the_second_slot() {
        let q = [1., 0., 2f64.powi(-55), 0.];
        assert_eq!(q[2] - q[0], q[1] - q[0]);
        for packet in [1, 12] {
            for reconsider in [false, true] {
                let config = Config {
                    reconsider,
                    ..Config::default()
                };
                let mut tree = first_round([1.; 4], q, config, 12);
                let scores = tree.outcome().survivor_scores();
                assert_eq!(scores.iter().map(|s| s.0).collect::<Vec<_>>(), [0, 2, 1, 3]);
                assert!(scores.windows(2).all(|w| w[0].1 >= w[1].1));
                finish(&mut tree, packet);
                let visits = tree
                    .outcome()
                    .visit_counts()
                    .map(|(_, n, _)| n)
                    .collect::<Vec<_>>();
                assert_eq!(visits, [5, 1, 5, 1]);
            }
        }
    }

    #[test]
    fn final_pair_needs_every_unmasked_value_even_after_reuse() {
        for (q, winner) in [([-f64::MAX, f64::MAX, 0.], 1), ([0.; 3], 0)] {
            let config = Config {
                transform: Transform::Gumbel,
                stop_when_decided: true,
                ..Config::default()
            };
            let mut tree = first_round([2., 2., 1.], q, config, 6);
            // The third cached terminal receives no fresh visit. Only a
            // root mask can remove it from the normalization support.
            for (exclude, reason) in [(vec![], StopReason::Budget), (vec![2], StopReason::Decided)]
            {
                tree.begin(Spec {
                    noise: Noise::Zero,
                    root: RootPolicy::Halving { candidates: 2 },
                    exclude,
                    ..Spec::halving(8)
                })
                .unwrap();
                finish(&mut tree, 2);
                assert_eq!(tree.outcome().stop_reason(), Some(reason));
                assert_eq!(tree.outcome().played_action(), Some(winner));
            }
        }
    }

    #[test]
    fn masked_history_cannot_supply_either_endpoint_or_the_visit_multiplier() {
        for (transform, gap, winner) in [
            (Transform::Gumbel, 0.4, 1),
            (Transform::Standardized, 2.5e-9, 0),
        ] {
            let config = Config {
                transform,
                search_single_action: true,
                ..Config::default()
            };
            let mut tree = first_round([2., 1., 1.], [0., gap, -100.], config, 6);
            // Keep a distant outlier with many more visits than the pair.
            // Counting its Q would reverse the Gumbel choice. Counting its
            // visits would reverse the standardized choice.
            for (budget, exclude) in [(16, vec![0, 1]), (2, vec![2])] {
                tree.begin(Spec {
                    statistics: Statistics::Keep,
                    noise: Noise::Zero,
                    exclude,
                    ..Spec::halving(budget)
                })
                .unwrap();
                finish(&mut tree, budget);
            }
            assert_eq!(tree.outcome().played_action(), Some(winner));
        }
    }

    #[test]
    fn projected_counts_include_visits_from_the_previous_search() {
        // 0.19 sqrt(13) < ln(2) < 0.19 sqrt(14). Starting with ten
        // visits each, the leader on the first tie can lose the last one.
        for (budget, winner) in [(6, 0), (8, 1)] {
            let config = Config {
                stop_when_decided: true,
                ..Config::default()
            };
            let mut tree = first_round([2., 1.], [0., 1.9e-9], config, 2);
            let keep = |n| Spec {
                statistics: Statistics::Keep,
                noise: Noise::Zero,
                ..Spec::halving(n)
            };
            tree.begin(keep(18)).unwrap();
            finish(&mut tree, 18);
            assert_eq!(tree.outcome().visits(), (20, 18));
            tree.begin(keep(budget)).unwrap();
            finish(&mut tree, 2);
            assert_eq!(tree.outcome().played_action(), Some(winner));
        }
    }

    #[test]
    fn a_partial_final_round_uses_the_uncapped_allocation_scale() {
        // 0.6 < ln(2) < sqrt(2) * 0.6. The capped readout favors
        // action 0, but the sole extra visit belongs to action 1.
        for (budget, winner) in [(4, 0), (5, 1)] {
            for stop_when_decided in [false, true] {
                let config = Config {
                    root_scale_limit: std::num::NonZeroU32::new(1),
                    stop_when_decided,
                    ..Config::default()
                };
                let mut tree = first_round([2., 1.], [0., 6e-9], config, budget);
                assert_eq!(tree.outcome().played_action(), Some(0));
                finish(&mut tree, 1);
                assert_eq!(tree.outcome().played_action(), Some(winner));
                if stop_when_decided && budget == 4 {
                    assert_eq!(tree.outcome().stop_reason(), Some(StopReason::Decided));
                }
            }
        }
    }
}
