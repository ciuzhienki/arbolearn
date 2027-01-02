//! Greedy water filling on ordered marginal scores.

#[cfg(test)]
mod _cost;

use crate::root::{Tournament, score_rank as rank};

/// Reusable scratch space for greedy allocation, so that allocating a packet allocates no memory once the tournament has grown.
#[derive(Clone, Debug, Default)]
pub struct Waterfill {
    tree: Tournament,
    pub(super) candidates: Vec<(usize, f64)>,
    pub(super) counts: Vec<u32>,
    pub(super) weights: Vec<f64>,
}

impl Waterfill {
    /// Creates empty scratch space.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `k` units to `out` by the greedy rule, where `marginal(a, t)` scores the `(t + 1)`-th unit of this packet for edge `a` and must not increase in `t`.
    ///
    /// `out` holds one count per edge and is incremented so a caller can continue an earlier allocation. Each edge stops at `u32::MAX`. The result takes the `k` largest available marginals in [`f64::total_cmp`] order, breaking ties toward the lower edge index. For two edges or a large packet the allocator may query scores out of order.
    pub fn assign<F>(&mut self, out: &mut [u32], k: u32, mut marginal: F)
    where
        F: FnMut(usize, u32) -> f64,
    {
        if out.is_empty() || k == 0 {
            return;
        }
        if let [only] = out {
            *only = only.saturating_add(k);
            return;
        }
        if let [a, b] = out {
            assign_pair(a, b, k, marginal);
            return;
        }
        // A threshold costs at most 64 searches of 32 comparisons per edge, independent of packet size.
        if k >= 64 * 32 && k as usize / out.len() >= 64 * 32 {
            assign_by_rank(out, k, marginal);
            return;
        }
        if k == 1 {
            let best = Tournament::best(
                out.iter()
                    .enumerate()
                    .filter(|&(_, &t)| t < u32::MAX)
                    .map(|(edge, &t)| (edge, marginal(edge, t))),
            );
            if let Some(count) = best.and_then(|winner| out.get_mut(winner)) {
                *count += 1;
            }
            return;
        }
        let tree = &mut self.tree;
        let mut score = |edge, count| (count != u32::MAX).then(|| marginal(edge, count));
        tree.reset(out.iter().enumerate().map(|(edge, &t)| score(edge, t)));
        for unit in 1..=k {
            let Some(edge) = tree.winner() else { break };
            let Some(count) = out.get_mut(edge) else {
                break;
            };
            *count += 1;
            if unit == k {
                break;
            }
            tree.decrease_winner(edge, score(edge, *count));
        }
        tree.reset(std::iter::empty());
    }
}

/// Split a packet between two descending lists of scores. The larger the share of edge zero, the weaker its last score and the stronger the next score of edge one. Choose the largest share for which zero still wins that comparison.
fn assign_pair(a: &mut u32, b: &mut u32, k: u32, mut marginal: impl FnMut(usize, u32) -> f64) {
    let capacity_a = u32::MAX - *a;
    let capacity_b = u32::MAX - *b;
    let total = k.min(capacity_a.saturating_add(capacity_b));
    let mut low = total.saturating_sub(capacity_b);
    let mut high = total.min(capacity_a);
    while low < high {
        let take = low + (high - low).div_ceil(2);
        // take exceeds the mandatory minimum, so edge one has another unit.
        let last_a = marginal(0, *a + (take - 1));
        let next_b = marginal(1, *b + (total - take));
        if last_a.total_cmp(&next_b).is_lt() {
            high = take - 1;
        } else {
            low = take;
        }
    }
    *a += low;
    *b += total - low;
}

/// The length of the initial run of true predicates in the next `k` available units.
fn prefix(start: u32, k: u32, mut included: impl FnMut(u32) -> bool) -> u32 {
    let mut lo = start;
    let mut hi = start.saturating_add(k);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if included(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo - start
}

/// Finds the rank of the last unit taken. The first pass takes every strictly better unit. The second fills the tie in edge order, including long runs of equal scores on the same edge.
fn assign_by_rank(out: &mut [u32], k: u32, mut score: impl FnMut(usize, u32) -> f64) {
    let (mut low, mut high) = (0, u64::MAX);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        let mut left = k;
        for (edge, &start) in out.iter().enumerate() {
            left -= prefix(start, left, |t| rank(score(edge, t)) >= mid);
            if left == 0 {
                break;
            }
        }
        if left == 0 {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let mut left = k;
    for (edge, count) in out.iter_mut().enumerate() {
        let take = prefix(*count, left, |t| rank(score(edge, t)) > low);
        *count += take;
        left -= take;
    }
    for (edge, count) in out.iter_mut().enumerate() {
        if left == 0 {
            break;
        }
        let take = prefix(*count, left, |t| rank(score(edge, t)) == low);
        *count += take;
        left -= take;
    }
}

#[cfg(test)]
mod tests {
    use super::super::_reference::greedy;
    use super::*;
    use crate::alloc::{puct_marginal, uct_marginal};
    use crate::rng::Rng;

    #[test]
    fn tournament_and_threshold_match_unit_by_unit_greedy_on_random_indices() {
        let mut rng = Rng::new(3);
        let mut scratch = Waterfill::new();
        for case in 0..500 {
            let b = 1 + (rng.next_u64() % 12) as usize;
            let k = (rng.next_u64() % 40) as u32;
            // Coarse values create ties, which both algorithms must break the same way.
            let q: Vec<f64> = (0..b).map(|_| (rng.next_u64() % 5) as f64 / 4.0).collect();
            let p: Vec<f64> = (0..b).map(|_| (rng.next_u64() % 4) as f64 / 3.0).collect();
            let n: Vec<u32> = (0..b).map(|_| (rng.next_u64() % 6) as u32).collect();
            let c = 1.5;
            for uct in [false, true] {
                let m = |a: usize, t: u32| {
                    if uct {
                        uct_marginal(q[a], c, n[a], t)
                    } else {
                        puct_marginal(q[a], p[a], c, n[a], t)
                    }
                };
                let mut packet = vec![0; b];
                scratch.assign(&mut packet, k, m);
                assert_eq!(packet, greedy(b, k, m), "case {case}, UCT {uct}");
                let mut ranked = n.clone();
                assign_by_rank(&mut ranked, k, |a, t| m(a, t - n[a]));
                for ((total, base), added) in ranked.iter().zip(&n).zip(&packet) {
                    assert_eq!(total - base, *added, "threshold case {case}, UCT {uct}");
                }
            }
        }
    }

    #[test]
    fn empty_inputs_assign_nothing() {
        let mut scratch = Waterfill::new();
        let mut none: Vec<u32> = Vec::new();
        scratch.assign(&mut none, 5, |_, _| 1.0);
        assert!(none.is_empty());
        let mut some = vec![0, 0];
        scratch.assign(&mut some, 0, |_, _| 1.0);
        assert_eq!(some, vec![0, 0]);
    }

    #[test]
    fn large_allocations_break_ties_in_edge_order_and_respect_full_edges() {
        let mut scratch = Waterfill::new();
        for k in [1, 7, u32::MAX] {
            let mut out = [u32::MAX, u32::MAX - 1, 0, 0];
            scratch.assign(&mut out, k, |a, _| [-0.0, 1.0, -0.0, 0.0][a]);
            assert_eq!(out, [u32::MAX, u32::MAX, 0, k - 1]);
        }
        let mut out = [0; 2];
        scratch.assign(&mut out, u32::MAX, |_, t| -f64::from(t));
        assert_eq!(out, [1 << 31, (1 << 31) - 1]);
        let mut uct = [0; 2];
        scratch.assign(&mut uct, u32::MAX, |_, t| uct_marginal(0.0, 1.0, 0, t));
        assert_eq!(uct, out);
        let mut full = [u32::MAX - 3; 2];
        scratch.assign(&mut full, u32::MAX, |_, _| f64::NEG_INFINITY);
        assert_eq!(full, [u32::MAX; 2]);
    }

    #[test]
    fn a_pair_respects_total_order_existing_counts_and_capacity() {
        let mut scratch = Waterfill::new();
        let levels = [f64::NEG_INFINITY, -3.0, -0.0, 0.0, 3.0, f64::INFINITY];
        let starts = [0, 7, u32::MAX - 19, u32::MAX - 1, u32::MAX];
        for a in starts {
            for b in starts {
                for left in levels {
                    for right in levels {
                        for k in [1, 2, 7, 8, 11, 16, 33, 127] {
                            let initial = [a, b];
                            let score = |edge: usize, t: u32| {
                                assert!(t < u32::MAX);
                                let n = t - initial[edge];
                                let base = [left, right][edge];
                                // Plateaus and equal scores test the tie at the split.
                                if n < 5 { base } else { base - f64::from(n / 5) }
                            };
                            let mut expected = initial;
                            for _ in 0..k {
                                let best =
                                    (0..2).filter(|&e| expected[e] < u32::MAX).max_by(|&e, &f| {
                                        score(e, expected[e])
                                            .total_cmp(&score(f, expected[f]))
                                            .then(f.cmp(&e))
                                    });
                                if let Some(e) = best {
                                    expected[e] += 1;
                                } else {
                                    break;
                                }
                            }
                            let mut actual = initial;
                            scratch.assign(&mut actual, k, score);
                            assert_eq!(
                                actual, expected,
                                "initial {initial:?}, scores {left} {right}, k {k}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn two_edges_need_at_most_two_scores_per_bit() {
        let mut calls = 0;
        let mut out = [0; 2];
        Waterfill::new().assign(&mut out, u32::MAX, |_, t| {
            calls += 1;
            -f64::from(t)
        });
        assert_eq!(out, [1 << 31, (1 << 31) - 1]);
        assert!(calls <= 64);
    }

    #[test]
    fn full_edges_drop_out_in_priority_order() {
        let mut scratch = Waterfill::new();
        let mut out = [u32::MAX - 3, u32::MAX, u32::MAX - 7, u32::MAX - 5];
        scratch.assign(&mut out, 13, |edge, count| {
            assert!(count < u32::MAX);
            [3., 4., 1., 2.][edge]
        });
        assert_eq!(out, [u32::MAX, u32::MAX, u32::MAX - 2, u32::MAX]);
        scratch.assign(&mut out, 40, |_, _| 0.);
        assert_eq!(out, [u32::MAX; 4]);
    }

    #[test]
    fn exhausted_edges_and_all_float_ranks_in_non_power_of_two_trees() {
        let levels = [
            f64::from_bits(i64::MAX as u64),
            f64::INFINITY,
            1.0,
            0.0,
            -0.0,
            -1.0,
            f64::NEG_INFINITY,
            f64::from_bits(u64::MAX),
        ];
        let mut scratch = Waterfill::new();
        for width in [3, 4, 5, 7, 10, 64, 257] {
            for full in [false, true] {
                let initial: Vec<_> = (0..width)
                    .map(|i| {
                        if full || i % 5 == 0 {
                            u32::MAX - (i % 4) as u32
                        } else {
                            0
                        }
                    })
                    .collect();
                let score = |edge: usize, t: u32| {
                    assert!(t < u32::MAX);
                    let step = (t - initial[edge]) as usize;
                    levels[((edge % 6) + step / 3).min(levels.len() - 1)]
                };
                let mut actual = initial.clone();
                let mut expected = initial.clone();
                for k in [1, 2, 5, 32, 128, 1024] {
                    for _ in 0..k {
                        let best =
                            (0..width)
                                .filter(|&i| expected[i] < u32::MAX)
                                .max_by(|&i, &j| {
                                    score(i, expected[i])
                                        .total_cmp(&score(j, expected[j]))
                                        .then(j.cmp(&i))
                                });
                        let Some(edge) = best else { break };
                        expected[edge] += 1;
                    }
                    scratch.assign(&mut actual, k, score);
                    assert_eq!(actual, expected, "width {width}, full {full}, k {k}");
                }
            }
        }
    }

    #[test]
    fn equal_marginals_go_to_the_lower_index_first() {
        let mut scratch = Waterfill::new();
        let mut out = vec![0; 3];
        scratch.assign(&mut out, 2, |_, t| -f64::from(t));
        assert_eq!(out, vec![1, 1, 0]);
    }
}
