//! Target tracking: giving units by largest deficit against a target distribution at the end-of-packet total.

use super::Waterfill;

#[cfg(test)]
mod _cost;

/// Writes the deficit `target(a) * (sum counts + k) - counts(a)` of every edge into `out`.
///
/// The marginal of the `(t + 1)`-th unit of a packet for edge `a` is `deficit(a) - t`. With `k = 1`, the edge with the largest deficit is `argmax target(a) - counts(a) / (sum counts + 1)`, the interior rule of Gumbel MuZero.
pub fn deficits(target: &[f64], counts: &[u32], k: u32, out: &mut Vec<f64>) {
    debug_assert_eq!(target.len(), counts.len());
    let total = counts.iter().map(|&n| f64::from(n)).sum::<f64>() + f64::from(k);
    out.clear();
    out.extend(
        target
            .iter()
            .zip(counts)
            .map(|(&p, &n)| p * total - f64::from(n)),
    );
}

/// Adds `k` units to `out` by largest deficit, using the greedy rule. `deficit` comes from [`deficits`].
pub fn track(scratch: &mut Waterfill, deficit: &[f64], k: u32, out: &mut [u32]) {
    debug_assert_eq!(deficit.len(), out.len());
    let mut base = std::mem::take(&mut scratch.counts);
    base.clear();
    if out.iter().any(|&t| t != 0) {
        base.extend_from_slice(out);
    }
    let remaining = if base.is_empty() && bulk_packet(out.len(), k) {
        prefill(deficit.iter().copied(), k, out)
    } else {
        k
    };
    scratch.assign(out, remaining, |a, t| marginal(deficit, &base, a, t));
    scratch.counts = base;
}

impl Waterfill {
    /// Tracks sparse deficits in edge order. A single visit needs only a scan. Larger packets reuse both arrays and the tournament tree.
    #[inline]
    pub(crate) fn track_sparse(
        &mut self,
        deficits: impl Iterator<Item = (usize, f64)>,
        k: u32,
        mut emit: impl FnMut(usize, u32),
    ) {
        if k == 0 {
            return;
        }
        if k == 1 {
            let best = deficits.fold(None, |best: Option<(usize, f64)>, (edge, d)| match best {
                Some((b, bd)) if bd.total_cmp(&d).then(edge.cmp(&b)).is_gt() => best,
                _ => Some((edge, d)),
            });
            if let Some((edge, _)) = best {
                emit(edge, 1);
            }
            return;
        }
        let mut candidates = std::mem::take(&mut self.candidates);
        let mut counts = std::mem::take(&mut self.counts);
        candidates.clear();
        candidates.extend(deficits);
        // Each edge occurs once. Ties by position must favor the lower edge.
        candidates.sort_unstable_by_key(|&(edge, _)| edge);
        counts.clear();
        counts.resize(candidates.len(), 0);
        let remaining = if bulk_packet(counts.len(), k) {
            prefill(candidates.iter().map(|&(_, d)| d), k, &mut counts)
        } else {
            k
        };
        self.assign(&mut counts, remaining, |i, t| {
            candidates
                .get(i)
                .map_or(f64::NEG_INFINITY, |&(_, d)| d - f64::from(t))
        });
        for (&(edge, _), &n) in candidates.iter().zip(&counts) {
            if n > 0 {
                emit(edge, n);
            }
        }
        self.candidates = candidates;
        self.counts = counts;
    }
}

// One or two edges already have a direct solution. For more edges,
// only scan for a threshold if even the maximum number of passes
// (one per bit plus the maximum and final counts) costs fewer edge
// inspections than there are units in the packet.
#[inline]
fn bulk_packet(width: usize, k: u32) -> bool {
    width > 2 && k as usize / width > (u32::BITS - k.leading_zeros() + 2) as usize
}

/// The marginal of the next unit for edge `a`, which already holds `t` units, of which `base[a]` came before this call.
fn marginal(deficit: &[f64], base: &[u32], a: usize, t: u32) -> f64 {
    let d = deficit.get(a).copied().unwrap_or(f64::NEG_INFINITY);
    let before = base.get(a).copied().unwrap_or(0);
    d - f64::from(t - before)
}

/// The number of marginals `d - t`, for `t = 0, 1, ...`, that are strictly greater than `tau`, computed with the same floating-point expression as the greedy rule uses.
fn count_above(d: f64, tau: f64) -> u32 {
    if d <= tau {
        return 0;
    }
    // A first guess from the closed form, corrected so that it agrees with `d - t > tau` evaluated exactly as the greedy rule does.
    let guess = (d - tau).ceil();
    let mut c = if guess >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        guess.max(0.0) as u32
    };
    while c > 0 && d - f64::from(c - 1) <= tau {
        c -= 1;
    }
    while c < u32::MAX && d - f64::from(c) > tau {
        c += 1;
    }
    c
}

/// Take a prefix of the greedy allocation and return the unplaced budget.
/// Every edge starts at zero. Only strictly better marginals enter the
/// prefix, so the tournament can resolve all boundary ties in edge order.
fn prefill(deficits: impl Iterator<Item = f64> + Clone, k: u32, out: &mut [u32]) -> u32 {
    let mut peak = f64::NEG_INFINITY;
    for d in deficits.clone() {
        // At larger magnitudes a unit decrement can span arbitrarily
        // long plateaus. Leave those to the generic rank search.
        if !d.is_finite() || d.abs() >= (1_u64 << 52) as f64 {
            return k;
        }
        peak = peak.max(d);
    }
    // Probe levels peak - m for integer m. The number above is monotone
    // even when adjacent levels round together. At m = 0 none are above.
    // By m = k the leading edge alone reaches its (k + 1)-st marginal.
    // This bounds the search by 32 passes even at a tie near zero.
    let mut lo = 0;
    let mut hi = k;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let tau = peak - f64::from(mid);
        let left = deficits
            .clone()
            .try_fold(k, |left, d| left.checked_sub(count_above(d, tau)));
        if let Some(left) = left {
            lo = mid;
            if left == 0 {
                break;
            }
        } else {
            hi = mid - 1;
        }
    }
    let tau = peak - f64::from(lo);
    let mut left = k;
    for (x, d) in out.iter_mut().zip(deficits) {
        *x = count_above(d, tau);
        left -= *x;
    }
    left
}

/// Adds `k` units by largest deficit, giving the same result as [`track`].
///
/// `out` must hold zeros on entry. The search takes all marginals above an
/// affordable threshold, then assigns the remaining units in greedy order.
/// It needs at most 32 bisections for ordinary finite deficits. Two edges
/// use a direct split. Extreme magnitudes use the generic allocator.
pub fn track_threshold(scratch: &mut Waterfill, deficit: &[f64], k: u32, out: &mut [u32]) {
    debug_assert_eq!(deficit.len(), out.len());
    debug_assert!(out.iter().all(|&x| x == 0));
    let remaining = if out.len() > 2 && k > 0 {
        prefill(deficit.iter().copied(), k, out)
    } else {
        k
    };
    scratch.assign(out, remaining, |a, t| marginal(deficit, &[], a, t));
}

#[cfg(test)]
mod tests {
    use super::super::_reference::greedy;
    use super::*;
    use crate::rng::Rng;

    fn random_case(rng: &mut Rng) -> (Vec<f64>, Vec<u32>, u32) {
        let b = 1 + (rng.next_u64() % 10) as usize;
        let k = (rng.next_u64() % 60) as u32;
        // Some targets are exact multiples, which makes deficits tie.
        let raw: Vec<f64> = (0..b).map(|_| (rng.next_u64() % 5) as f64).collect();
        let sum: f64 = raw.iter().sum();
        let target = if sum > 0.0 {
            raw.iter().map(|x| x / sum).collect()
        } else {
            vec![1.0 / b as f64; b]
        };
        let counts = (0..b).map(|_| (rng.next_u64() % 8) as u32).collect();
        (target, counts, k)
    }

    #[test]
    fn allocator_and_threshold_equal_unit_by_unit_greedy() {
        let mut rng = Rng::new(11);
        let mut scratch = Waterfill::new();
        let mut d = Vec::new();
        for case in 0..2000 {
            let (target, counts, k) = random_case(&mut rng);
            deficits(&target, &counts, k, &mut d);
            let reference = greedy(d.len(), k, |a, t| d[a] - f64::from(t));
            let mut packet = vec![0; d.len()];
            track(&mut scratch, &d, k, &mut packet);
            let mut threshold = vec![0; d.len()];
            track_threshold(&mut scratch, &d, k, &mut threshold);
            assert_eq!(packet, reference, "packet, case {case}");
            assert_eq!(threshold, reference, "threshold, case {case}");
            assert_eq!(packet.iter().sum::<u32>(), k);
        }
    }

    #[test]
    fn threshold_assigns_the_largest_packet_to_a_single_edge() {
        let mut counts = [0];
        track_threshold(&mut Waterfill::new(), &[1.0], u32::MAX, &mut counts);
        assert_eq!(counts, [u32::MAX]);
        for d in [f64::INFINITY, f64::MAX, -f64::MAX, f64::NEG_INFINITY] {
            let mut counts = [0, 0];
            track_threshold(&mut Waterfill::new(), &[d, d], u32::MAX, &mut counts);
            assert_eq!(counts, [u32::MAX, 0]);
        }
    }

    #[test]
    fn zero_and_subnormal_cutoffs_need_at_most_one_probe_per_packet_bit() {
        use std::cell::Cell;
        let tiny = f64::from_bits(1);
        for d in [[0.; 7], [tiny, -tiny, 0., -0., 2. * tiny, tiny, -tiny]] {
            for k in [1, 3, 6, 7, 41, 1 << 31, u32::MAX] {
                let reads = Cell::new(0usize);
                let row = d.into_iter().inspect(|_| reads.set(reads.get() + 1));
                let mut counts = [0; 7];
                let rest = prefill(row, k, &mut counts);
                assert!(reads.get() <= d.len() * (2 + u32::BITS - k.leading_zeros()) as usize);
                assert_eq!(counts.iter().sum::<u32>() + rest, k);
                assert!(rest <= d.len() as u32);
            }
        }
    }

    #[test]
    fn bulk_packets_match_generic_ranks_at_precision_and_budget_limits() {
        let mut scratch = Waterfill::new();
        let tiny = f64::from_bits(1);
        let limit = (1_u64 << 52) as f64;
        for d in [
            [0.; 5],
            [-0., 0., tiny, -tiny, 3. * tiny],
            [1., 1. + f64::EPSILON, -0., 0., -1.],
            [limit - 0.5, limit - 1., 0., -limit + 1., -limit + 0.5],
            // Subtracting the visit count crosses the precision boundary.
            // Rounding can give two consecutive units the same score.
            [
                -limit + 0.5,
                -limit + 1.,
                -limit + 1.5,
                -limit + 2.,
                -limit + 3.,
            ],
            [limit, -limit, f64::MAX, f64::MAX, -f64::MAX],
            [f64::NEG_INFINITY, 2., f64::INFINITY, 1., f64::INFINITY],
        ] {
            for k in [1, 2, 4, 5, 6, 64, 1025, 1 << 31, u32::MAX - 1, u32::MAX] {
                let mut reference = [0; 5];
                scratch.assign(&mut reference, k, |a, t| d[a] - f64::from(t));
                let mut dense = [0; 5];
                track(&mut scratch, &d, k, &mut dense);
                let mut level = [0; 5];
                track_threshold(&mut scratch, &d, k, &mut level);
                let mut sparse = [0; 5];
                scratch.track_sparse(d.into_iter().enumerate().rev(), k, |i, n| sparse[i] = n);
                assert_eq!(dense, reference, "dense {d:?}, k={k}");
                assert_eq!(level, reference, "threshold {d:?}, k={k}");
                assert_eq!(sparse, reference, "sparse {d:?}, k={k}");
                assert_eq!(reference.iter().sum::<u32>(), k);
            }
        }
    }

    #[test]
    fn continuing_an_allocation_counts_only_new_visits_and_respects_caps() {
        let mut scratch = Waterfill::new();
        let mut counts = [u32::MAX, u32::MAX - 2, 7, 100];
        track(&mut scratch, &[0.; 4], 1_001, &mut counts);
        assert_eq!(counts, [u32::MAX, u32::MAX, 507, 599]);
    }

    #[test]
    fn sparse_and_dense_tracking_share_scratch_across_packet_sizes() {
        let mut space = Waterfill::new();
        for k in [20, 0, 1, 3, 9, 1] {
            let d = [3.0, 1.0, 3.0, -4.0];
            let mut sparse = Vec::new();
            space.track_sparse(d.into_iter().enumerate().rev(), k, |e, t| {
                sparse.push((e, t))
            });
            let mut base = [7, 3, 0, 2];
            let mut dense = base;
            track(&mut space, &d, k, &mut dense);
            for (i, n) in sparse {
                base[i] += n;
            }
            assert_eq!(base, dense);
        }
    }

    #[test]
    fn one_unit_follows_the_gumbel_interior_rule() {
        // argmax pi(a) - n(a) / (1 + sum n): (0.5 - 3/7, 0.3 - 1/7, 0.2 - 2/7) = (0.071, 0.157, -0.086).
        let target = [0.5, 0.3, 0.2];
        let counts = [3, 1, 2];
        let mut d = Vec::new();
        deficits(&target, &counts, 1, &mut d);
        let mut out = vec![0; 3];
        track(&mut Waterfill::new(), &d, 1, &mut out);
        assert_eq!(out, vec![0, 1, 0]);
    }

    #[test]
    fn a_packet_differs_from_sequential_steps() {
        // Three sequential steps give (1, 1, 1). One packet of three gives (0, 2, 1).
        let target = [0.05, 0.64, 0.31];
        let mut counts = vec![0_u32, 6, 3];
        let mut scratch = Waterfill::new();
        let mut d = Vec::new();
        let mut sequential = vec![0_u32; 3];
        for _ in 0..3 {
            deficits(&target, &counts, 1, &mut d);
            let mut step = vec![0; 3];
            track(&mut scratch, &d, 1, &mut step);
            for ((s, c), x) in sequential.iter_mut().zip(counts.iter_mut()).zip(&step) {
                *s += x;
                *c += x;
            }
        }
        assert_eq!(sequential, vec![1, 1, 1]);
        deficits(&target, &[0, 6, 3], 3, &mut d);
        let mut packet = vec![0; 3];
        track(&mut scratch, &d, 3, &mut packet);
        assert_eq!(packet, vec![0, 2, 1]);
    }
}
