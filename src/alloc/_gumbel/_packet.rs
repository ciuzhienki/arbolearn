//! Allocate visits over completed edges and the reachable part of the tail.

use super::{Touched, peak};
use crate::alloc::Waterfill;

#[allow(clippy::too_many_arguments)]
pub(super) fn allocate<const RAW: bool, C: Copy + Into<u64>>(
    scratch: &mut Waterfill,
    touched: &[Touched<C>],
    untouched: &[(usize, f64)],
    untouched_mass: f64,
    q_unvisited: f64,
    scale: f64,
    k: u32,
    out: &mut Vec<(usize, u32)>,
) {
    out.clear();
    if k == 0 {
        return;
    }
    // Only the public allocator takes arbitrary f64 weights. Check them during the existing passes over the reachable and touched edges.
    let mut wide = false;
    let mut check = |p: f64| {
        if RAW && p > 0. {
            wide |= !(f64::from(f32::from_bits(1))..=f64::from(f32::MAX)).contains(&p);
        }
        p
    };
    let reach = untouched.iter().take(k as usize);
    // Even after rounding, the aggregate must cover the reachable edges.
    let visible = reach.clone().map(|&(_, p)| check(p)).sum();
    let untouched_mass = check(untouched_mass.max(visible));
    let values = touched
        .iter()
        .filter(|e| check(e.prior) > 0.)
        .map(|e| e.q)
        .chain((untouched_mass > 0.).then_some(q_unvisited));
    let Some(top) = peak(values, scale) else {
        return;
    };
    let mut weights = std::mem::take(&mut scratch.weights);
    if wide {
        // Direct products can round distinct probabilities to one subnormal or overflow their sum. Normalize in log space. Only the unseen suffix needs a single extra slot, never a visit.
        let suffix = (untouched_mass - visible).max(0.);
        let rows = touched
            .iter()
            .map(|e| (e.prior, e.q))
            .chain(reach.clone().map(|&(_, p)| (p, q_unvisited)))
            .chain([(suffix, q_unvisited)]);
        weights.resize(touched.len() + reach.len() + 1, 0.);
        crate::root::improve_at(rows, top, scale, &mut weights);
        let total = touched.iter().map(|e| e.count.into() as f64).sum::<f64>() + f64::from(k);
        let deficits = touched
            .iter()
            .map(|e| (e.edge, e.count.into() as f64))
            .chain(reach.map(|&(edge, _)| (edge, 0.)))
            .zip(&weights)
            .map(|((edge, count), &p)| (edge, p * total - count));
        scratch.track_sparse(deficits, k, |edge, n| out.push((edge, n)));
    } else {
        // The normalizer and deficits need the same weights. Evaluate each exponential once, sharing one factor across untouched edges.
        let factor = |q| top.factor(q, scale);
        weights.clear();
        let mut z = 0.0;
        let mut total = 0.0;
        for e in touched {
            let w = if e.prior > 0.0 {
                e.prior * factor(e.q)
            } else {
                0.0
            };
            weights.push(w);
            z += w;
            total += e.count.into() as f64;
        }
        let unvisited = if untouched_mass > 0.0 {
            factor(q_unvisited)
        } else {
            0.0
        };
        z += untouched_mass * unvisited;
        total += f64::from(k);
        let deficits = touched
            .iter()
            .zip(&weights)
            .map(|(e, &w)| (e.edge, w / z * total - e.count.into() as f64))
            .chain(reach.map(|&(edge, prior)| (edge, prior.max(0.0) * unvisited / z * total)));
        scratch.track_sparse(deficits, k, |edge, n| out.push((edge, n)));
    }
    scratch.weights = weights;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::{deficits, improved_policy, track, track_improved};

    #[test]
    fn extreme_priors_preserve_the_winner_and_the_visit_budget() {
        let mut scratch = Waterfill::new();
        let mut out = Vec::new();
        for (sign, q) in [(1., [0., 1.]), (-1., [1., 0.])] {
            // The first pair of products rounds to the same subnormal despite log odds of `745 - 1074 * ln(2)`. The second pair has an overflowing sum.
            for (priors, scale) in [([1., f64::from_bits(1)], 745.), ([f64::MAX; 2], 0.5)] {
                let touched = [0, 1].map(|edge| Touched {
                    edge,
                    prior: priors[edge],
                    q: q[edge],
                    count: 1,
                });
                track_improved(
                    &mut scratch,
                    &touched,
                    &[],
                    0.,
                    0.,
                    sign * scale,
                    1,
                    &mut out,
                );
                assert_eq!(out, [(1, 1)]);
            }
            // A new edge needs more than a quarter of the target to beat the first edge after one visit. Rounding the exponential first gives exactly a quarter.
            let rare = f64::from_bits(1);
            let seen = [Touched {
                edge: 0,
                prior: 1.,
                q: q[0],
                count: 1,
            }];
            track_improved(
                &mut scratch,
                &seen,
                &[(1, rare)],
                rare,
                q[1],
                sign * 743.5,
                1,
                &mut out,
            );
            assert_eq!(out, [(1, 1)]);
        }
    }

    #[test]
    fn an_omitted_suffix_contributes_mass_without_receiving_visits() {
        let mut scratch = Waterfill::new();
        let mut policy = Vec::new();
        let mut d = Vec::new();
        let mut out = Vec::new();
        let counts = [3, 0, 0, 0, 0, 1];
        let q = [0., 0., 0., 0., 0., 1.];
        let unseen = [(1, 0.25), (2, 0.25), (3, 0.25), (4, 0.25)];
        for (rare, scale) in [(f64::from_bits(1), 744.), (0.125, 2.)] {
            let priors = [1., 0.25, 0.25, 0.25, 0.25, rare];
            improved_policy(&priors, &q, scale, &mut policy);
            let touched = [0, 5].map(|edge| Touched {
                edge,
                prior: priors[edge],
                q: q[edge],
                count: counts[edge],
            });
            for k in [1, 2, 3, 4, 9] {
                let mut dense = [0; 6];
                deficits(&policy, &counts, k, &mut d);
                track(&mut scratch, &d, k, &mut dense);
                let prefix = &unseen[..unseen.len().min(k as usize)];
                track_improved(&mut scratch, &touched, prefix, 1., 0., scale, k, &mut out);
                let mut sparse = [0; 6];
                for &(edge, visits) in &out {
                    sparse[edge] = visits;
                }
                assert_eq!(sparse, dense, "k={k}, scale={scale}");
                assert_eq!(sparse.iter().sum::<u32>(), k);
            }
        }
    }
}
