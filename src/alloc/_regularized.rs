//! Reverse-KL target of Grill et al. (2020), on the positive prior support.
use super::{Extrema, Touched};

/// Replace priors with target probabilities. Equal-valued untouched edges may be represented by their aggregate prior. Width counts individual moves.
pub(crate) fn regularize(arms: &mut [Touched<u64>], width: usize, visits: u64) {
    let mut range = Extrema::EMPTY;
    let mut mass = 0.;
    let mut smallest = f64::MAX;
    for arm in arms.iter().filter(|a| a.prior > 0.) {
        range = range.include(arm.q);
        mass += arm.prior;
        smallest = smallest.min(arm.prior);
    }
    if mass == 0. {
        return;
    }
    // Express the gap in units of the observed value range. Halve the operands first if subtracting opposite finite extremes would overflow.
    let Extrema { lo, hi } = range;
    let factor = if (hi - lo).is_finite() { 1. } else { 0.5 };
    let range = factor * hi - factor * lo;
    let n = visits.max(1) as f64;
    let lambda = n.sqrt() / (n + width as f64);
    // The search store uses f32 priors. A caller with wider weights
    // could overflow the sum or lose a winning edge to underflow. Keep
    // those inputs intact for the logarithmic root projection.
    if !mass.is_finite() || smallest < mass * f64::MIN_POSITIVE {
        crate::root::with_policy(arms.len(), |out| {
            let scores = arms.iter().map(|a| {
                let q = if hi == lo || a.prior == 0. {
                    0.
                } else {
                    (factor * a.q - factor * hi) / range
                };
                (a.prior, q)
            });
            let ok = crate::root::project_reverse(scores, lambda.recip(), out);
            debug_assert!(ok);
            for (a, &p) in arms.iter_mut().zip(out.iter()) {
                a.prior = p;
            }
        });
        return;
    }
    for a in arms.iter_mut() {
        a.prior /= mass;
    }
    if lo == hi {
        return;
    }
    let mut left = 0.;
    for a in arms.iter_mut() {
        if a.prior > 0. {
            if a.q == hi {
                left += a.prior;
            }
            a.q = ((factor * hi - factor * a.q) / range) / lambda;
        } else {
            a.q = 0.;
        }
    }
    // Solve in z = (alpha - max Q) / lambda, avoiding cancellation.
    // The prior mass on the best actions bounds `z` below and total prior mass bounds it above.
    let right = crate::root::reverse_offset(left, arms.iter().map(|a| (a.prior, a.q)));
    let mut total = 0.;
    for a in arms.iter_mut() {
        a.prior /= right + a.q;
        total += a.prior;
    }
    for a in arms {
        a.prior /= total;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_kl_has_unit_mass_and_equal_marginals() {
        for n in [1, 40, 1 << 40, u64::MAX] {
            for priors in [[2., 3., 5.], [1e-35, 0., 1.], [0., 1., 1.]] {
                let mut arms: Vec<_> = priors
                    .iter()
                    .zip([1., 0.3, 0.])
                    .enumerate()
                    .map(|(edge, (&prior, q))| Touched {
                        edge,
                        prior,
                        q,
                        count: 0,
                    })
                    .collect();
                regularize(&mut arms, 3, n);
                assert!((arms.iter().map(|a| a.prior).sum::<f64>() - 1.).abs() < 1e-14);
                let lambda = (n as f64).sqrt() / (n as f64 + 3.);
                let low = if priors[0] == 0. { 0.3 } else { 1. };
                let mut alpha = None;
                for ((a, p), q) in arms.iter().zip(priors).zip([1., 0.3, 0.]) {
                    if p == 0. {
                        assert_eq!(a.prior, 0.);
                    } else {
                        let v = q / low + lambda * (p / priors.iter().sum::<f64>()) / a.prior;
                        assert!((v - *alpha.get_or_insert(v)).abs() < 1e-13);
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_tracker_and_dense_root_use_the_same_reciprocal_projection() {
        for visits in [0, 1, 2, 32, 1024, u64::MAX] {
            let priors = [2., 0., 3., 5.];
            let q = [1., 200., 0.3, 0.];
            let mut arms = priors
                .into_iter()
                .zip(q)
                .enumerate()
                .map(|(edge, (prior, q))| Touched {
                    edge,
                    prior,
                    q,
                    count: 0,
                })
                .collect::<Vec<_>>();
            regularize(&mut arms, 4, visits);
            let n = visits.max(1) as f64;
            let update = crate::root::PriorUpdate::reverse_kl((n + 4.) / n.sqrt());
            let mut pi = [0.; 4];
            update.write_targets(&q, &priors, &mut pi).unwrap();
            for (a, p) in arms.iter().zip(pi) {
                assert!((a.prior - p).abs() < 2e-15);
            }
        }
    }

    #[test]
    fn extreme_raw_weights_keep_the_winning_edge() {
        let tiny = f64::from_bits(1);
        for prior in [[1., tiny], [1e10, tiny], [f64::MAX; 2], [tiny, tiny]] {
            for scores in [[0., 1.], [1., 1.], [-f64::MAX, f64::MAX]] {
                let mut arms = [0, 1].map(|edge| Touched {
                    edge,
                    prior: prior[edge],
                    q: scores[edge],
                    count: 0,
                });
                regularize(&mut arms, 2, 1);
                let mut pi = [0.; 2];
                let _ = crate::root::PriorUpdate::reverse_kl(3.)
                    .write_targets(&[f64::from(scores[0] == scores[1]), 1.], &prior, &mut pi)
                    .unwrap();
                for (a, p) in arms.iter().zip(pi) {
                    assert!(a.prior > 0. && (a.prior - p).abs() < 1e-14);
                }
                if scores[0] < scores[1] && prior[0] != prior[1] {
                    assert!((pi[1] - 2. / 3.).abs() < 2e-13);
                }
            }
        }
    }

    #[test]
    fn regularized_target_is_affine_invariant_and_respects_ties() {
        let policy = |q: [f64; 3]| {
            let mut edges: Vec<_> = q
                .into_iter()
                .enumerate()
                .map(|(edge, q)| Touched {
                    edge,
                    q,
                    prior: (edge + 1) as f64,
                    count: 0,
                })
                .collect();
            regularize(&mut edges, 3, 32);
            edges.into_iter().map(|a| a.prior).collect::<Vec<_>>()
        };
        assert_eq!(policy([5.; 3]), [1. / 6., 2. / 6., 3. / 6.]);
        assert_eq!(policy([0., 1., 2.]), policy([-f64::MAX, 0., f64::MAX]));
        assert_eq!(policy([0., 1., 2.]), policy([-7., -4., -1.]));
    }
}
