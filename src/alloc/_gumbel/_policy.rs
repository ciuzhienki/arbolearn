//! Produce a training policy in action order from dense or sparse returns.

use super::{Touched, peak};

/// The same policy with a shared factor for every untouched edge. The target priors may differ from those used to route visits. Reuse both buffers and normalize in the original action order.
pub(crate) fn improve_touched(
    priors: &mut [f64],
    touched: &mut [Touched<u64>],
    missing: f64,
    scale: f64,
) {
    // Inputs are stored model probabilities or uniform fallback weights.
    // The winning slot alone keeps the normalizer in range, so no extra
    // pass or copy for arbitrary f64 weights is necessary.
    debug_assert!(
        priors
            .iter()
            .all(|&p| p == 0. || (f64::from(f32::from_bits(1))..=f64::from(f32::MAX)).contains(&p))
    );
    for edge in touched.iter_mut() {
        edge.prior = priors.get_mut(edge.edge).map_or(0.0, std::mem::take);
    }
    let unvisited = priors.iter().any(|&p| p > 0.0);
    let values = touched
        .iter()
        .filter(|e| e.prior > 0.0)
        .map(|e| e.q)
        .chain(unvisited.then_some(missing));
    let Some(top) = peak(values, scale) else {
        return;
    };
    if unvisited {
        let factor = top.factor(missing, scale);
        if factor != 1.0 {
            for p in priors.iter_mut() {
                *p *= factor;
            }
        }
    }
    for edge in touched {
        if edge.prior > 0.0
            && let Some(p) = priors.get_mut(edge.edge)
        {
            *p = edge.prior * top.factor(edge.q, scale);
        }
    }
    let sum = priors.iter().sum();
    if sum > 0. {
        top.normalize(priors, sum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::improved_policy;

    #[test]
    fn both_unvisited_and_visited_tails_keep_the_same_mass() {
        let priors = [1e-35, 1e35, 0.];
        for sign in [1., -1.] {
            let q = [0., -750. * sign, 1.];
            let mut expected = Vec::new();
            improved_policy(&priors, &q, sign, &mut expected);
            assert!(expected[1] > 0.);
            for edge in [0, 1] {
                let mut touched = [Touched {
                    edge,
                    q: q[edge],
                    count: 1,
                    prior: 0.,
                }];
                let mut actual = priors;
                improve_touched(&mut actual, &mut touched, q[1 - edge], sign);
                assert_eq!(actual.as_slice(), expected);
            }
        }
    }

    #[test]
    fn sparse_updates_match_a_dense_table_with_masked_and_zero_priors() {
        let mut checks = 0;
        for width in [0usize, 1, 2, 7, 32, 255, 4096] {
            for kept in [0, 1, width / 2, width] {
                for scale in [-2.0, 0.0, 1e-308, 5.0, 1e8] {
                    for missing in [-f64::MAX, 0.0, 0.75, f64::MAX] {
                        for mask in 0..6 {
                            let priors: Vec<_> = (0..width)
                                .map(|i| match mask {
                                    0 => 0.0,
                                    1 if i % 5 != 2 => 0.0,
                                    2 if i >= kept => 0.0,
                                    4 => 1.0 + (i % 7) as f64,
                                    5 => f64::from(f32::from_bits((1 + i % 7) as u32)),
                                    _ => (1.0 + (i % 7) as f64) / 8.,
                                })
                                .collect();
                            let mut q = vec![missing; width];
                            let mut touched = Vec::new();
                            for (edge, value) in q.iter_mut().enumerate().take(kept).rev() {
                                *value = match edge % 8 {
                                    0 => -f64::MAX,
                                    1 => f64::MAX,
                                    2 => missing,
                                    i => i as f64 / 8.0,
                                };
                                touched.push(Touched {
                                    edge,
                                    q: *value,
                                    prior: 0.125, // The target can use different priors after pruning.
                                    count: 1u64,
                                });
                            }
                            let mut expected = Vec::new();
                            improved_policy(&priors, &q, scale, &mut expected);
                            let mut actual = priors;
                            improve_touched(&mut actual, &mut touched, missing, scale);
                            assert_eq!(
                                actual, expected,
                                "width {width}, count {kept}, scale {scale}, mask {mask}"
                            );
                            checks += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checks, 3360);
    }
}
