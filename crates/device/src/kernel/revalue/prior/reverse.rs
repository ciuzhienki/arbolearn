//! Reciprocal policy for KL(prior || policy). One lane scans its
//! owner's visited edges. No extra tree or per-action scratch is needed.

use super::*;

#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub beta: f64,
    pub top: f64,
    pub largest: f64,
    pub scaled: f64,
    pub logs: bool,
}

#[cfg_attr(feature = "cuda", cube)]
fn log_prior(p: Projection, raw: f64) -> f64 {
    let prob = (raw / p.largest) / p.scaled;
    if prob >= f64::MIN_POSITIVE {
        prob.ln()
    } else {
        raw.ln() - (p.largest.ln() + p.scaled.ln())
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn weight(p: Projection, raw: f64, q: f64, z: f64) -> f64 {
    let mut w = 0.0_f64;
    if raw > 0. {
        if p.logs {
            // z is log(offset) here. A tiny winning prior can grow to
            // order one even if raw / largest would round to zero.
            let mut denominator = z;
            if q < p.top {
                let delta = p.top - q;
                let log_gap = p.beta.ln()
                    + if delta <= f64::MAX {
                        delta.ln()
                    } else {
                        (0.5 * p.top - 0.5 * q).ln() + 2.0_f64.ln()
                    };
                denominator = z.max(log_gap) + log_near_one((-(z - log_gap).abs()).exp());
            }
            w = (log_prior(p, raw) - denominator).exp();
        } else {
            w = ((raw / p.largest) / p.scaled) / (z - gap(q, p.top, p.beta));
        }
        w = w.max(rank::score(rank::key(0.) + 1u64));
    }
    w
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn solve(
    d: Layout,
    tree: &[u32],
    data: &[f64],
    lane: usize,
    actor: usize,
    p: Projection,
) -> f64 {
    let start = weights_start(d, lane);
    let mut right = 1.0_f64;
    if p.beta > 0. {
        let mut left = 0.0_f64;
        if p.logs {
            left = policy::lowest();
            right = 0.;
        }
        for a in 0..d.a {
            let child = edge(d, tree, lane, a);
            let raw = data[start + a * d.stride];
            if child != 0 && raw > 0. && data[payoff(d, child, actor)] == p.top {
                if p.logs {
                    left = left.max(log_prior(p, raw));
                } else {
                    left += (raw / p.largest) / p.scaled;
                }
            }
        }
        // As in arbolearn::root, 1/sum(w) is increasing and concave on
        // positive offsets. Its tangent at the lower bound usually
        // reaches machine precision in a handful of steps. Retain both
        // endpoints for rounding and for tiny positive winning priors.
        let mut trial = left;
        for i in 0..80u32 {
            let newton = !p.logs && i < 10u32 && trial > 0.;
            let mut z = trial;
            if p.logs {
                z = 0.5 * (left + right);
            } else if !newton && left < right {
                // At most 62 steps, even in the subnormal range.
                let lower = rank::key(left);
                z = rank::score(lower + (rank::key(right) - lower) / 2);
            }
            if z >= right || (z <= left && !newton) {
                break;
            }
            let mut total = 0.0_f64;
            let mut slope = 0.0_f64;
            for a in 0..d.a {
                let child = edge(d, tree, lane, a);
                let raw = data[start + a * d.stride];
                // The maximum only covers positive support. An excluded
                // score can exceed it and make the denominator exactly zero.
                if child != 0 && raw > 0. {
                    let q = data[payoff(d, child, actor)];
                    if p.logs {
                        total += weight(p, raw, q, z);
                    } else {
                        let denom = z - gap(q, p.top, p.beta);
                        let w = ((raw / p.largest) / p.scaled) / denom;
                        total += w;
                        slope += w / denom;
                    }
                }
            }
            let above = total > 1.;
            if above {
                left = z;
            } else if z > left {
                right = z;
            } else {
                // The initial lower bound can round to a mass of one.
                right = rank::score(rank::key(left) + 1u64);
                break;
            }
            if newton {
                let estimate = z + (total - 1.) * total / slope;
                trial = if left < estimate && estimate < right {
                    estimate
                } else if above {
                    rank::score(rank::key(z) + 1u64)
                } else {
                    rank::score(rank::key(z) - 1u64)
                };
                if trial <= left || trial >= right {
                    break;
                }
            }
        }
    }
    right
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_winner_never_enters_the_offset_solve() {
        let d = pass::report_layout(1, 3, 1);
        let tree = [1; 6];
        let mut data = [0.; 14];
        let start = weights_start(d, 0);
        data[start..start + 3].copy_from_slice(&[1., 1., 0.]);
        let p = Projection {
            beta: 1.,
            top: 0.,
            scaled: 2.,
            largest: 1.,
            logs: false,
        };
        for excluded in [0.5, 1., f64::MAX] {
            for (a, q) in [0., -1., excluded].into_iter().enumerate() {
                data[edge(d, &tree, 0, a)] = q;
            }
            let z = solve(d, &tree, &data, 0, 0, p);
            assert!((z - 0.5_f64.sqrt()).abs() < 1e-15, "offset {z}");
        }
    }

    #[test]
    fn sparse_reports_keep_the_upper_endpoint_of_full_bisection() {
        let mut rng = arbolearn::rng::Rng::new(73115);
        let d = pass::report_layout(1, 9, 1);
        let mut tree = [1; 12];
        tree[10] = 0;
        let mut data = [f64::NAN; 32];
        let start = weights_start(d, 0);
        for i in 0..4096 {
            let scale = [4., 900., 30.][i % 3];
            let mut largest = 0.0_f64;
            for a in 0..9 {
                let child = edge(d, &tree, 0, a);
                if child != 0 {
                    let raw = if a == 8 {
                        0.
                    } else {
                        (-scale * rng.open01()).exp2()
                    };
                    data[start + a] = raw;
                    largest = largest.max(raw);
                    data[child] = if a <= i % 3 {
                        0.
                    } else {
                        -(scale * (2. * rng.open01() - 1.)).exp2()
                    };
                }
            }
            let row = || {
                (0..9).filter_map(|a| {
                    let child = edge(d, &tree, 0, a);
                    (child != 0).then(|| (data[start + a], data[child]))
                })
            };
            let scaled = row().map(|(x, _)| x / largest).sum();
            let p = Projection {
                beta: 1.,
                top: 0.,
                scaled,
                largest,
                logs: false,
            };
            let mut lo = row()
                .filter(|&(_, q)| q == 0.)
                .map(|(x, _)| (x / largest) / scaled)
                .sum::<f64>()
                .to_bits();
            let mut hi = 1.0_f64.to_bits();
            while hi > lo + 1 {
                let mid = lo + (hi - lo) / 2;
                let z = f64::from_bits(mid);
                let sum = row().map(|(x, q)| weight(p, x, q, z)).sum::<f64>();
                if sum > 1. {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            assert_eq!(solve(d, &tree, &data, 0, 0, p).to_bits(), hi, "row {i}");
        }
    }
}
