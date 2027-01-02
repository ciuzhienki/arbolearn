//! Reciprocal policy on a positive prior support. The same scalar
//! normalizer also serves the sparse reverse-KL allocator in search.

use super::{scaled_difference, with_policy};
use crate::rng::WeightScale;

/// Solve `sum_i p_i / (z + gap_i) = 1`. On the winners alone we
/// already have mass one at `left`. Unit offset is an upper bound.
/// Keep the upper endpoint. The final division fixes summation error.
pub(crate) fn reverse_offset(
    mut left: f64,
    terms: impl Iterator<Item = (f64, f64)> + Clone,
) -> f64 {
    let mut right = 1.0_f64;
    if left >= right {
        return right;
    }
    let mut z = left;
    // For M = sum(p / (z + gap)), (1/M)' = sum(p / (z + gap)^2) / M².
    // Cauchy-Schwarz gives (1/M)'' <= 0, so Newton from the lower
    // bound stays on that side in exact arithmetic. Keep a bracket for
    // rounding, and switch to bisection if a tiny winning prior stalls.
    for _ in 0..10 {
        if z == 0. || z >= right {
            break;
        }
        let mut mass = 0.;
        let mut slope = 0.;
        for (p, gap) in terms.clone() {
            let d = z + gap;
            let w = p / d;
            mass += w;
            slope += w / d;
        }
        let above = mass > 1.;
        if above {
            left = z;
        } else if z > left {
            right = z;
        } else {
            return left.next_up().min(right);
        }
        let estimate = z + (mass - 1.) * mass / slope;
        z = if left < estimate && estimate < right {
            estimate
        } else if above {
            z.next_up()
        } else {
            z.next_down()
        };
        if z <= left || z >= right {
            break;
        }
    }
    // Nonnegative offsets have ordered bits. Cap the remaining work at
    // 62 probes even if left is subnormal.
    while right.to_bits() - left.to_bits() > 1 {
        let mid = left.to_bits() + (right.to_bits() - left.to_bits()) / 2;
        let z = f64::from_bits(mid);
        let mass = terms.clone().map(|(p, gap)| p / (z + gap)).sum::<f64>();
        if mass > 1. {
            left = z;
        } else {
            right = z;
        }
    }
    right
}

#[cfg(feature = "search")]
pub(crate) fn project(
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    beta: f64,
    out: &mut [f64],
) -> bool {
    winner(rows.clone()).is_some_and(|top| project_from(top, rows, beta, out))
}

fn winner(rows: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    rows.filter_map(|(p, q)| (p > 0.).then_some(q))
        .reduce(f64::max)
}

// An unpriced update has a disposable input column. Read one prior
// immediately before replacing it, keeping only the solver's gap row.
pub(super) fn project_retained(
    scores: impl Iterator<Item = f64> + Clone,
    beta: f64,
    out: &mut [f64],
    scratch: &mut Vec<f64>,
) -> Result<(), super::Error> {
    let top = winner(out.iter().copied().zip(scores.clone())).ok_or(super::Error::NoDecision)?;
    let prior = WeightScale::new(out.iter().copied()).ok_or(super::Error::NoDecision)?;
    super::super::_scores::with_policy_in(out.len(), scratch, |gaps| {
        let rows = scores.map(|q| (q, PriorInput::Retained));
        project_row(rows, top, prior, beta, gaps, out);
    });
    Ok(())
}

pub(super) fn project_from(
    top: f64,
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    beta: f64,
    out: &mut [f64],
) -> bool {
    let Some(prior) = WeightScale::new(rows.clone().map(|(p, _)| p)) else {
        return false;
    };
    with_policy(out.len(), |gaps| {
        let normalized = rows.clone().map(|(p, _)| prior.probability(p));
        project_at(rows, top, prior, beta, gaps, out, normalized);
    });
    true
}

pub(super) fn project_at(
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    top: f64,
    prior: WeightScale,
    beta: f64,
    gaps: &mut [f64],
    out: &mut [f64],
    normalized: impl Iterator<Item = f64> + Clone,
) {
    let rows = rows
        .zip(normalized)
        .map(|((p, q), mass)| (q, PriorInput::Prepared { weight: p, mass }));
    project_row(rows, top, prior, beta, gaps, out);
}

// A constrained solve can supply a cached normalization. A retained
// root instead starts with the prior in the output column.
enum PriorInput {
    Retained,
    Prepared { weight: f64, mass: f64 },
}

fn project_row(
    rows: impl Iterator<Item = (f64, PriorInput)> + Clone,
    top: f64,
    prior: WeightScale,
    beta: f64,
    gaps: &mut [f64],
    out: &mut [f64],
) {
    let mut left = 0.;
    let mut all_equal = true;
    let mut extreme = false;
    for ((w, d), (q, input)) in out.iter_mut().zip(&mut *gaps).zip(rows.clone()) {
        let (p, mass) = match input {
            PriorInput::Prepared { weight, mass } => (weight, mass),
            PriorInput::Retained => (*w, prior.probability(*w)),
        };
        *w = mass;
        *d = 0.;
        if p > 0. {
            *w = w.max(f64::from_bits(1));
            if q == top {
                left += *w;
            } else {
                all_equal = false;
                *d = scaled_difference(top, q, beta);
            }
            if *w < f64::MIN_POSITIVE {
                // Log-space recomputes every gap. Preserve a raw prior
                // here only when its normalized mass lost precision.
                *d = p;
                extreme = true;
            } else {
                extreme |= !d.is_finite();
            }
        }
    }
    if beta == 0. || all_equal {
        return;
    }
    if extreme {
        logarithmic(rows.map(|(q, _)| q), top, beta, prior, gaps, out);
        return;
    }
    let z = reverse_offset(left, out.iter().copied().zip(gaps.iter().copied()));
    let mut total = 0.;
    for (w, &gap) in out.iter_mut().zip(&*gaps) {
        if *w > 0. {
            *w = (*w / (z + gap)).max(f64::from_bits(1));
            total += *w;
        }
    }
    for w in out {
        *w /= total;
    }
}

fn log_add(x: f64, y: f64) -> f64 {
    x.max(y) + (-(x - y).abs()).exp().ln_1p()
}

// The best action can have a prior too small to represent after
// normalization. The scaled gap can also overflow on a losing action.
// In either case keep both terms in logs until the probability is known.
fn logarithmic(
    scores: impl Iterator<Item = f64>,
    top: f64,
    beta: f64,
    prior: WeightScale,
    gaps: &mut [f64],
    out: &mut [f64],
) {
    let mut left = f64::NEG_INFINITY;
    let log_total = prior.peak.1.ln() + prior.mass.ln();
    for ((w, d), q) in out.iter_mut().zip(&mut *gaps).zip(scores) {
        if *w == 0. {
            *w = f64::NEG_INFINITY;
            *d = f64::NEG_INFINITY;
            continue;
        }
        // For subnormal masses the first pass saved the original positive
        // prior in this slot. Other masses can be logged directly.
        *w = if *w >= f64::MIN_POSITIVE {
            w.ln()
        } else {
            d.ln() - log_total
        };
        *d = if q == top {
            left = left.max(*w);
            f64::NEG_INFINITY
        } else {
            let diff = top - q;
            beta.ln()
                + if diff.is_finite() {
                    diff.ln()
                } else {
                    (0.5 * top - 0.5 * q).ln() + std::f64::consts::LN_2
                }
        };
    }
    let mut right = 0.;
    for _ in 0..80 {
        let z = f64::midpoint(left, right);
        if z <= left || z >= right {
            break;
        }
        let mass = out
            .iter()
            .zip(&*gaps)
            .map(|(&w, &d)| (w - log_add(z, d)).exp())
            .sum::<f64>();
        if mass > 1. {
            left = z;
        } else {
            right = z;
        }
    }
    let mut total = 0.;
    for (w, &d) in out.iter_mut().zip(&*gaps) {
        if w.is_finite() {
            *w = (*w - log_add(right, d)).exp().max(f64::from_bits(1));
            total += *w;
        } else {
            *w = 0.;
        }
    }
    for w in out {
        *w /= total;
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        root::{Branch, Error, PriorUpdate, PriorValue, policy_loss, prior_targets},
        utility::ZeroSum,
    };

    #[test]
    fn fast_offset_retains_the_original_upper_endpoint() {
        // Independent arithmetic bisection, including nearly tied actions,
        // very small winning mass, and gaps spanning hundreds of powers of two.
        let mut rng = crate::rng::Rng::new(8957);
        for i in 0..4096 {
            let mut row = [(0., 0.); 7];
            let mut total = 0.;
            for (j, (p, g)) in row.iter_mut().enumerate() {
                let scale = if i % 2 == 0 { 1000. } else { 4. };
                *p = (-scale * rng.open01()).exp2();
                if j > i % 3 {
                    *g = (scale * (2. * rng.open01() - 1.)).exp2();
                }
                total += *p;
            }
            for (p, _) in &mut row {
                *p /= total;
            }
            let mut lo = row
                .iter()
                .filter_map(|&(p, g)| (g == 0.).then_some(p))
                .sum::<f64>();
            let actual = super::reverse_offset(lo, row.into_iter());
            let mut hi = 1.;
            loop {
                let x = f64::midpoint(lo, hi);
                if x <= lo || x >= hi {
                    break;
                }
                if row.iter().map(|&(p, g)| p / (x + g)).sum::<f64>() > 1. {
                    lo = x;
                } else {
                    hi = x;
                }
            }
            assert_eq!(actual, hi, "{row:?}");
        }
    }

    #[test]
    fn reciprocal_binary_solution_and_price_use_the_selected_direction() -> Result<(), Error> {
        let q = [0., 1.];
        let mut pi = [0.; 2];
        let update = PriorUpdate::reverse_kl(1.);
        let value = update.write_targets(&q, &[1., 1.], &mut pi)?;
        let p = 0.5_f64.sqrt();
        assert!((value - p).abs() < 2e-15);
        assert!((pi[0] - (1. - p)).abs() < 2e-15);
        let mut priced = [0.; 2];
        let soft = update.with_value(PriorValue::Soft);
        let penalty = policy_loss(&[1., 1.], &pi)?.kl;
        let v = soft.write_targets(&q, &[1., 1.], &mut priced)?;
        assert_eq!(pi, priced);
        assert!((v - (p - penalty)).abs() < 2e-15);
        let frozen = soft.write_targets_with(&q, &[3., 3.], &[1., 1.], &mut pi)?;
        assert!((frozen - (3. - penalty)).abs() < 2e-15);
        assert!((penalty - policy_loss(&pi, &[1., 1.])?.kl).abs() > 1e-3);
        Ok(())
    }

    #[test]
    fn cap_uses_reverse_kl_and_cost_uses_the_requested_coefficient() -> Result<(), Error> {
        let cap = 0.5 * (4_f64 / 3.).ln();
        for beta in [3., 1e30, f64::MAX] {
            let rule = PriorUpdate::reverse_kl(beta)
                .with_max_kl(cap)
                .with_value(PriorValue::Soft);
            let mut out = [0.; 3];
            let v = rule.write_targets(&[0., 1., f64::MAX], &[3., 3., 0.], &mut out)?;
            let kl = policy_loss(&[3., 3., 0.], &out)?.kl;
            assert!(kl <= cap + 1e-15 && kl > cap - 1e-10);
            assert!((out[1] - 0.75).abs() < 1e-10);
            assert_eq!(out[2], 0.);
            assert!((v - (out[1] - kl / beta)).abs() < 3e-15);
        }
        Ok(())
    }

    #[test]
    fn reciprocal_extremes_keep_support_and_handle_overflowing_spans() -> Result<(), Error> {
        let mut pi = [0.; 3];
        let tiny = f64::from_bits(1);
        let big = f64::MAX;
        let v =
            PriorUpdate::reverse_kl(2.).write_targets(&[0., 1., 0.], &[big, tiny, 0.], &mut pi)?;
        assert!((v - 0.5).abs() < 3e-13, "{v} {pi:?}");
        assert_eq!(pi[2], 0.);
        let v =
            PriorUpdate::reverse_kl(1.).write_targets(&[-big, big, big], &[1., 2., 1.], &mut pi)?;
        assert!(v.is_finite() && pi[0] > 0. && pi[0] < f64::MIN_POSITIVE);
        assert!((pi[1] - 2. / 3.).abs() < 1e-14);
        let v = PriorUpdate::reverse_kl(big)
            .with_value(PriorValue::Soft)
            .write_targets(&[big, -big, 0.], &[1., 1., 0.], &mut pi)?;
        assert_eq!(v, big);
        assert_eq!(pi, [1., tiny, 0.]);
        let equal =
            PriorUpdate::reverse_kl(2.).write_targets(&[1.; 3], &[big, tiny, 0.], &mut pi)?;
        assert_eq!(equal, 1.);
        assert_eq!(pi, [1., tiny, 0.]);
        Ok(())
    }

    #[test]
    fn equal_marginals_and_non_decreasing_penalty_across_temperatures() -> Result<(), Error> {
        let mut rng = crate::rng::Rng::new(12035);
        for _ in 0..512 {
            let priors = std::array::from_fn::<_, 7, _>(|i| if i == 3 { 0. } else { rng.open01() });
            let scores = std::array::from_fn::<_, 7, _>(|_| rng.open01() * 4. - 2.);
            let mut last = 0.;
            let sum = priors.iter().sum::<f64>();
            for beta in [0., 1e-6, 0.25, 1., 4., 256.] {
                let mut pi = [0.; 7];
                let _ = PriorUpdate::reverse_kl(beta).write_targets(&scores, &priors, &mut pi)?;
                let div = policy_loss(&priors, &pi)?.kl;
                assert!(div + 1e-15 >= last);
                last = div;
                let mut alpha = None;
                for ((p, prior), q) in pi.into_iter().zip(priors).zip(scores) {
                    if prior == 0. {
                        assert_eq!(p, 0.);
                    } else {
                        let a = beta * q + prior / sum / p;
                        assert!((a - *alpha.get_or_insert(a)).abs() < 2e-12);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn multiplayer_transfer_and_dense_padding_agree() -> Result<(), Error> {
        let rule = PriorUpdate::reverse_kl(2.)
            .with_value(PriorValue::Transfer)
            .with_max_kl(0.1);
        let branches = [Branch::new(0, ZeroSum(0.)), Branch::new(2, ZeroSum(-1.))];
        let target = prior_targets(1, branches, &[1., 1.], rule)?;
        let mut policy = [1.; 3];
        let mut values = [0.; 2];
        let _ = rule.write_visited_with_cost(
            1,
            &[0., 0., f64::NAN, f64::NAN, -1., 1.],
            &[1, 0, 1],
            &[1., f64::NAN, 1.],
            &mut policy,
            &mut values,
        )?;
        assert_eq!(target.policy, [(0, policy[0]), (2, policy[2])]);
        assert_eq!(policy[1], 0.);
        assert_eq!(target.value, Some(ZeroSum(values[0])));
        assert_eq!(values[0], -values[1]);
        assert!(values[1] > 0.5 && values[1] < policy[2]);
        Ok(())
    }
}
