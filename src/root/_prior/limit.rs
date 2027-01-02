//! Bound the relative entropy of a single root update.

use super::{Error, PriorValue};
use crate::root::_loss::Reference;

/// Direction of the KL penalty between the action prior `p` and the
/// chosen distribution `pi`. Both are restricted to positive prior support.
/// This direction also controls [`PriorUpdate::with_max_kl`] and the cost
/// reported under [`PriorValue::Soft`] or [`PriorValue::Transfer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KlDirection {
    /// `KL(pi || p)` produces exponential weights.
    #[default]
    PolicyToPrior,
    /// `KL(p || pi)` produces reciprocal weights.
    PriorToPolicy,
}

impl KlDirection {
    pub(super) fn penalty(self, reference: &Reference<'_>, policy: &[f64]) -> f64 {
        self.penalty_from(reference, policy, reference.probabilities())
    }

    fn penalty_from(
        self,
        reference: &Reference<'_>,
        policy: &[f64],
        normalized: impl Iterator<Item = f64>,
    ) -> f64 {
        match self {
            Self::PolicyToPrior => reference.divergence(policy, normalized),
            Self::PriorToPolicy => reference.reverse_divergence(policy, normalized),
        }
    }
}

/// Update a prior with the current player's action values.
///
/// By default the policy is proportional to `prior * exp(beta * Q)`.
/// [`Self::with_max_kl`] caps the selected divergence in nats by lowering
/// `beta` when necessary. Both distributions use the same eligible support.
/// The limit applies to the distribution before sampling or taking the mode.
/// It cannot certify the accuracy of Q or the quality of the chosen action.
///
/// ```
/// use arbolearn::root::{Branch, PriorUpdate, prior_targets};
/// let branches = [Branch::new('a', 0.), Branch::new('b', 4.)];
/// let update = PriorUpdate::new(10.).with_max_kl(0.02);
/// let result = prior_targets(0, branches, &[0.5, 0.5], update)?;
/// assert!((0.59..0.60).contains(&result.policy[1].1));
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriorUpdate {
    /// Direction of the penalty and optional constraint.
    pub direction: KlDirection,
    /// Maximum coefficient on the root player's value.
    pub inverse_temperature: f64,
    /// Optional relative entropy budget measured in nats.
    pub max_kl: Option<f64>,
    /// Whether to charge the relative entropy cost when reporting V.
    /// This never changes the policy selected from the supplied Q values.
    pub value: PriorValue,
}

impl From<f64> for PriorUpdate {
    fn from(scale: f64) -> Self {
        Self::new(scale)
    }
}

impl PriorUpdate {
    /// A fixed inverse temperature. Zero returns the conditional prior.
    #[must_use]
    pub const fn new(inverse_temperature: f64) -> Self {
        Self {
            direction: KlDirection::PolicyToPrior,
            inverse_temperature,
            max_kl: None,
            value: PriorValue::Expected,
        }
    }

    /// Maximize `E_pi[Q] - KL(p || pi) / beta` on the support of the
    /// prior `p`. At zero beta return the conditional prior. This uses
    /// the same reciprocal solver as regularized MCTS allocation. Supply
    /// beta in the units of the input scores. The allocator separately
    /// normalizes scores by their range and chooses beta from visit counts.
    ///
    /// At positive beta, `pi_i = p_i / (z + beta * (max Q - Q_i))`
    /// where `z` makes the probabilities sum to one. At the limits of
    /// floating point, positive posterior weights have a floor of the
    /// smallest positive `f64`. A zero prior always receives zero mass.
    ///
    /// ```
    /// use arbolearn::root::PriorUpdate;
    /// let mut pi = [0.; 2];
    /// let v = PriorUpdate::reverse_kl(1.).write_targets(&[0., 1.], &[1., 1.], &mut pi)?;
    /// assert!((v - 0.5_f64.sqrt()).abs() < 1e-14);
    /// assert_eq!(v, pi[1]);
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    #[must_use]
    pub const fn reverse_kl(inverse_temperature: f64) -> Self {
        Self {
            direction: KlDirection::PriorToPolicy,
            ..Self::new(inverse_temperature)
        }
    }

    /// Cap the selected divergence on this root.
    #[must_use]
    pub const fn with_max_kl(self, nats: f64) -> Self {
        Self {
            max_kl: Some(nats),
            ..self
        }
    }

    /// Choose the value objective at this decision. See [`PriorValue`]
    /// for the difference between evaluating a policy and paying for it.
    #[must_use]
    pub const fn with_value(self, value: PriorValue) -> Self {
        Self { value, ..self }
    }

    /// Check the coefficients before computing action values.
    ///
    /// # Errors
    ///
    /// Both the inverse temperature and the optional limit must be finite
    /// and nonnegative.
    pub fn check_parameters(self) -> Result<(), Error> {
        let invalid = |x: f64| x < 0. || !x.is_finite();
        if invalid(self.inverse_temperature) || self.max_kl.is_some_and(invalid) {
            return Err(Error::InvalidRule);
        }
        Ok(())
    }

    pub(super) fn coefficient(self) -> f64 {
        if self.max_kl == Some(0.) {
            0.
        } else {
            self.inverse_temperature
        }
    }

    pub(super) fn write(
        self,
        priors: &[f64],
        out: &mut [f64],
        rows: impl Iterator<Item = (f64, f64)> + Clone,
        top: super::PriorPeak,
    ) -> Result<Option<f64>, Error> {
        let beta = self.coefficient();
        match self.direction {
            KlDirection::PolicyToPrior => super::improve_at(rows.clone(), top, beta, out),
            KlDirection::PriorToPolicy => {
                if !super::reverse::project_from(top.value, rows.clone(), beta, out) {
                    return Err(Error::NoDecision);
                }
            }
        }
        let Some(limit) = self.max_kl else {
            return Ok(None);
        };
        if beta == 0. {
            return Ok(None);
        }

        let reference = Reference::new(priors)?;
        let initial = self.direction.penalty(&reference, out);
        if initial <= limit {
            return Ok(Some(initial));
        }
        // A normalized row plus reciprocal offsets when needed. Both
        // share one allocation, with space for 64 actions on the stack.
        // A valid f64 slice is short enough that doubling its length fits.
        let n = out.len();
        let scratch = if self.direction == KlDirection::PriorToPolicy {
            2 * n
        } else {
            n
        };
        Ok(crate::root::_scores::with_scratch::<128, _>(
            scratch,
            &mut Vec::new(),
            |buffer| {
                let (normalized, gaps) = buffer.split_at_mut(n);
                for (p, w) in normalized.iter_mut().zip(reference.probabilities()) {
                    *p = w;
                }
                // The original priors preserve support even if some normalized
                // probabilities rounded to zero.
                let mut project = |b, out: &mut [f64]| match self.direction {
                    KlDirection::PolicyToPrior => super::improve_at(rows.clone(), top, b, out),
                    KlDirection::PriorToPolicy => super::reverse::project_at(
                        rows.clone(),
                        top.value,
                        reference.scale(),
                        b,
                        gaps,
                        out,
                        normalized.iter().copied(),
                    ),
                };
                // For either direction, subtracting the optimality inequalities
                // at two coefficients shows KL is nondecreasing in beta.
                let mut current = beta;
                let (lower, kl) = capped_beta(beta, initial, limit, |b| {
                    current = b;
                    project(b, out);
                    self.direction
                        .penalty_from(&reference, out, normalized.iter().copied())
                });
                if lower != current {
                    project(lower, out);
                }
                kl
            },
        ))
    }
}

// The square root of KL is locally linear in beta at zero. Try
// secants on this scale, starting with the exact origin. Only keep
// trials strictly inside the bracket. Ordered bits provide a bounded
// fallback even if a useful scale is below 1e-300.
fn capped_beta(
    beta: f64,
    initial: f64,
    limit: f64,
    mut divergence: impl FnMut(f64) -> f64,
) -> (f64, Option<f64>) {
    let target = limit.sqrt();
    // Near the origin the policy change is proportional to sqrt(KL).
    // Scale relative precision accordingly. Keep the bracket no wider
    // than 1e-12 even when a tiny cap amplifies rounding in the KL.
    let margin = (16. * f64::EPSILON / target.min(1.)).min(5e-13);
    let (mut lower, mut upper) = (0u64, beta.to_bits());
    let (mut previous, mut height) = (0., 0.);
    let (mut b, mut kl) = (beta, initial);
    // The initial lower endpoint is conceptual. If no positive trial
    // passes, a priced read still measures the actual zero-tilt row.
    let mut penalty = None;
    let mut attempts = 0;
    loop {
        if kl <= limit {
            lower = b.to_bits();
            penalty = Some(kl);
        } else {
            upper = b.to_bits();
        }
        let lo = f64::from_bits(lower);
        let hi = f64::from_bits(upper);
        if upper - lower <= 1 || hi <= lo * (1. + 2. * margin) || kl == limit {
            return (lo, penalty);
        }
        let mut trial = f64::from_bits(lower + (upper - lower) / 2);
        if attempts < 16 {
            let y = kl.sqrt();
            let mut next = b;
            if height != y {
                next = b + (b - previous) * ((target - y) / (y - height));
                // When subtraction rounds away the last correction, try
                // to certify a narrow bracket on the opposite side.
                if (next - b).abs() <= margin * b {
                    next = if kl > limit {
                        b * (1. - margin)
                    } else {
                        b * (1. + margin)
                    };
                }
            }
            // Near a tiny cap, successive projections can round to the
            // same row or reverse a secant's slope. Take a local step
            // large enough to change a probability before falling back
            // to the midpoint of a potentially very wide bracket.
            if (target - y).abs() <= f64::EPSILON && (target - height).abs() <= f64::EPSILON {
                let step = (f64::EPSILON / target.max(f64::MIN_POSITIVE)).min(0.125);
                if step > margin {
                    // Once inside the rounding interval the slope is unreliable.
                    // Halve the bracket until the original precision is met.
                    next = if hi - lo <= 2. * step * b {
                        b
                    } else if kl > limit {
                        b * (1. - step)
                    } else {
                        b * (1. + step)
                    };
                }
            }
            if next > lo && next < hi {
                trial = next;
                attempts += 1;
            }
            (previous, height) = (b, y);
        }
        b = trial;
        kl = divergence(b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Branch, prior_targets};
    use crate::utility::GeneralSum;

    fn binary(p: f64, q: f64) -> f64 {
        p * (p / q).ln() + (1. - p) * ((1. - p) / (1. - q)).ln()
    }

    #[test]
    fn constraining_a_policy_is_stable_under_score_centering() -> Result<(), Error> {
        let q = [0.835897866082125, 0.19163735186828348, 0.45262316234555805];
        let centered = q.map(|v| v - q[1]);
        let p = [2., 5., 1.];
        for step in [PriorUpdate::new(4.), PriorUpdate::reverse_kl(4.)] {
            let step = step.with_max_kl(0.02);
            let mut first = [0.; 3];
            let mut second = [0.; 3];
            step.write_targets(&q, &p, &mut first)?;
            step.write_targets(&centered, &p, &mut second)?;
            for out in [&first, &second] {
                let kl = step.direction.penalty(&Reference::new(&p)?, out);
                assert!((0.02 - 1e-14..=0.02).contains(&kl), "{step:?} {kl}");
            }
            for (a, b) in first.into_iter().zip(second) {
                assert!((a - b).abs() < 1e-14);
            }
        }
        Ok(())
    }

    #[test]
    fn a_rounded_policy_plateau_keeps_a_tight_feasible_bracket() {
        // A model of a first-order probability change rounded near 1.
        for (slope, cap, max_probes) in [(2.16, 1e-15, 19), (2.45, 1e-22, 31)] {
            let cost = |b: f64| ((1. + slope * b) - 1.).powi(2);
            let mut calls = 0;
            let (best, measured) = capped_beta(3., cost(3.), cap, |b| {
                calls += 1;
                cost(b)
            });
            assert_eq!(measured, Some(cost(best)));
            assert!(cost(best) <= cap && cost(best * (1. + 1.1e-12)) > cap);
            assert!(calls <= max_probes, "{cap:e} took {calls} probes");
        }
    }

    #[test]
    fn interpolation_keeps_a_feasible_endpoint_across_scales() -> Result<(), Error> {
        let mut rng = crate::rng::Rng::new(95187);
        for i in 0..384 {
            let scale = [1., 1e-190, 1e200, 0.1, 1e4][i % 5];
            let p = std::array::from_fn::<_, 7, _>(|_| rng.open01().powi((i % 11) as i32));
            let q = std::array::from_fn::<_, 7, _>(|_| (2. * rng.open01() - 1.) * scale);
            let beta = if i % 7 == 0 {
                f64::MAX
            } else {
                10f64.powf(6. * rng.open01()) / scale
            };
            let cap = 10f64.powf(-12. * rng.open01());
            let reference = Reference::new(&p)?;
            for update in [PriorUpdate::new(beta), PriorUpdate::reverse_kl(beta)] {
                let mut actual = [0.; 7];
                update.with_max_kl(cap).write_targets(&q, &p, &mut actual)?;
                let kl = |pi: &[f64]| update.direction.penalty(&reference, pi);
                assert!(kl(&actual) <= cap, "case {i} {update:?}");
                // Independent search to one ulp, including plateaus.
                let mut expected = [0.; 7];
                let mut probe = |b| {
                    let at = PriorUpdate {
                        inverse_temperature: f64::from_bits(b),
                        ..update
                    };
                    at.write_targets(&q, &p, &mut expected).unwrap();
                    kl(&expected)
                };
                let (mut lo, mut hi) = (0, beta.to_bits());
                if probe(hi) > cap {
                    while hi - lo > 1 {
                        let mid = lo + (hi - lo) / 2;
                        if probe(mid) > cap {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    probe(lo);
                }
                for (x, y) in actual.into_iter().zip(expected) {
                    assert!((x - y).abs() < 1e-10, "case {i} {update:?} {x} {y}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn capped_prior_matches_the_binary_optimum_at_any_payoff_scale() {
        let cap = binary(0.8, 0.25);
        let update = PriorUpdate::new(f64::MAX).with_max_kl(cap);
        for value in [1., 1e-200, f64::MAX] {
            let arms = [
                Branch::new('a', GeneralSum([4., -value])),
                Branch::new('b', GeneralSum([1., value])),
                Branch::new('c', GeneralSum([8., value])),
            ];
            let target = prior_targets(1, arms, &[3., 1., 0.], update).unwrap();
            let p = target.policy[1].1;
            assert!((0.8 - p).abs() < 1e-9, "p={p} value={value}");
            assert!(binary(p, 0.25) <= cap + 1e-15);
            assert_eq!(target.policy[2].1, 0.);
            let [a, b] = target.value.unwrap().0;
            assert!((a - 1.6).abs() < 1e-9);
            assert!((b / value - 0.6).abs() < 1e-9);
        }
    }

    #[test]
    fn capped_prior_handles_subnormal_support_and_an_overflowing_sum() {
        let p = [f64::MAX, f64::MAX, f64::from_bits(1)];
        let arms = [Branch::new(0, 0.), Branch::new(1, 0.), Branch::new(2, 1.)];
        let target = prior_targets(0, arms, &p, PriorUpdate::new(1600.).with_max_kl(1.)).unwrap();
        let share = target.value.unwrap();
        assert!((0.0006..0.0008).contains(&share));
        let log_ratio = share.ln() + f64::MAX.ln() + 2f64.ln() - f64::from_bits(1).ln();
        let kl = share * log_ratio + (1. - share) * (-share).ln_1p();
        assert!((1. - kl).abs() < 2e-7 && kl <= 1. + 1e-12);
    }

    #[test]
    fn capped_prior_keeps_feasible_updates_and_rejects_invalid_limits() {
        let arms = [Branch::new(0, 0.), Branch::new(1, 1.)];
        let run = |update| prior_targets(0, arms, &[2., 1.], update);
        let update = PriorUpdate::new(1.);
        assert_eq!(run(update), run(update.with_max_kl(2.)));
        assert_eq!(run(PriorUpdate::new(0.)), run(update.with_max_kl(0.)));
        for invalid in [-1., f64::INFINITY, f64::NAN] {
            assert_eq!(run(update.with_max_kl(invalid)), Err(Error::InvalidRule));
            assert_eq!(
                run(PriorUpdate::new(invalid).with_max_kl(0.)),
                Err(Error::InvalidRule)
            );
        }
    }
}
