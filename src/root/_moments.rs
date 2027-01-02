//! Project a distribution over action vectors onto a diagonal Gaussian.

use super::{_mean::column_means, Error, TrainingTargets};

impl<A: AsRef<[f64]>, U> TrainingTargets<A, U> {
    /// Return the mean and population standard deviation of each action
    /// coordinate under the normalized root policy. Repeated proposals
    /// contribute separately. A constant coordinate has zero deviation.
    /// The returned center may lie outside a discrete set of legal actions.
    ///
    /// # Errors
    ///
    /// Requires valid [policy mass](Self::policy_mass) and finite, nonempty
    /// action vectors of the same length, including zero-weight proposals.
    ///
    /// ```
    /// use arbolearn::root::{Branch, Rule};
    /// let root = Rule::Visits.targets(0, [
    ///     Branch::new([1., 2.], 0.),
    ///     Branch::new([3., 2.], 1.),
    /// ])?;
    /// let (center, deviation) = root.action_moments()?;
    /// assert_eq!(center, [2., 2.]);
    /// assert_eq!(deviation, [1., 0.]);
    /// # Ok::<(),arbolearn::root::Error>(())
    /// ```
    pub fn action_moments(&self) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let mass = self.policy_mass()?;
        let (first, _) = self.policy.first().ok_or(Error::NoDecision)?;
        let width = first.as_ref().len();
        for (action, _) in &self.policy {
            let row = action.as_ref();
            if width == 0 || row.len() != width {
                return Err(Error::Dimensions);
            }
            if !row.iter().all(|x| x.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        Ok(diagonal(self.weighted_actions(), width, mass))
    }

    // Retain the original mass until the final reduction. Both the policy
    // projection and a learner fitting this teacher need the same support.
    pub(crate) fn weighted_actions(&self) -> impl Iterator<Item = (f64, &[f64])> + Clone {
        self.policy
            .iter()
            .filter(|(_, p)| *p > 0.)
            .map(|(x, p)| (*p, x.as_ref()))
    }
}

// Constant coordinates carry no information. Subtract first unless the
// difference itself overflows. A standardized residual can still fit.
pub(crate) fn residual(x: f64, mu: f64, s: f64) -> f64 {
    let d = x - mu;
    if s == 0. {
        0.
    } else if d.is_finite() {
        d / s
    } else {
        x / s - mu / s
    }
}

// Use the policy's own expectation for each coordinate. Scale the
// differences, not the observations. For two adjacent doubles, dividing
// both by their maximum before subtracting can change the spread.
pub(crate) fn diagonal<'a>(
    selected: impl Iterator<Item = (f64, &'a [f64])> + Clone,
    width: usize,
    mass: f64,
) -> (Vec<f64>, Vec<f64>) {
    // Keep the original weights through cancellation, as in a policy read.
    // The upper bound includes any slots skipped by the support filter.
    let slots = selected
        .size_hint()
        .1
        .unwrap_or_else(|| selected.clone().count());
    let mut center = vec![0.; width];
    let mut scales = vec![0.0_f64; width];
    column_means(selected.clone(), mass, slots, &mut center, &mut scales);
    for (_, row) in selected.clone() {
        for ((s, x), mu) in scales.iter_mut().zip(row).zip(&center) {
            *s = s.max((x - mu).abs());
        }
    }
    // An opposite-sign pair can have a distance above f64::MAX. Its
    // population deviation still fits. In this case scale both endpoints.
    for s in &mut scales {
        *s = s.min(f64::MAX);
    }
    // The exact center may round to one endpoint. Recenter the scaled
    // residuals to keep that last half-ulp out of the variance.
    let terms = selected.clone().map(|(w, x)| (w / mass, x));
    let mut shift = vec![0.; width];
    for (p, row) in terms.clone() {
        for (((a, &x), &mu), &s) in shift.iter_mut().zip(row).zip(&center).zip(&scales) {
            *a += p * residual(x, mu, s);
        }
    }
    let mut deviation = vec![0.; width];
    for (p, row) in terms {
        for ((((&x, &mu), &s), &a), v) in row
            .iter()
            .zip(&center)
            .zip(&scales)
            .zip(&shift)
            .zip(&mut deviation)
        {
            *v += p * (residual(x, mu, s) - a).powi(2);
        }
    }
    for (i, (((v, scale), mu), a)) in deviation
        .iter_mut()
        .zip(scales)
        .zip(&center)
        .zip(shift)
        .enumerate()
    {
        // A tiny weight can disappear on division by the batch size.
        // Recover the norm directly if squaring or normalization reached
        // the subnormal range. Constant coordinates need no second pass.
        let norm = if scale > 0. && *v < f64::MIN_POSITIVE {
            selected.clone().fold(0_f64, |norm, (w, row)| {
                let x = row.get(i).copied().unwrap_or(f64::NAN);
                norm.hypot(w.sqrt() * (residual(x, *mu, scale) - a))
            }) / mass.sqrt()
        } else {
            v.sqrt()
        };
        *v = norm.min(1.) * scale;
    }
    (center, deviation)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn targets<const N: usize>(policy: Vec<([f64; N], f64)>) -> TrainingTargets<[f64; N], f64> {
        TrainingTargets {
            policy,
            value: None,
        }
    }

    #[test]
    fn coordinates_match_the_independent_critic_even_after_cancellation() {
        let rows = targets(vec![
            ([1e18, 0.], 0.25),
            ([3., 1.], 0.25),
            ([-1e18, 2.], 0.25),
            ([-2., 3.], 0.25),
        ]);
        let (mu, d) = rows.action_moments().unwrap();
        assert_eq!(mu, [0.25, 1.5]);
        for i in 0..2 {
            assert_eq!(mu[i], rows.evaluate(|x| x[i]).unwrap());
        }
        assert!((d[0] / 1e18 - 0.5_f64.sqrt()).abs() < 1e-15);
        assert!((d[1] - 1.25_f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn centers_keep_the_policy_mass_until_after_cancellation() {
        let small = 2_f64.powi(-70);
        for offset in [f64::EPSILON, -f64::EPSILON] {
            let last = 0.25 + offset;
            let rows = targets(vec![
                ([-1., -1.], 0.625),
                ([0., 0.], 0.),
                ([5., 5.], 0.125),
                ([0., small], last),
            ]);
            let (mu, _) = rows.action_moments().unwrap();
            assert_eq!(mu, [0., last * small / (1. + offset)]);
            for (i, &center) in mu.iter().enumerate() {
                assert_eq!(center, rows.evaluate(|x| x[i]).unwrap());
            }
        }
    }

    #[test]
    fn column_means_and_spreads_match_independent_sparse_projections_bitwise() {
        let rows = targets(vec![
            ([1e18, -0., 7., -f64::MAX, 1.], 0.25),
            ([9.; 5], 0.),
            ([3., 0., 7., f64::MAX, -3.], 0.25),
            ([-1e18, -0., 7., 1., 2.], 0.25),
            ([-2., 0., 7., -1., 0.], 0.25 + f64::EPSILON),
            ([2., 0., 7., 1., 3.], f64::from_bits(1)),
        ]);
        let (center, spread) = rows.action_moments().unwrap();
        for i in 0..5 {
            let one = targets(rows.policy.iter().map(|(x, p)| ([x[i]], *p)).collect());
            let (mu, sd) = one.action_moments().unwrap();
            assert_eq!(center[i].to_bits(), mu[0].to_bits());
            assert_eq!(spread[i].to_bits(), sd[0].to_bits());
        }
    }

    #[test]
    fn a_unit_mass_still_recovers_a_sum_of_rounded_zero_products() {
        let u = f64::from_bits(1);
        let rows = targets(vec![
            ([0., 0., -0.], 1.),
            ([0.4, -0.4, 0.], u),
            ([0.4, -0.4, 0.], u),
        ]);
        let (center, _) = rows.action_moments().unwrap();
        assert_eq!(center[0], u);
        assert_eq!(center[1], -u);
        assert_eq!(center[2].to_bits(), (-0_f64).to_bits());
    }

    #[test]
    fn recenter_a_pair_with_an_unrepresentable_midpoint() {
        let x = 1e16_f64;
        let u = f64::from_bits(1);
        let rows = targets(vec![([x, 0., -u], 0.5), ([x.next_up(), 2. * u, u], 0.5)]);
        assert_eq!(
            rows.action_moments().unwrap(),
            (vec![x, u, 0.], vec![1., u, u])
        );
    }

    #[test]
    fn deviations_keep_rare_events_and_opposite_extremes() {
        let max = f64::MAX;
        for p in [0.5_f64, 0.125, 1e-80, f64::from_bits(1)] {
            let rows = targets(vec![([max], 1. - p), ([-max], p)]);
            let (_, d) = rows.action_moments().unwrap();
            let ratio = 2. * (p * (1. - p)).sqrt();
            assert!((d[0] / (ratio * max) - 1.).abs() < 1e-15);
        }
    }

    #[test]
    fn check_support_dimensions_and_all_proposals() {
        assert_eq!(
            targets::<1>(vec![]).action_moments(),
            Err(Error::NoDecision)
        );
        assert_eq!(
            targets(vec![([], 1.)]).action_moments(),
            Err(Error::Dimensions)
        );
        let bad: TrainingTargets<_, f64> = TrainingTargets {
            policy: vec![(vec![1.], 1.), (vec![1., 1.], 0.)],
            value: None,
        };
        assert_eq!(bad.action_moments(), Err(Error::Dimensions));
        assert_eq!(
            targets(vec![([1.], 1.), ([f64::NAN], 0.)]).action_moments(),
            Err(Error::NonFinite)
        );
    }
}
