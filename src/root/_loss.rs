//! Score one root distribution against another, on the original support.

use super::Error;
use crate::rng::WeightScale;

/// Information quantities for a policy target `p` and a prediction `q`.
/// All logarithms are natural. No probability floor is applied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyLoss {
    /// Entropy of the target. This is the lowest possible cross entropy.
    pub entropy: f64,
    /// Expected negative log probability assigned to a target draw.
    pub cross_entropy: f64,
    /// Relative entropy `KL(p || q)`, the excess loss over the target entropy.
    pub kl: f64,
}

/// Measure a root policy or visit distribution against matching predictions.
///
/// Both slices contain nonnegative weights in the same slot order. Each side is normalized independently. Combine slots first when measuring the loss of a physical action shared by several proposals. A positive target with zero predicted weight gives infinite loss and divergence.
///
/// ```
/// use arbolearn::root::policy_loss;
/// let loss = policy_loss(&[0., 8.], &[3., 1.])?;
/// assert_eq!(loss.entropy, 0.);
/// assert_eq!(loss.cross_entropy, 4_f64.ln());
/// assert_eq!(loss.kl, loss.cross_entropy);
/// # Ok::<(),arbolearn::root::Error>(())
/// ```
///
/// # Errors
///
/// Rejects unequal lengths, non-finite or negative weights, and rows with no positive entry.
pub fn policy_loss(target: &[f64], prediction: &[f64]) -> Result<PolicyLoss, Error> {
    if target.len() != prediction.len() {
        return Err(Error::Dimensions);
    }
    let labels = Reference::new(target)?;
    let model = Reference::new(prediction)?;
    let (mut entropy, mut cross_entropy, mut kl) = (0., 0., 0.);
    for (&label, &score) in target.iter().zip(prediction) {
        let p = labels.scale.probability(label);
        if label > 0. && score == 0. {
            // Even a normalized weight that rounds to zero has support.
            cross_entropy = f64::INFINITY;
            kl = f64::INFINITY;
        } else {
            if p > 0. {
                cross_entropy -= p * model.log_probability(score);
            }
            kl += model.term(score, p);
        }
        if p > 0. {
            entropy -= p * p.ln();
        }
    }
    Ok(PolicyLoss {
        entropy,
        cross_entropy,
        kl,
    })
}

// A negative entry can end the peak scan early. Check the whole row for non-finite values on failure so their position cannot change the error.
#[inline]
pub(crate) fn checked_scale(weights: &[f64]) -> Result<WeightScale, Error> {
    WeightScale::new(weights.iter().copied()).ok_or_else(|| {
        if weights.iter().all(|x| x.is_finite()) {
            Error::NoDecision
        } else {
            Error::NonFinite
        }
    })
}

// A finite, positive weight can normalize to zero. Keep the logarithm of the normalizer as well as the scale used by root sampling.
pub(super) struct Reference<'a> {
    weights: &'a [f64],
    scale: WeightScale,
    log_total: f64,
}

impl<'a> Reference<'a> {
    pub(super) fn new(weights: &'a [f64]) -> Result<Self, Error> {
        let scale = checked_scale(weights)?;
        Ok(Self {
            weights,
            scale,
            log_total: scale.peak.1.ln() + scale.mass.ln(),
        })
    }

    pub(super) fn scale(&self) -> WeightScale {
        self.scale
    }

    pub(super) fn probabilities(&self) -> impl Iterator<Item = f64> + '_ {
        self.weights.iter().map(|&raw| self.scale.probability(raw))
    }

    fn log_probability(&self, raw: f64) -> f64 {
        let q = self.scale.probability(raw);
        if q >= f64::MIN_POSITIVE {
            q.ln()
        } else {
            raw.ln() - self.log_total
        }
    }

    // Sum nonnegative p*ln(p/q) - p + q terms. The correction sums to zero for two distributions and avoids cancellation near p=q.
    fn term(&self, raw: f64, p: f64) -> f64 {
        Self::corrected(p, self.scale.probability(raw), raw, self.log_total)
    }

    fn corrected(p: f64, q: f64, raw: f64, log_total: f64) -> f64 {
        if p == 0. {
            return q;
        }
        let delta = p - q;
        if delta.abs() <= 0.125 * q {
            // For t = (p-q)/(p+q), log(p/q) = 2 atanh(t).
            // Combine the linear term with -delta before rounding.
            // Here |t| <= 1/15. After t^13 the log remainder is at most 2 |t|^15 / (15 (1-t^2)), below one unit in the last place of this term for normal results before rounding the arithmetic.
            let t = delta / (p + q);
            let r = t * t;
            let a = 1. / 11. + r / 13.;
            let b = 1. / 7. + r * (1. / 9. + r * a);
            let c = 1. / 3. + r * (1. / 5. + r * b);
            return t * (delta + 2. * p * r * c);
        }
        let log_ratio = if delta.abs() <= 0.5 * q {
            (delta / q).ln_1p()
        } else if q >= f64::MIN_POSITIVE {
            (p / q).ln()
        } else {
            p.ln() + log_total - raw.ln()
        };
        (p * log_ratio - delta).max(0.)
    }

    /// Measure the original distribution against the new one, keeping the same nonnegative correction near equality as `divergence`.
    pub(super) fn reverse_divergence(
        &self,
        updated: &[f64],
        normalized: impl Iterator<Item = f64>,
    ) -> f64 {
        // The projection already normalized q. Normalizing it again can introduce another rounding and perturb a very small KL cap.
        self.weights
            .iter()
            .zip(updated)
            .zip(normalized)
            .map(|((&raw, &q), p)| {
                if raw > 0. && q == 0. {
                    f64::INFINITY
                } else {
                    Self::corrected(p, q, q, 0.)
                }
            })
            .sum()
    }

    pub(super) fn divergence(&self, updated: &[f64], normalized: impl Iterator<Item = f64>) -> f64 {
        self.weights
            .iter()
            .zip(updated)
            .zip(normalized)
            .map(|((&raw, &p), q)| Self::corrected(p, q, raw, self.log_total))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_visits_and_zeros_share_support() -> Result<(), Error> {
        let max = f64::MAX;
        let tiny = f64::from_bits(1);
        let equal = policy_loss(&[1., 0., 1.], &[max, 0., max])?;
        assert_eq!(equal.entropy, 2f64.ln());
        assert_eq!(equal.kl, 0.);
        assert_eq!(equal.cross_entropy, equal.entropy);
        let tail = policy_loss(&[0., 1.], &[max, tiny])?;
        assert_eq!(tail.cross_entropy, max.ln() - tiny.ln());
        assert_eq!(tail.cross_entropy, tail.kl);
        let missing = policy_loss(&[max, tiny], &[1., 0.])?;
        assert_eq!(missing.kl, f64::INFINITY);
        assert_eq!(missing.cross_entropy, f64::INFINITY);
        Ok(())
    }

    #[test]
    fn stable_excess_loss_for_close_predictions() -> Result<(), Error> {
        let x = policy_loss(&[1., 1.], &[1. - 1e-9, 1. + 1e-9])?;
        assert!((x.kl - 5e-19).abs() < 1e-24);
        let x = policy_loss(&[5., 1., 0.], &[1., 2., 4.])?;
        assert!((x.cross_entropy - x.entropy - x.kl).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn relative_entropy_keeps_the_quadratic_term_within_a_few_ulps() {
        for d in [1., 3., 5., 19., 317.] {
            let gap = d * f64::EPSILON;
            for sign in [-1., 1.] {
                let x = sign * gap;
                // (1+x)log(1+x)-x = x^2/2 - x^3/6 + O(x^4).
                let want = gap * gap * (0.5 - x / 6.);
                let got = Reference::corrected(1. + x, 1., 1., 0.);
                assert!((got - want).abs() <= want * 4. * f64::EPSILON);
            }
        }
    }

    #[test]
    fn relative_entropy_crosses_the_series_cutoff_smoothly() {
        // Evaluate p*ln(p)-p+1 with 100 decimal digits before rounding.
        for (p, want) in [
            (1.125, 0.007505915113431386),
            (0.875, 0.008160031453542705),
            (1.125f64.next_up(), 0.007505915113431413),
            (0.875f64.next_down(), 0.008160031453542719),
        ] {
            let got = Reference::corrected(p, 1., 1., 0.);
            assert!((got - want).abs() <= want * 20. * f64::EPSILON);
        }
    }

    #[test]
    fn reject_invalid_distributions() {
        assert_eq!(policy_loss(&[], &[1.]), Err(Error::Dimensions));
        for (weights, error) in [
            ([0., 0.], Error::NoDecision),
            ([-1., 2.], Error::NoDecision),
            ([1., f64::NAN], Error::NonFinite),
            ([f64::INFINITY, 1.], Error::NonFinite),
            ([-1., f64::NAN], Error::NonFinite),
        ] {
            assert_eq!(policy_loss(&weights, &[1., 1.]), Err(error));
            assert_eq!(policy_loss(&[1., 1.], &weights), Err(error));
        }
        assert_eq!(policy_loss(&[0.], &[f64::NAN]), Err(Error::NoDecision));
    }
}
