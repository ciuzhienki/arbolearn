//! Residuals for online value normalization and paired UCT calibration.

use crate::{alloc::scaled_difference, root::Error, utility::Continuation};

/// Estimate an exploration coefficient in the task's return units from independent pairs of simulations. Within each pair use the same state, action, model, and continuation, but fresh randomness. Include a representative mix of decisions. No reference optimum is required.
///
/// The mean squared difference of two independent draws with the same distribution is twice their variance. Its square root gives the usual UCT coefficient `sqrt(2)` times a pooled standard deviation. Use it for [discrete UCT](crate::search::Interior::Uct), a [sampled game](crate::sampled::Config), or a [generative tree](crate::sampled::TreeConfig). Identical pairs give zero, leaving initial coverage and greedy allocation.
///
/// This is a scale estimate. Deterministic model bias, shared random draws, correlated returns, and missing rare events can all hide uncertainty.
/// Use separate trials to evaluate a changed allocator.
///
/// Call once for a frozen pilot, or accumulate across roots from the same task in constant space. Start a fresh estimator when the units, simulator, or continuation change.
///
/// ```
/// use arbolearn::{alloc::PairedExploration, sampled::TreeConfig};
/// let mut scale = PairedExploration::default();
/// let exploration = scale.observe([(1., 4.), (2., 6.)])?;
/// let config = TreeConfig { exploration, ..Default::default() };
/// assert!((config.exploration - 12.5_f64.sqrt()).abs() < 1e-12);
/// assert_eq!(scale.observe([(0., 0.), (2., 2.)])?, 2.5);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct PairedExploration {
    residuals: Residuals,
    tiny: f64,
    reduced_low: f64,
}

fn tiny_unit() -> f64 {
    // The smallest subnormal becomes 2^-474, with a normal square.
    2_f64.powi(-600)
}

impl PairedExploration {
    /// Add pairs and return the updated coefficient. Errors leave the estimator unchanged. Each pair has equal weight, regardless of the number of calls or how pairs are grouped.
    ///
    /// # Errors
    ///
    /// Requires finite returns, a total of 1 to `u64::MAX` observations and a representable coefficient.
    pub fn observe(&mut self, pairs: impl IntoIterator<Item = (f64, f64)>) -> Result<f64, Error> {
        let mut next = *self;
        for (a, b) in pairs {
            if !a.is_finite() || !b.is_finite() {
                return Err(Error::NonFinite);
            }
            if next.residuals.count == u64::MAX {
                return Err(Error::Dimensions);
            }
            // This estimate has no floor.
            let diff = a - b;
            if diff.abs() < f64::MIN_POSITIVE.sqrt() {
                next.tiny += (diff / tiny_unit()).powi(2);
            } else if !next.residuals.try_add_square(diff) {
                next.observe_reduced(a, b);
            }
            next.residuals.count += 1;
        }
        let c = next.coefficient()?;
        *self = next;
        Ok(c)
    }

    // Rounding an overflowing difference after rescaling can push a
    // finite RMS over the limit. Keep both words through the square.
    #[cold]
    fn observe_reduced(&mut self, a: f64, b: f64) {
        let factor = self.residuals.reduce();
        let d = Continuation::sum(a * factor, -b * factor);
        let square = d.scale(d.high).plus(d.scale(d.low));
        let total = Continuation {
            high: self.residuals.sum,
            low: self.reduced_low,
        }
        .plus(square);
        self.residuals.sum = total.high;
        self.reduced_low = total.low;
    }

    /// The pooled UCT coefficient, in the same units as the observations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoVisits`] before the first successful observation.
    pub fn coefficient(&self) -> Result<f64, Error> {
        let residuals = self.residuals;
        if residuals.count == 0 {
            return Err(Error::NoVisits);
        }
        let count = residuals.count as f64;
        let rms = if residuals.reduced {
            // Even 2^64 tiny differences are negligible next to one large one.
            // The first reduced square exceeds 2^-134, so its mean stays
            // normal even at the largest count. Correct the rounded mean
            // and square root together before restoring the original units.
            let mean = residuals.sum / count;
            let rem = (-mean).mul_add(count, residuals.sum) + self.reduced_low;
            let root = mean.sqrt();
            let error = (-root).mul_add(root, mean) + rem / count;
            (root + error / (2. * root)) / reduction()
        } else if residuals.sum == 0. {
            (self.tiny.sqrt() / count.sqrt()) * tiny_unit()
        } else {
            residuals.sum.sqrt().hypot(self.tiny.sqrt() * tiny_unit()) / count.sqrt()
        };
        rms.is_finite().then_some(rms).ok_or(Error::NonFinite)
    }
}

/// Ordinary differences keep their original units. If a difference exceeds 2^479, multiply every difference by 2^-546. Even the distance between opposite finite extremes then fits below 2^479, so squaring and adding up to 2^64 samples stays below 2^1022.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Residuals {
    sum: f64,
    count: u64,
    reduced: bool,
}

fn reduction() -> f64 {
    2_f64.powi(-546)
}

impl Residuals {
    pub fn observe(&mut self, child: f64, parent: f64) {
        if !self.try_add_square(child - parent) {
            self.observe_large(child, parent);
        }
        self.count += 1;
    }

    #[inline]
    fn try_add_square(&mut self, delta: f64) -> bool {
        if !self.reduced && delta.abs() <= 2_f64.powi(479) {
            self.sum += delta * delta;
            return true;
        }
        false
    }

    fn reduce(&mut self) -> f64 {
        let factor = reduction();
        if !self.reduced {
            // Multiplying the factors together first would underflow.
            self.sum = (self.sum * factor) * factor;
            self.reduced = true;
        }
        factor
    }

    #[cold]
    fn observe_large(&mut self, child: f64, parent: f64) {
        let factor = self.reduce();
        let d = scaled_difference(child, parent, factor);
        self.sum += d * d;
    }

    pub fn scale(self, max_visits: u64) -> f64 {
        self.standardizer()(max_visits)
    }

    /// Residuals change on backup. One descent can reuse the same denominator at every depth. Keep the division before rescaling.
    pub fn standardizer(self) -> impl Fn(u64) -> f64 + Copy {
        let units = if self.reduced { reduction() } else { 1.0 };
        let sigma = (self.sum / (2.0 * self.count.max(1) as f64)).sqrt();
        let denominator = sigma.max(1e-8 * units);
        move |max_visits| ((max_visits as f64).sqrt() / denominator) * units
    }

    #[cfg(test)]
    pub fn has_variation(&self) -> bool {
        self.count > 0 && self.sum > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exploration_is_translation_invariant_and_scales_with_rewards() -> Result<(), Error> {
        let raw = PairedExploration::default().observe([(3., 0.), (-1., 3.), (8., 8.)])?;
        assert!((raw - (25_f64 / 3.).sqrt()).abs() < 1e-14);
        for e in [-900, -512, 0, 512, 900] {
            let u = 2_f64.powi(e);
            let c = PairedExploration::default().observe([
                (4. * u, u),
                (0., 4. * u),
                (9. * u, 9. * u),
            ])?;
            assert!((c / u - raw).abs() < 1e-14);
        }
        let tiny = f64::from_bits(1);
        assert_eq!(PairedExploration::default().observe([(tiny, 0.)])?, tiny);
        assert_eq!(
            PairedExploration::default().observe([(f64::MAX, f64::MAX)])?,
            0.
        );
        let max = f64::MAX;
        assert_eq!(
            PairedExploration::default().observe([(max, -max), (1., 1.), (0., 0.), (2., 2.)])?,
            max
        );
        Ok(())
    }

    #[test]
    fn reject_invalid_samples_and_overflow() {
        assert_eq!(
            PairedExploration::default().observe([]),
            Err(Error::NoVisits)
        );
        for pair in [(f64::INFINITY, 0.), (0., f64::NAN), (f64::MAX, -f64::MAX)] {
            assert_eq!(
                PairedExploration::default().observe([pair]),
                Err(Error::NonFinite)
            );
        }
    }

    #[test]
    fn repeating_the_largest_finite_difference_keeps_a_finite_estimate() -> Result<(), Error> {
        let max = f64::MAX;
        let mut online = PairedExploration::default();
        for n in 1..=64 {
            let c = online.observe([(max, 0.)])?;
            assert!(c / max >= 1. - f64::EPSILON, "n={n}");
            let pairs = std::iter::repeat_n((0., max), n);
            assert_eq!(PairedExploration::default().observe(pairs)?, c);
        }
        let before = online.coefficient()?;
        assert_eq!(online.observe([(max, -max)]), Err(Error::NonFinite));
        assert_eq!(online.coefficient()?, before);
        Ok(())
    }

    #[test]
    fn paired_rms_resolves_both_sides_of_overflow() -> Result<(), Error> {
        // Work in units of half a spacing at MAX. Squaring the two
        // differences as integers gives a reference independent of sqrt.
        let unit = 2_f64.powi(970);
        let max = (1_u128 << 54) - 2;
        let x = 0x0013_a5e3_53f7_ced8_u128;
        let y = 0x0022_91a6_828b_5e06_u128;
        let squares = |b: u128| (max + x).pow(2) + b.pow(2);
        assert!(squares(y) > 2 * (max - 1).pow(2));
        assert!(squares(y) <= 2 * max.pow(2));
        assert!(squares(y + 6) > 2 * (max + 1).pow(2));

        let large = (f64::MAX, -(x as f64 * unit));
        let small = (y as f64 * unit, 0.);
        let over = ((y + 6) as f64 * unit, 0.);
        for pairs in [[large, small], [small, large]] {
            let mut online = PairedExploration::default();
            for _ in 0..16 {
                assert_eq!(online.observe(pairs)?, f64::MAX);
            }
            let swapped = pairs.map(|(a, b)| (b, a));
            assert_eq!(
                PairedExploration::default().observe(std::iter::repeat_n(swapped, 16).flatten())?,
                f64::MAX
            );
        }
        for pairs in [[large, over], [over, large]] {
            let mut online = PairedExploration::default();
            assert_eq!(online.observe(pairs), Err(Error::NonFinite));
            assert_eq!(online.coefficient(), Err(Error::NoVisits));
        }
        Ok(())
    }

    #[test]
    fn failed_batches_leave_the_pooled_estimate_intact() -> Result<(), Error> {
        let mut scale = PairedExploration::default();
        assert_eq!(scale.coefficient(), Err(Error::NoVisits));
        assert_eq!(scale.observe([(2., 5.)])?, 3.);
        assert_eq!(
            scale.observe([(0., 2.), (0., f64::NAN)]),
            Err(Error::NonFinite)
        );
        assert_eq!(scale.coefficient()?, 3.);
        let a = scale.observe([(0., 4.), (1., 1.)])?;
        let b = PairedExploration::default().observe([(2., 5.), (0., 4.), (1., 1.)])?;
        assert_eq!(a, b);
        Ok(())
    }

    #[test]
    fn changing_units_preserves_the_accumulated_sum() {
        let unit = 2_f64.powi(479);
        let mut noise = Residuals::default();
        noise.observe(unit, 0.);
        assert!(!noise.reduced);
        noise.observe(0., 2. * unit);
        assert!(noise.reduced);
        assert!((noise.scale(5) * unit - 2.).abs() < 1e-14);
        noise.observe(unit, unit);
        assert!((noise.scale(5) * unit - 6_f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn opposite_extremes_still_set_a_nonzero_scale() {
        let mut noise = Residuals::default();
        noise.observe(f64::MAX, -f64::MAX);
        assert!((noise.scale(2) * f64::MAX - 1.).abs() < 1e-14);
        for _ in 0..511 {
            noise.observe(-f64::MAX, f64::MAX);
        }
        assert!((noise.scale(2) * f64::MAX - 1.).abs() < 1e-14);
    }
}
