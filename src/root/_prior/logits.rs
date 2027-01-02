//! Calibrate a learned policy while preserving its support.

use super::{Error, PriorExample, PriorUpdate};

/// A policy in log space with a uniform reference on its positive support.
/// Use [`Self::example`] to fit a temperature on separate decisions.
/// A fresh decision can have a different number of actions.
///
/// ```
/// use arbolearn::root::{LogPolicy, PriorUpdate};
/// let mut policy = LogPolicy::new(&[1_f32, 2., 0.])?;
/// let update = PriorUpdate::fit_temperature(&[policy.example(&[1., 4., 0.])], 8.)?;
/// assert!((update.inverse_temperature - 2.).abs() < 1e-10);
/// policy.record(&[3., 1.])?;
/// let mut predicted = [0.; 2];
/// policy.write(update, &mut predicted)?;
/// assert!((predicted[0] - 0.9).abs() < 1e-10);
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct LogPolicy {
    scores: Vec<f64>,
    support: Vec<f64>,
}

impl LogPolicy {
    /// Store the relative weights of a discrete policy.
    ///
    /// # Errors
    ///
    /// Rejects negative or nonfinite entries and rows without positive mass.
    pub fn new<P: Copy + Into<f64>>(weights: &[P]) -> Result<Self, Error> {
        let mut row = Self::default();
        row.record(weights)?;
        Ok(row)
    }

    /// Replace this decision, reusing storage. [`Self::default`] starts
    /// empty and needs a successful call before use.
    ///
    /// # Errors
    ///
    /// As in [`Self::new`]. An error leaves the previous decision intact.
    pub fn record<P: Copy + Into<f64>>(&mut self, weights: &[P]) -> Result<(), Error> {
        let mut peak = 0_f64;
        for &w in weights {
            let p = w.into();
            if !p.is_finite() {
                return Err(Error::NonFinite);
            }
            if p < 0. {
                return Err(Error::InvalidRule);
            }
            peak = peak.max(p);
        }
        if peak == 0. {
            return Err(Error::NoDecision);
        }
        self.scores.clear();
        self.support.clear();
        self.scores.reserve(weights.len());
        self.support.reserve(weights.len());
        for &w in weights {
            let p = w.into();
            let x = if p == 0. {
                0.
            } else {
                super::relative_log(p, peak)
            };
            self.scores.push(x);
            self.support.push(f64::from(p > 0.));
        }
        Ok(())
    }

    /// Borrow a training example. [`PriorUpdate::fit_temperature`] checks
    /// the target and rejects positive mass on any excluded action.
    #[must_use]
    pub fn example<'a>(&'a self, target: &'a [f64]) -> PriorExample<'a> {
        PriorExample {
            scores: &self.scores,
            prior: &self.support,
            target,
        }
    }

    /// Write one probability per input slot. With [`PriorUpdate::new`]
    /// this normalizes `weight.powf(beta)` over positive inputs. Excluded
    /// slots keep zero mass even at zero inverse temperature.
    ///
    /// # Errors
    ///
    /// As in [`PriorUpdate::write_targets`]. Discard the output on error.
    pub fn write(&self, update: PriorUpdate, output: &mut [f64]) -> Result<(), Error> {
        update
            .write_targets(&self.scores, &self.support, output)
            .map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_support_is_stable_under_reuse() -> Result<(), Error> {
        let mut p = LogPolicy::new(&[0., 1., 2.])?;
        let mut out = [0.; 3];
        p.write(PriorUpdate::new(0.), &mut out)?;
        assert_eq!(out, [0., 0.5, 0.5]);
        assert_eq!(
            PriorUpdate::fit_temperature(&[p.example(&[1., 1., 1.])], 4.),
            Err(Error::InvalidRule)
        );
        for (data, cause) in [
            ([0., 0.], Error::NoDecision),
            ([-1., 2.], Error::InvalidRule),
            ([1., f64::NAN], Error::NonFinite),
        ] {
            assert_eq!(p.record(&data), Err(cause));
        }
        p.write(PriorUpdate::new(1.), &mut out)?;
        assert_eq!(out, [0., 1. / 3., 2. / 3.]);
        p.record(&[1_u32, 1])?;
        assert_eq!(
            p.write(PriorUpdate::new(2.), &mut out),
            Err(Error::Dimensions)
        );
        Ok(())
    }

    #[test]
    fn common_scale_cancels_before_taking_logs() -> Result<(), Error> {
        let reference = LogPolicy::new(&[1., 2., 3.])?;
        for factor in [0.25, f64::MIN_POSITIVE, 2_f64.powi(1000), f64::from_bits(1)] {
            let scaled = LogPolicy::new(&[factor, 2. * factor, 3. * factor])?;
            assert_eq!(scaled.scores, reference.scores);
        }
        Ok(())
    }

    #[test]
    fn adjacent_large_weights_remain_ordered_and_tiny_ones_eligible() -> Result<(), Error> {
        let p = LogPolicy::new(&[f64::MAX.next_down(), f64::MAX, f64::from_bits(1)])?;
        let mut out = [0.; 3];
        p.write(PriorUpdate::new(0.), &mut out)?;
        assert_eq!(out, [1. / 3.; 3]);
        p.write(PriorUpdate::new(1e17), &mut out)?;
        assert!(out[1] > 0.999);
        assert_eq!(out[2], 0.);
        Ok(())
    }
}
