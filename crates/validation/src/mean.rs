//! Confidence bounds for an action followed by a fixed rollout policy.

use super::{ConfigError, parameters};
use arbolearn::utility::{Backup, Continuation};
use std::{fmt, ops::RangeInclusive};

/// A bounded sample could not be added. The accumulator stays unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SampleError {
    OutOfRange,
    TooMany,
}
impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OutOfRange => "return outside the declared range",
            Self::TooMany => "sample count would exceed 2^53",
        })
    }
}
impl std::error::Error for SampleError {}

/// Track a single conditional mean with constant storage. Each sample must have the same conditional expectation given all prior data. For example, always follow the same baseline after this action. Search backups with an evolving continuation policy generally violate this assumption.
///
/// Declare the return range and risk before sampling. For simultaneous bounds on multiple actions or states, divide the total risk among them. Use [`Self::anytime`] when the sample size can depend on the observations. Both methods return the full declared range before any observation.
///
/// ```
/// use arbolearn_validation::BoundedMean;
/// use arbolearn::root::guard_policy;
/// let mut value = BoundedMean::new(0. ..=1., 0.05)?;
/// // Ninety wins and ten losses from a fixed sample of 100 rollouts.
/// value.observe_n(1., 90)?;
/// value.observe_n(0., 10)?;
/// let bounds = [(0.6,0.6), value.fixed()];
/// assert_eq!(guard_policy(&[1.,0.], &[0.,1.], &bounds)?, [0.,1.]);
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundedMean {
    low: f64,
    high: f64,
    threshold: f64,
    count: u64,
    sum: Continuation,
}

impl BoundedMean {
    /// # Errors
    ///
    /// Requires finite bounds of positive finite width and `0 < risk < 1`.
    pub fn new(bounds: RangeInclusive<f64>, risk: f64) -> Result<Self, ConfigError> {
        let (low, high) = parameters(bounds, risk)?;
        Ok(Self {
            low,
            high,
            threshold: std::f64::consts::LN_2 - risk.ln(),
            count: 0,
            sum: Continuation::new(0.),
        })
    }

    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Include a single realized return.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::observe_n`].
    pub fn observe(&mut self, value: f64) -> Result<(), SampleError> {
        self.observe_n(value, 1)
    }

    /// Include `n` separate observations that happened to have the same return. Each must represent a real sample from the declared process. Replaying a stored outcome does not increase the count.
    ///
    /// # Errors
    ///
    /// Rejects non-finite or out-of-range values and totals above the largest consecutive integer representable in binary64.
    pub fn observe_n(&mut self, value: f64, n: u64) -> Result<(), SampleError> {
        if !(self.low..=self.high).contains(&value) {
            return Err(SampleError::OutOfRange);
        }
        if n > (1_u64 << 53) - self.count {
            return Err(SampleError::TooMany);
        }
        let x = (value - self.low) / (self.high - self.low);
        self.sum = self.sum.prepend(Backup {
            reward: x * n as f64,
            discount: 1.,
        });
        self.count += n;
        Ok(())
    }

    /// Invert the two one-sided Bernoulli Chernoff bounds at a predeclared sample count. Valid for any returns in the declared range. Repeated looks at different sample counts require a separate risk allocation or [`Self::anytime`].
    #[must_use]
    pub fn fixed(&self) -> (f64, f64) {
        self.bounds(fixed_lower)
    }

    /// Simultaneous confidence bounds for every sample count, including data-dependent stopping. Invert a family of constant fractional bets on the normalized returns and on their complements. See [the derivation](https://arxiv.org/abs/2010.09686) for the betting principle.
    #[must_use]
    pub fn anytime(&self) -> (f64, f64) {
        self.bounds(anytime_lower)
    }

    fn bounds(&self, lower: fn(f64, f64, f64) -> f64) -> (f64, f64) {
        if self.count == 0 {
            return (self.low, self.high);
        }
        let n = self.count as f64;
        let mean = (self.sum.value() / n).clamp(0., 1.);
        // Allow for normalization and rounding of the two tail estimates.
        let endpoint = |x| (lower(x, n, self.threshold).min(x) - 16. * f64::EPSILON).max(0.);
        let width = self.high - self.low;
        let lo = endpoint(mean).mul_add(width, self.low).next_down();
        let hi = (-endpoint(1. - mean)).mul_add(width, self.high).next_up();
        (lo.max(self.low), hi.min(self.high))
    }
}

fn fixed_lower(x: f64, n: f64, threshold: f64) -> f64 {
    if x == 0. {
        return 0.;
    }
    if x == 1. {
        return (-threshold / n).exp();
    }
    let mut lo = 0_f64;
    let mut hi = x;
    // The divergence from x to p decreases on 0 < p < x.
    for _ in 0..54 {
        let p = lo.midpoint(hi);
        if p == lo || p == hi {
            break;
        }
        let gap = x - p;
        let divergence = x * (gap / p).ln_1p() - (1. - x) * (gap / (1. - x)).ln_1p();
        if n * divergence >= threshold {
            lo = p;
        } else {
            hi = p;
        }
    }
    lo
}

fn anytime_lower(x: f64, n: f64, threshold: f64) -> f64 {
    if x == 0. {
        return 0.;
    }
    let mut lower = 0_f64;
    // For mean m the nonnegative factor 1-f+f*X/m has conditional
    // expectation one. Concavity bounds the log product below by
    // n*log(1-f) + n*x*log(1+f/((1-f)*m)). Solve for m directly.
    // Spend 1/(k*(k+1)) of this side's risk on fraction k.
    for k in 1..=28 {
        let f = if k == 1 {
            0.75
        } else {
            1. / f64::from(1_u32 << (k - 1))
        };
        let t = threshold + f64::from(k * (k + 1)).ln();
        let log_ratio = (t / n - (-f).ln_1p()) / x;
        lower = lower.max((f / (1. - f)) / log_ratio.exp_m1());
    }
    lower
}

#[cfg(test)]
mod tests;
