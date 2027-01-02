//! Learning from borrowed batches with caller-owned data and model state.
//!
//! For independent rows, [`split`] before fitting a [`Standardizer`]. Keep related observations in the same fold with [`grouped_folds`]. For forecasting, split in time order. Use the training transform unchanged at evaluation.
//!
//! - Fit a regression or classifier with [`linear::Linear`]. Use [`KMeans`] for unlabeled features.
//! - For incremental models, [`train_batches`] supplies references to [`Learner::update`]. Consume the iterator to perform the updates. Use [`EpochOrder`] for shuffling or [`BatchCursor`] to resume after an interruption.
//! - Use [`evaluate`] for one prediction at a time or [`evaluate_batches`] to amortize inference. Both give each row equal weight, including rows in a short final batch.
//!
//! For a scheduled optimizer, chain [`linear_warmup`] and [`cosine_decay`] at the cadence of optimizer steps.

pub mod linear;

mod _classification;
mod _data;
mod _folds;
mod _kmeans;
mod _order;
mod _standardizer;
mod _views;
pub use _classification::{cross_entropy, log_loss};
pub use _data::{evaluate, evaluate_batches, split, train_batches};
pub use _folds::{FoldError, grouped_folds};
pub use _kmeans::KMeans;
pub use _order::{BatchCursor, BatchState, EpochOrder};
pub use _standardizer::Standardizer;
pub use _views::{alternating_views, balanced_views, cyclic_views};

/// Invalid dimensions, regularization, training data or arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitError {
    Dimensions,
    Penalty,
    /// Invalid limit on the root mean square of the predictions.
    Limit,
    Empty,
    NonFinite,
    /// Invalid policy weights or teacher mass outside the prior support.
    Policy,
    /// The solver reached its limit before satisfying the stopping condition.
    NoConvergence,
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Dimensions => "incompatible dimensions, sample counts, or support",
            Self::Penalty => "expected a finite positive ridge penalty",
            Self::Limit => "expected a finite nonnegative RMS limit",
            Self::Empty => "expected at least one example",
            Self::NonFinite => "nonfinite features, targets, or arithmetic",
            Self::Policy => "expected valid distributions with teacher support inside the prior",
            Self::NoConvergence => "fit did not converge",
        })
    }
}

impl std::error::Error for FitError {}

/// An empty evaluation has no visits. Invalid decision rules and distributions are policy errors.
impl From<crate::root::Error> for FitError {
    fn from(error: crate::root::Error) -> Self {
        use crate::root::Error;
        match error {
            Error::Dimensions => Self::Dimensions,
            Error::NoVisits => Self::Empty,
            Error::NonFinite => Self::NonFinite,
            Error::NoDecision | Error::InvalidRule => Self::Policy,
        }
    }
}

/// Update a model from borrowed rows. Each row can hold features and a label, a sequence, or any other example. Use `Learner<[f64]>` for slices of different lengths in one batch. The learner owns the model and optimizer state and chooses how to aggregate the batch.
///
/// A closure can serve as a learner. This one fits a constant to scalar targets by tracking their mean across updates.
///
/// ```
/// use arbolearn::learning::Learner;
/// let (mut mean, mut count) = (0., 0);
/// let mut learner = |batch: &[&f64]| {
///     for &&target in batch {
///         count += 1;
///         mean += (target - mean) / f64::from(count);
///     }
///     Ok::<_, std::convert::Infallible>(mean)
/// };
/// assert_eq!(learner.update(&[&2., &4.])?, 3.);
/// assert_eq!(learner.update(&[&6.])?, 4.);
/// # Ok::<(), std::convert::Infallible>(())
/// ```
pub trait Learner<T: ?Sized> {
    type Report;
    type Error;

    /// Apply one update and report diagnostics. The caller owns sampling.
    fn update(&mut self, batch: &[&T]) -> Result<Self::Report, Self::Error>;
}

impl<T: ?Sized, R, E, F> Learner<T> for F
where
    F: FnMut(&[&T]) -> Result<R, E> + ?Sized,
{
    type Report = R;
    type Error = E;
    fn update(&mut self, batch: &[&T]) -> Result<R, E> {
        self(batch)
    }
}

/// Increase the learning rate linearly for `steps` optimizer updates. The first update uses `peak / steps` and the last uses `peak`. Returns `None` for an empty schedule, a rate that is zero or negative, or a rate that is not finite. This includes an initial rate that rounds to zero.
///
/// ```
/// use arbolearn::learning::{linear_warmup, cosine_decay};
/// let rates = linear_warmup(2, 0.02).unwrap()
///     .chain(cosine_decay(2, 0.02, 0.001).unwrap());
/// assert_eq!(rates.collect::<Vec<_>>(), [0.01, 0.02, 0.02, 0.001]);
/// ```
pub fn linear_warmup(
    steps: usize,
    peak: f64,
) -> Option<impl ExactSizeIterator<Item = f64> + DoubleEndedIterator> {
    if steps == 0 || !peak.is_finite() || peak / (steps as f64) <= 0. {
        return None;
    }
    Some((0..steps).map(move |i| {
        if i == 0 {
            peak / steps as f64
        } else if i + 1 == steps {
            peak
        } else {
            peak * ((i + 1) as f64 / steps as f64)
        }
    }))
}

/// Size the next `steps` optimizer updates on a half cosine from `initial` to `final_rate`, including both endpoints. One update uses `initial`. Returns `None` for an empty schedule or rates outside `0 < final_rate <= initial < infinity`.
///
/// This only supplies the step sizes. The learner keeps its optimizer state across all updates. For a flat prefix, chain repeated copies of `initial`.
///
/// ```
/// use arbolearn::learning::cosine_decay;
/// let mut rates = cosine_decay(3, 0.01, 0.001).unwrap();
/// assert_eq!(rates.next(), Some(0.01));
/// assert!((rates.next().unwrap() - 0.0055).abs() < 1e-16);
/// assert_eq!(rates.next(), Some(0.001));
/// ```
pub fn cosine_decay(
    steps: usize,
    initial: f64,
    final_rate: f64,
) -> Option<impl ExactSizeIterator<Item = f64> + DoubleEndedIterator> {
    if steps == 0 || !initial.is_finite() || !(final_rate > 0. && final_rate <= initial) {
        return None;
    }
    Some((0..steps).map(move |index| {
        if index == 0 {
            initial
        } else if index == steps - 1 {
            final_rate
        } else {
            let angle = std::f64::consts::PI * (index as f64 / (steps - 1) as f64);
            crate::utility::interpolate(initial, final_rate, 0.5 * (1. - angle.cos()))
        }
    }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn warmup_preserves_endpoints_and_rejects_an_unusable_first_step() {
        use super::linear_warmup;
        for steps in [1, 2, 11, 256] {
            let mut rates = linear_warmup(steps, f64::MAX).unwrap();
            assert_eq!(rates.len(), steps);
            assert_eq!(rates.next_back(), Some(f64::MAX));
            let v = linear_warmup(steps, 0.008).unwrap().collect::<Vec<_>>();
            assert_eq!(v[0], 0.008 / steps as f64);
            assert_eq!(v[steps - 1], 0.008);
            assert!(v.windows(2).all(|p| p[0] < p[1]));
        }
        for bad in [f64::NAN, f64::INFINITY, 0., -1., f64::from_bits(1)] {
            assert!(linear_warmup(2, bad).is_none());
        }
        assert!(linear_warmup(0, 0.1).is_none());
    }

    #[test]
    fn cosine_endpoints_and_order_are_stable() {
        use super::cosine_decay;
        let last = f64::from_bits(1);
        let mut rates = cosine_decay(513, f64::MAX, last).unwrap();
        assert_eq!(rates.len(), 513);
        assert_eq!(rates.next_back(), Some(last));
        assert!(rates.all(|x| x.is_finite() && x > 0.));
        for n in [1, 2, 3, 4, 527] {
            let rates = cosine_decay(n, 0.004, 0.0002).unwrap().collect::<Vec<_>>();
            assert!(rates.windows(2).all(|a| a[0] >= a[1]));
            assert_eq!(rates.last(), Some(if n == 1 { &0.004 } else { &0.0002 }));
        }
        assert!(cosine_decay(0, 1., 1.).is_none());
        for x in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(cosine_decay(3, x, 0.01).is_none());
            assert!(cosine_decay(3, 0.01, x).is_none());
        }
        assert!(cosine_decay(3, 0.01, 0.02).is_none());
    }
}
