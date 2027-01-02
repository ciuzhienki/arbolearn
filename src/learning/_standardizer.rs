//! Fit a fixed feature transform using the same distribution moments as a root policy.

use super::FitError;
use crate::root::{diagonal, residual};

/// A fixed mean and population standard deviation for each feature.
///
/// Fit on training rows only. Apply the same transform to future inputs.
/// Constant columns always map to zero, including on unseen rows. Add a
/// constant intercept **after** this transform if the model needs one.
///
/// ```
/// use arbolearn::learning::{FitError, Standardizer};
/// let train = [([1., 7.], 0), ([5., 7.], 1)];
/// let scale = Standardizer::fit(train.iter().map(|(x, _)| x))?;
/// assert_eq!(scale.transform([7., 8.])?, [2., 0.]);
/// # Ok::<(), FitError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Standardizer<const N: usize> {
    center: [f64; N],
    deviation: [f64; N],
}

impl<const N: usize> Standardizer<N> {
    /// Give each training row equal weight. The input iterator must replay
    /// the same rows on each pass. This takes O(rows × N) work and O(N)
    /// extra space with a borrowed slice iterator.
    ///
    /// # Errors
    ///
    /// Rejects empty data, zero feature width, and non-finite values.
    pub fn fit<'a, I>(rows: I) -> Result<Self, FitError>
    where
        I: IntoIterator<Item = &'a [f64; N]>,
        I::IntoIter: Clone,
    {
        if N == 0 {
            return Err(FitError::Dimensions);
        }
        let rows = rows.into_iter();
        let mut count = 0_usize;
        for row in rows.clone() {
            if !row.iter().all(|x| x.is_finite()) {
                return Err(FitError::NonFinite);
            }
            count += 1;
        }
        if count == 0 {
            return Err(FitError::Empty);
        }
        let (mean, spread) = diagonal(rows.map(|x| (1., x.as_slice())), N, count as f64);
        Self::from_moments(
            mean.try_into().map_err(|_| FitError::Dimensions)?,
            spread.try_into().map_err(|_| FitError::Dimensions)?,
        )
    }

    /// Save the center and population deviation with the fitted model.
    #[must_use]
    pub fn moments(self) -> ([f64; N], [f64; N]) {
        (self.center, self.deviation)
    }

    /// Restore a frozen transform without reading training rows.
    ///
    /// # Errors
    ///
    /// Rejects zero width, negative deviations, and non-finite inputs.
    pub fn from_moments(center: [f64; N], deviation: [f64; N]) -> Result<Self, FitError> {
        if N == 0 {
            return Err(FitError::Dimensions);
        }
        if !center.iter().chain(&deviation).all(|x| x.is_finite()) {
            return Err(FitError::NonFinite);
        }
        if deviation.iter().any(|s| *s < 0.) {
            return Err(FitError::Dimensions);
        }
        Ok(Self { center, deviation })
    }

    /// Center and scale one observation in place on a copy of the array.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite input or result, even on constant columns.
    pub fn transform(&self, mut row: [f64; N]) -> Result<[f64; N], FitError> {
        for ((x, &mu), &scale) in row.iter_mut().zip(&self.center).zip(&self.deviation) {
            if !x.is_finite() {
                return Err(FitError::NonFinite);
            }
            *x = residual(*x, mu, scale);
            if !x.is_finite() {
                return Err(FitError::NonFinite);
            }
        }
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Branch, Rule};

    #[test]
    fn uniform_policy_and_training_features_have_the_same_population_moments() {
        let rows = [[1., 1., -3.], [5., 1., 4.], [1., 1., -3.], [5., 1., 6.]];
        let fit = Standardizer::fit(&rows).unwrap();
        let (mean, deviation) = fit.moments();
        let support = rows.map(|x| Branch::new(x, 0.));
        let root = Rule::Visits.targets(0, support).unwrap();
        let (mu, sd) = root.action_moments().unwrap();
        assert_eq!(mu, mean);
        assert_eq!(sd, deviation);
        assert_eq!(mean, [3., 1., 1.]);
        assert_eq!(deviation, [2., 0., 16.5_f64.sqrt()]);
        let restored = Standardizer::from_moments(mean, deviation).unwrap();
        assert_eq!(restored.transform([7., 8., 1.]), Ok([2., 0., 0.]));
    }

    #[test]
    fn training_split_and_parameters_stay_frozen_during_prediction() {
        let rows = [(0., [-3., 2.]), (1., [3., 2.]), (1., [30., 4.])];
        let fit = Standardizer::fit(rows.iter().take(2).map(|pair| &pair.1)).unwrap();
        assert_eq!(fit.transform([30., 4.]), Ok([10., 0.]));
        assert_eq!(fit.transform([1., f64::NAN]), Err(FitError::NonFinite));
        assert_eq!(fit.moments(), ([0., 2.], [3., 0.]));
    }

    #[test]
    fn reject_invalid_moments_and_keep_large_representable_ratios() {
        assert_eq!(Standardizer::<1>::fit(&[]), Err(FitError::Empty));
        assert_eq!(Standardizer::fit(&[[]]), Err(FitError::Dimensions));
        assert_eq!(
            Standardizer::fit(&[[f64::INFINITY]]),
            Err(FitError::NonFinite)
        );
        assert!(Standardizer::from_moments([0.], [-1.]).is_err());
        assert!(Standardizer::from_moments([0.], [f64::NAN]).is_err());
        let fit = Standardizer::from_moments([-f64::MAX], [f64::MAX]).unwrap();
        assert_eq!(fit.transform([f64::MAX]), Ok([2.]));
    }
}
