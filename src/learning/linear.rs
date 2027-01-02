//! Linear regression, classification, and policy fitting for small feature sets.
//!
//! The feature map is part of the task. For example, fit a vector of state changes to the current state and action, then add the prediction to the current state in a simulator.

pub use super::FitError as Error;

/// A fixed linear map from `N` features to `M` predictions. Include a constant feature for an intercept.
///
/// The model owns one heap allocation. Predicting a row requires no allocation.
/// The solvers keep full weight matrices on the heap. Input and output vectors still use fixed arrays, so choose widths that fit on the caller's stack.
///
/// ```
/// use arbolearn::learning::linear::Linear;
///
/// // A one-feature predictor of both reward and displacement.
/// let model = Linear::fit([([1.0], [3.0, -1.0]), ([-1.0], [-3.0, 1.0])], 1e-6)?;
/// let [reward, delta] = model.predict([2.0]);
/// assert!((reward - 6.0).abs() < 1e-5);
/// assert!((delta + 2.0).abs() < 1e-5);
/// # Ok::<(), arbolearn::learning::linear::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Linear<const N: usize, const M: usize> {
    weights: Box<[[f64; M]; N]>,
}

/// Restore one row per input feature, in feature order, from an owned heap buffer.
/// This avoids passing an entire weight matrix on the stack. As with
/// [`Linear::from_weights`], both dimensions must be positive and all weights finite.
///
/// ```
/// use arbolearn::learning::linear::Linear;
/// let rows = vec![[0.5, 1.0], [-1.0, 2.0]];
/// let model = Linear::<2, 2>::try_from(rows)?;
/// assert_eq!(model.predict([2., 1.]), [0., 4.]);
/// # Ok::<(), arbolearn::learning::FitError>(())
/// ```
impl<const N: usize, const M: usize> TryFrom<Vec<[f64; M]>> for Linear<N, M> {
    type Error = Error;

    fn try_from(rows: Vec<[f64; M]>) -> Result<Self, Error> {
        Self::from_rows(rows)?.checked()
    }
}

impl<const N: usize, const M: usize> Linear<N, M> {
    // Build by row. Boxing a complete array can still put it on the stack in debug builds.
    fn zeros() -> Result<Self, Error> {
        Self::from_rows(vec![[0.; M]; N])
    }

    fn from_rows(rows: Vec<[f64; M]>) -> Result<Self, Error> {
        let weights = rows.try_into().map_err(|_| Error::Dimensions)?;
        Ok(Self { weights })
    }

    /// Minimize summed squared errors plus `penalty` times the sum of squared weights.
    ///
    /// A streaming QR factorization serves all outputs. It uses 32-row Householder panels for larger systems and Givens rotations for small systems, tails, and extreme coordinates. The fit needs `O(N² + NM)` working space and reads the data once. Use small feature sets with similarly scaled coordinates. All weights, including an explicit intercept, receive the same penalty.
    ///
    /// # Errors
    ///
    /// Requires positive dimensions, at least one row, a positive finite penalty, and finite data and results.
    pub fn fit(
        samples: impl IntoIterator<Item = ([f64; N], [f64; M])>,
        penalty: f64,
    ) -> Result<Self, Error> {
        Self::fit_rows(samples.into_iter().map(Ok), penalty)
    }

    fn fit_rows(
        samples: impl Iterator<Item = Result<([f64; N], [f64; M]), Error>>,
        penalty: f64,
    ) -> Result<Self, Error> {
        Self::factor(samples, penalty)?.solve()
    }

    fn factor(
        samples: impl Iterator<Item = Result<([f64; N], [f64; M]), Error>>,
        penalty: f64,
    ) -> Result<Factor<N, M>, Error> {
        let base = Factor::regularized(penalty)?;
        let mut rows = samples.peekable();
        if rows.peek().is_none() {
            return Err(Error::Empty);
        }
        let mut fit = _factor::LeastSquares::new(base, rows.size_hint().1.unwrap_or(usize::MAX));
        for sample in rows {
            let (x, y) = sample?;
            fit.add(x, y)?;
        }
        fit.finish()
    }

    /// Restore a previously fitted predictor. Use the same feature definitions and ordering at inference. This takes the whole array by value. For wide models, load the rows into a `Vec<[f64; M]>` and call `Linear::<N, M>::try_from(rows)`.
    ///
    /// # Errors
    ///
    /// Rejects zero widths and weights that are not finite.
    pub fn from_weights(weights: [[f64; M]; N]) -> Result<Self, Error> {
        Self {
            weights: Box::new(weights),
        }
        .checked()
    }

    fn checked(self) -> Result<Self, Error> {
        if N == 0 || M == 0 {
            return Err(Error::Dimensions);
        }
        if !self.weights.iter().flatten().all(|w| w.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(self)
    }

    /// One row per input feature, one column per output. Save this array and the feature definitions to use [`Self::from_weights`].
    pub fn weights(&self) -> &[[f64; M]; N] {
        &self.weights
    }

    /// Evaluate a feature vector. Uses ordinary floating-point arithmetic. Check the result before using unbounded or external inputs.
    #[must_use]
    pub fn predict(&self, features: [f64; N]) -> [f64; M] {
        self.predict_row(&features)
    }

    fn predict_row(&self, features: &[f64; N]) -> [f64; M] {
        let mut output = [0.0; M];
        for (feature, weights) in features.iter().zip(self.weights.iter()) {
            for (value, weight) in output.iter_mut().zip(weights) {
                *value += feature * weight;
            }
        }
        output
    }
}

mod _advantages;
mod _classification;
mod _factor;
mod _guarded;
mod _mask;
mod _newton;
mod _null;
mod _policy;
pub mod regulator;
#[cfg(feature = "search")]
pub mod tree;
use _factor::Factor;
#[cfg(test)]
mod _tests;
