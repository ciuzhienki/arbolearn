//! Restrict each learned output to its own feature set.

use super::{Error, Factor, Linear};

impl<const N: usize, const M: usize> Linear<N, M> {
    /// Fit with a structural zero for every forbidden coefficient.
    /// `allowed[feature][output]` follows the layout of [`Self::weights`].
    /// The remaining coefficients minimize the same regularized error as
    /// [`Self::fit`] subject to these constraints. An output with no permitted inputs predicts zero.
    ///
    /// Read the samples once. Reuse their triangular factor for all outputs, then solve one restricted system per output. The working space is `O(N² + NM)`, independent of the sample count.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// // Speed affects displacement. The control affects velocity.
    /// let data = [([2., 1.], [0.4, 0.8]), ([4., 1.], [0.8, 0.8])];
    /// let model = Linear::fit_masked(data, 1e-6, [[true, false], [false, true]])?;
    /// let [distance, acceleration] = model.predict([5., 0.]);
    /// assert!((distance - 1.).abs() < 1e-6);
    /// assert_eq!(acceleration, 0.);
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// The mask is a full array passed by value. Allow room for it on the stack.
    ///
    /// # Errors
    ///
    /// The checks in [`Self::fit`] apply to every feature and target, including those with no permitted connections.
    // Factor::rows yields exactly N rows. All column indices are below M.
    #[allow(clippy::indexing_slicing)]
    pub fn fit_masked(
        samples: impl IntoIterator<Item = ([f64; N], [f64; M])>,
        penalty: f64,
        allowed: [[bool; M]; N],
    ) -> Result<Self, Error> {
        let full = Self::factor(samples.into_iter().map(Ok), penalty)?;
        if allowed.iter().flatten().all(|&enabled| enabled) {
            return full.solve();
        }
        let mut out = Self::zeros()?;
        for j in 0..M {
            // The augmented QR includes the penalty already. Dropping columns in R leaves exactly the free least-squares problem up to a constant. Pin the discarded axes to zero with independent unit rows so that each diagonal entry stays nonzero.
            let mut reduced = Factor::<N, 1>::diagonal(0.)?;
            for (i, (mut row, targets)) in full.rows().enumerate() {
                for (x, mask) in row.iter_mut().zip(&allowed) {
                    if !mask[j] {
                        *x = 0.;
                    }
                }
                reduced.add(row, [targets[j]])?;
                if !allowed[i][j] {
                    let mut pin = [0.; N];
                    pin[i] = 1.;
                    reduced.add(pin, [0.])?;
                }
            }
            let fit = reduced.solve()?;
            for (row, &[w]) in out.weights.iter_mut().zip(fit.weights()) {
                row[j] = w;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_supports_match_independent_refits_on_correlated_features() {
        let samples = (0..137).map(|i| {
            let x = (i as f64 / 20.).sin();
            let y = x + 0.1 * (i as f64 / 7.).cos();
            ([x, y, 1.], [2. * x + 3. * y, y - x, 0.25])
        });
        for bits in 0..512 {
            let allowed =
                std::array::from_fn(|i| std::array::from_fn(|j| bits & (1 << (3 * i + j)) != 0));
            let fit = Linear::fit_masked(samples.clone(), 0.01, allowed).unwrap();
            for j in 0..3 {
                let reference = Linear::fit(
                    samples.clone().map(|(mut x, y)| {
                        for (v, mask) in x.iter_mut().zip(allowed) {
                            if !mask[j] {
                                *v = 0.;
                            }
                        }
                        (x, [y[j]])
                    }),
                    0.01,
                )
                .unwrap();
                for (i, mask) in allowed.iter().enumerate() {
                    assert!((fit.weights()[i][j] - reference.weights()[i][0]).abs() < 1e-10);
                    if !mask[j] {
                        assert_eq!(fit.weights()[i][j], 0.);
                    }
                }
            }
        }
        let open = Linear::fit_masked(samples.clone(), 0.01, [[true; 3]; 3]).unwrap();
        assert_eq!(open, Linear::fit(samples, 0.01).unwrap());
    }

    #[test]
    fn excluded_inputs_still_require_valid_training_rows() {
        assert_eq!(
            Linear::fit_masked([([f64::NAN], [1.])], 1., [[false]]),
            Err(Error::NonFinite)
        );
        assert_eq!(
            Linear::fit_masked([([0.], [1.])], 0., [[false]]),
            Err(Error::Penalty)
        );
        assert_eq!(Linear::fit_masked([], 1., [[false]]), Err(Error::Empty));
    }
}
