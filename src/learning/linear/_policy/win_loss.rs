//! A signed value is the mean of a policy on outcomes +1 and -1.
//! Opposite features reduce the two-class covariance to one row.
use super::{Decision, Error, Factor, Linear, Step, solve};

impl<const N: usize> Linear<N, 1> {
    /// Fit logits for bounded returns using two complementary outcomes.
    /// A return `y` in `[-1, 1]` gives the positive outcome mass
    /// `(1 + y) / 2`. A draw splits the mass equally. The logits for
    /// features `x` are `w·x` and `−w·x`. Read their signed expectation
    /// with [`Self::predict_win_loss`]. The summed cross entropy and
    /// ridge penalty match [`Self::fit_uniform_policy`].
    ///
    /// Keep returns in the same player coordinate throughout. The two
    /// masses constrain the mean. A single prediction cannot distinguish
    /// a forced draw from a fair gamble.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// let samples = [([1.], 1.), ([1.], 0.), ([1.], 1.)];
    /// let fit = Linear::fit_win_loss(&samples, 1e-6)?;
    /// assert!((fit.predict_win_loss([1.]) - 2. / 3.).abs() < 1e-6);
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires a nonempty sample, finite features, returns in range
    /// and a finite positive penalty. Rejects arithmetic or convergence
    /// failures as in [`Self::fit_uniform_policy`].
    pub fn fit_win_loss(rows: &[([f64; N], f64)], penalty: f64) -> Result<Self, Error> {
        let first = Factor::regularized(penalty)?;
        if rows.is_empty() {
            return Err(Error::Empty);
        }
        for (features, y) in rows {
            if !y.is_finite() || !features.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }
            if !(-1. ..=1.).contains(y) {
                return Err(Error::Policy);
            }
        }
        solve(rows, penalty, first, &mut [])
    }

    /// Expected signed return under opposite logits. As for
    /// [`Self::predict`], use finite inputs that keep the logit finite.
    #[must_use]
    pub fn predict_win_loss(&self, features: [f64; N]) -> f64 {
        let [z] = self.predict(features);
        z.tanh()
    }
}

impl<const N: usize> Decision<N> for ([f64; N], f64) {
    fn update(
        &self,
        model: &Linear<N, 1>,
        _: &mut [f64],
        step: Option<&mut Step<N>>,
    ) -> Result<f64, Error> {
        binary(model, &self.0, self.1, 1., step)
    }
}

// With pairwise comparisons the mass scales the loss and gradient,
// and its square root scales the row used in the QR decomposition.
pub(super) fn binary<const N: usize>(
    model: &Linear<N, 1>,
    x: &[f64; N],
    y: f64,
    mass: f64,
    step: Option<&mut Step<N>>,
) -> Result<f64, Error> {
    let [z] = model.predict(*x);
    if !z.is_finite() {
        return Err(Error::NonFinite);
    }
    // q^2 is the ratio of the smaller likelihood to the larger.
    // Keep q itself for the curvature, even if the ratio underflows.
    let q = (-z.abs()).exp();
    let ratio = q * q;
    let sign = z.signum();
    let error = 1. - sign * y;
    if let Some(step) = step {
        let scale = 2. / (1. + ratio);
        // Near a draw both terms in the tail formula round to
        // one. Subtract the means there to retain small returns.
        let residual = if z.abs() < 0.5 {
            y - z.tanh()
        } else {
            sign * (scale * ratio - error)
        };
        for (g, x) in step.descent.iter_mut().zip(x) {
            *g += (mass * residual) * x;
        }
        let length = mass.sqrt() * (scale * q);
        step.curvature.add(x.map(|v| length * v))?;
    }
    Ok(mass * ratio.ln_1p() + (mass * error) * z.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_to_two_opposite_actions_even_for_soft_targets() -> Result<(), Error> {
        let rows = [
            ([1., 1.], 1.),
            ([1., -0.4], -0.9),
            ([1., -1.], -1.),
            ([1., 0.1], 0.),
            ([1., 0.2], 0.7),
        ];
        for penalty in [1e-6, 0.5, 10.] {
            let pair = Linear::fit_win_loss(&rows, penalty)?;
            let full = Linear::fit_uniform_policy(
                rows.map(|(x, y)| [(x, 1. + y), (x.map(|f| -f), 1. - y)]),
                penalty,
            )?;
            for (x, _) in rows {
                let mut p = [0.; 2];
                full.write_policy(&[x, x.map(|f| -f)], &[1.; 2], &mut p)?;
                assert!((pair.predict_win_loss(x) - (p[0] - p[1])).abs() < 1e-8);
            }
        }
        Ok(())
    }

    #[test]
    fn draws_keep_representable_deviations_from_zero() -> Result<(), Error> {
        for y in [1e-13, -1e-14, 1e-30, -1e-30, 1e-200, -1e-200] {
            let model = Linear::fit_win_loss(&[([1.], y)], 1.)?;
            // The solution satisfies w + tanh(w) = y.
            let [w] = model.predict([1.]);
            assert!((w / y - 0.5).abs() < 1e-15, "{y} {w}");
        }
        Ok(())
    }

    #[test]
    fn bounded_targets_and_extreme_logits() -> Result<(), Error> {
        assert_eq!(Linear::<1, 1>::fit_win_loss(&[], 1.), Err(Error::Empty));
        for y in [1_f64.next_up(), (-1_f64).next_down()] {
            assert_eq!(Linear::fit_win_loss(&[([1.], y)], 1.), Err(Error::Policy));
        }
        assert_eq!(
            Linear::fit_win_loss(&[([0.], f64::NAN)], 1.),
            Err(Error::NonFinite)
        );
        assert_eq!(
            Linear::fit_win_loss(&[([f64::INFINITY], 0.)], 1.),
            Err(Error::NonFinite)
        );
        let m = Linear::from_weights([[f64::MAX]])?;
        for s in [-1., 1.] {
            assert_eq!(m.predict_win_loss([s]), s);
            assert_eq!(([s], s).update(&m, &mut [], None)?, 0.);
            assert_eq!(([s], 0.).update(&m, &mut [], None)?, f64::MAX);
        }
        Ok(())
    }
}
