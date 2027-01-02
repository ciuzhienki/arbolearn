//! Fit a residual correction subject to a training error limit.

use super::{_factor::LeastSquares, Error, Factor, Linear};
use crate::root::Products;

impl<const N: usize, const M: usize> Linear<N, M> {
    /// Learn a correction to an existing predictor. Supply features, desired change (target minus baseline), and a flag marking a group to protect.
    /// Add [`Self::predict`] to the baseline when applying the model.
    ///
    /// Start with [`Self::fit`] on all samples. Increase the relative weight of the marked observations until their total squared error over all outputs is at most that of the baseline. This is an aggregate check on the supplied group. It gives no guarantee on individual rows or on new data. An empty group leaves the ordinary fit unchanged.
    ///
    /// Two triangular factors keep each multiplier trial independent of sample count. Recheck the constraint on the original rows before returning. When no finite multiplier succeeds, try fitting in the null space of the protected features. Return zero weights if even that candidate violates the original constraint after rounding.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// let fit = Linear::fit_guarded(&[([1.], [1.], true), ([1.], [8.], false)], 1.)?;
    /// let [correction] = fit.predict([1.]);
    /// assert!((correction - 2.).abs() < 1e-9);
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::fit`]. The extra factorizations and error comparisons also require finite arithmetic.
    pub fn fit_guarded(
        samples: &[([f64; N], [f64; M], bool)],
        penalty: f64,
    ) -> Result<Self, Error> {
        Self::constrained(samples, penalty, None)
    }

    /// Fit regularized least squares subject to a common absolute limit on the predictions for a marked group. Include all training rows in the loss. The constrained quantity is `sqrt(mean(prediction²))`
    /// over all marked rows and outputs. Mark rows with known zero returns, for example, to bound the training RMSE on draws independently of the network that supplied the features.
    ///
    /// A nonzero target on a marked row still affects the objective.
    /// The limit always measures distance from zero. For residuals this instead bounds the size of a change to an existing predictor.
    /// See [`Self::fit_guarded`] for a bound relative to its error.
    /// Empty groups impose no constraint. A zero limit leaves freedom only in directions invisible to the marked group.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// let rows = [([1., 0.], [0.], true), ([1., 0.], [2.], false),
    ///             ([0., 1.], [2.], false)];
    /// let model = Linear::fit_rms_limited(&rows, 1., 0.25)?;
    /// let [draw] = model.predict([1., 0.]);
    /// assert!((draw - 0.25).abs() < 1e-9 && draw <= 0.25);
    /// assert!((model.predict([0., 1.])[0] - 1.).abs() < 1e-9);
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::fit_guarded`]. The limit must be finite and nonnegative.
    pub fn fit_rms_limited(
        samples: &[([f64; N], [f64; M], bool)],
        penalty: f64,
        limit: f64,
    ) -> Result<Self, Error> {
        if !limit.is_finite() || limit < 0. {
            return Err(Error::Limit);
        }
        Self::constrained(samples, penalty, Some(limit))
    }

    fn constrained(
        samples: &[([f64; N], [f64; M], bool)],
        penalty: f64,
        limit: Option<f64>,
    ) -> Result<Self, Error> {
        // The two constraints differ only in the protected response and the allowed increase in squared error from zero weights.
        // Form that allowance once, before compressing the rows.
        let response = |y| if limit.is_some() { [0.; M] } else { y };
        let mut slack = Products::zero();
        let mut all = LeastSquares::new(Factor::regularized(penalty)?, samples.len());
        if samples.is_empty() {
            return Err(Error::Empty);
        }
        let mut group = LeastSquares::new(Factor::diagonal(0.)?, samples.len());
        let mut marked = false;
        let mut exact = true;
        for &(x, y, protect) in samples {
            all.add(x, y)?;
            if protect {
                marked = true;
                if let Some(maximum) = limit {
                    for _ in 0..M {
                        slack.add(-maximum, maximum);
                    }
                    exact &= maximum == 0.;
                } else {
                    exact &= y.iter().all(|&r| r == 0.);
                }
                group.add(x, response(y))?;
            }
        }
        let all = all.finish()?;
        if !marked {
            return all.solve();
        }
        let group = group.finish()?;
        let plain = all.clone().solve()?;
        let check = |model: &Self| {
            model.accepts(
                samples
                    .iter()
                    .filter_map(|&(x, y, on)| on.then_some((x, response(y)))),
                &slack,
            )
        };
        if check(&plain)? {
            return Ok(plain);
        }

        let restricted = || {
            let candidate =
                all.restricted(samples.iter().filter_map(|&(x, _, on)| on.then_some(x)))?;
            if check(&candidate)? {
                Ok(candidate)
            } else {
                Self::zeros()
            }
        };
        if exact {
            // A finite penalty on zero residuals need not enforce the equality constraint. Avoid an unproductive multiplier search.
            return restricted();
        }

        // For multiplier t minimize the original objective plus t times the marked loss. The marked loss cannot increase as t grows. Its part orthogonal to the feature columns cancels from every comparison.
        let trial = |base: f64, marked: f64| -> Result<Self, Error> {
            let mut fit = all.clone();
            if base != 1. {
                fit.scale(base);
            }
            for (x, y) in group.rows() {
                fit.add(x.map(|v| v * marked), y.map(|v| v * marked))?;
            }
            fit.solve()
        };
        // Scaling a free direction to a zero pivot would make the triangular solve
        // fail before the null-space fallback. Keep the smallest pivot normal.
        let smallest = all
            .rows()
            .enumerate()
            .filter_map(|(i, (x, _))| x.get(i).copied())
            .fold(1_f64, f64::min);
        let min_base = f64::MIN_POSITIVE / smallest;
        let compressed = |m: &Self| m.accepts(group.rows(), &slack);
        if let Some(model) = boundary(trial, compressed, min_base)?
            && check(&model)?
        {
            return Ok(model);
        }
        // Rounding in the compressed group can move the boundary. Use the actual observations for the second search in that case.
        if let Some(model) = boundary(trial, check, min_base)? {
            return Ok(model);
        }
        restricted()
    }

    fn accepts(
        &self,
        rows: impl Iterator<Item = ([f64; N], [f64; M])>,
        slack: &Products,
    ) -> Result<bool, Error> {
        // Test ∑(d² − 2rd) minus any allowance directly using the same products as a root expectation. Never form a rounded difference of losses.
        // A positive change smaller than the least subnormal still fails.
        let mut change = slack.clone();
        for (x, y) in rows {
            for (d, r) in self.predict(x).into_iter().zip(y) {
                if !d.is_finite() || !r.is_finite() {
                    return Err(Error::NonFinite);
                }
                change.add(d, d);
                change.add(-d, r);
                change.add(-d, r);
            }
        }
        Ok(!change.sign().is_gt())
    }
}

// Find the least emphasis on the protected rows that satisfies the constraint. The relative penalty is (marked / base)². Only reduce one factor, so the ratio and its square never have to be representable.
fn boundary<T>(
    trial: impl Fn(f64, f64) -> Result<T, Error>,
    accepts: impl Fn(&T) -> Result<bool, Error>,
    min_base: f64,
) -> Result<Option<T>, Error> {
    let center = trial(1., 1.)?;
    let stronger = !accepts(&center)?;
    let mut best = (!stronger).then_some(center);
    let mut probe = |scale| -> Result<bool, Error> {
        let model = if stronger {
            trial(scale, 1.)?
        } else {
            trial(1., scale)?
        };
        let feasible = accepts(&model)?;
        if feasible {
            best = Some(model);
        }
        Ok(feasible == stronger)
    };

    // Start near equal weights. Double the exponent interval at first, then limit the growth to avoid probing far past a tiny pivot.
    let floor = if stronger {
        min_base
    } else {
        f64::from_bits(1)
    };
    let mut near = 1_f64;
    let mut step = 0.5_f64;
    let far = loop {
        let next = (near * step).max(floor);
        if next == near {
            return Ok(best);
        }
        if probe(next)? {
            break next;
        }
        near = next;
        step = (step * step).max(2_f64.powi(-32));
    };

    // The bit patterns of positive finite numbers are ordered. Bisect across both exponents and fractions, keeping the feasible end.
    let (mut lo, mut hi) = (far.to_bits(), near.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if probe(f64::from_bits(mid))? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(best)
}
