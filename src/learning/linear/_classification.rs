//! A dense feature vector shared by all classes. Only the score columns differ.

use super::{_factor::Curvature, Error, Factor, Linear};
use crate::{
    learning::{_classification::gaps, cross_entropy},
    root::{self, Rule},
    utility::Continuation,
};

const TOLERANCE: f64 = 1e-12;
const LIMIT: usize = 512;
const NEWTON_STEPS: usize = 64;

#[cfg(test)]
mod tests;

impl<const N: usize, const K: usize> Linear<N, K> {
    /// Fit a logistic model for two or more classes with zero-based class IDs. See [`Self::fit_softmax`] for the objective. Include a constant input for an intercept. [`Self::predict`] returns the raw logits.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// let data = [([-1., 1.], 0), ([1., 1.], 1)];
    /// let model = Linear::<2, 2>::fit_classifier(data, 0.1)?;
    /// let [left, right] = model.probabilities([0.75, 1.])?;
    /// assert!(right > left);
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::fit_softmax`]. Also rejects out-of-range class IDs.
    pub fn fit_classifier(
        samples: impl IntoIterator<Item = ([f64; N], usize)>,
        penalty: f64,
    ) -> Result<Self, Error> {
        fit(
            samples.into_iter().map(|(x, class)| {
                let mut target = [0.; K];
                *target.get_mut(class).ok_or(Error::Dimensions)? = 1.;
                Ok((x, target))
            }),
            penalty,
        )
    }

    /// Fit class scores to distributions, counts, or teacher policies. Normalize every target independently. Minimize summed cross entropy plus `penalty / 2` times the sum of squared weights.
    ///
    /// Two classes reduce to [`Linear::fit_win_loss`] with opposite logits.
    /// For more classes a QR factor shared by all score columns preconditions a matrix-free Newton-CG solve. Keep features at comparable scales. The fit retains the training rows and uses space proportional to `N² + NK + rows * (N + K)`.
    ///
    /// # Errors
    ///
    /// Requires at least two classes, positive input width, and a finite positive penalty. Rejects empty data, negative targets, rows with zero target mass, non-finite data or arithmetic, and failure to converge.
    pub fn fit_softmax(
        samples: impl IntoIterator<Item = ([f64; N], [f64; K])>,
        penalty: f64,
    ) -> Result<Self, Error> {
        fit(
            samples.into_iter().map(|(x, target)| {
                let scale = root::checked_scale(&target)?;
                Ok((x, target.map(|t| scale.probability(t))))
            }),
            penalty,
        )
    }

    /// Apply the unit-temperature root decision rule to this row of logits.
    ///
    /// Each output column represents one class, so a single column always gets probability one. [`Linear::fit_win_loss`] stores one logit for two opposite outcomes. Convert the signed mean from [`Linear::predict_win_loss`] to positive outcome mass, counting a draw as half.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// let model = Linear::fit_win_loss(&[([1.], 0.)], 0.1)?;
    /// assert_eq!(model.probabilities([1.])?, [1.]);
    /// let positive = (1. + model.predict_win_loss([1.])) / 2.;
    /// assert_eq!(positive, 0.5);
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects non-finite scores.
    pub fn probabilities(&self, input: [f64; N]) -> Result<[f64; K], Error> {
        probabilities(self.predict(input))
    }
}

fn probabilities<const K: usize>(mut scores: [f64; K]) -> Result<[f64; K], Error> {
    Rule::Boltzmann(1.)
        .normalize_scores(&mut scores)
        .map_err(|_| Error::NonFinite)?;
    Ok(scores)
}

fn fit<const N: usize, const K: usize>(
    samples: impl Iterator<Item = Result<([f64; N], [f64; K]), Error>>,
    penalty: f64,
) -> Result<Linear<N, K>, Error> {
    if N == 0 || K < 2 {
        return Err(Error::Dimensions);
    }
    if !penalty.is_finite() || penalty <= 0. {
        return Err(Error::Penalty);
    }
    if K == 2 {
        // The ridge selects the centered representative [w, -w]. It charges both columns, so the signed single-column fit pays double.
        let rows = samples
            .map(|sample| {
                let (x, target) = sample?;
                let [a, b] = &target[..] else {
                    return Err(Error::Dimensions);
                };
                Ok((x, a - b))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let model = Linear::fit_win_loss(&rows, 2. * penalty)?;
        let mut scores = Linear::zeros()?;
        for (row, &[z]) in scores.weights.iter_mut().zip(model.weights()) {
            *row = std::array::from_fn(|i| if i == 0 { z } else { -z });
        }
        return Ok(scores);
    }
    let mut rows = samples
        .map(|sample| {
            let (x, target) = sample?;
            if !x.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }
            Ok(Row {
                x,
                target,
                p: [0.; K],
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    if rows.is_empty() {
        return Err(Error::Empty);
    }
    solve(&mut rows, penalty)
}

struct Row<const N: usize, const K: usize> {
    x: [f64; N],
    target: [f64; K],
    p: [f64; K],
}

fn dot<const K: usize>(x: &[f64; K], y: &[f64; K]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn inner<const N: usize, const K: usize>(x: &Linear<N, K>, y: &Linear<N, K>) -> f64 {
    x.weights
        .iter()
        .zip(y.weights.iter())
        .map(|(a, b)| dot(a, b))
        .sum()
}

// Enforce the zero column mean fixed by the ridge. Any common shift leaves the categorical probabilities unchanged.
fn center<const N: usize, const K: usize>(model: &mut Linear<N, K>) {
    for row in model.weights.iter_mut() {
        let mean = row.iter().sum::<f64>() / K as f64;
        for v in row {
            *v -= mean;
        }
    }
}

fn outer_add<const N: usize, const K: usize>(
    out: &mut Linear<N, K>,
    features: &[f64; N],
    errors: &[f64; K],
) {
    for (weights, x) in out.weights.iter_mut().zip(features) {
        for (w, e) in weights.iter_mut().zip(errors) {
            *w += x * e;
        }
    }
}

fn scale_into<const N: usize, const K: usize>(
    model: &Linear<N, K>,
    scale: f64,
    out: &mut Linear<N, K>,
) {
    for (src, dst) in model.weights.iter().zip(out.weights.iter_mut()) {
        for (w, value) in src.iter().zip(dst) {
            *value = scale * w;
        }
    }
}

fn hessian_product<const N: usize, const K: usize>(
    rows: &[Row<N, K>],
    direction: &Linear<N, K>,
    penalty: f64,
    h: &mut Linear<N, K>,
) {
    // Apply diag(p) - ppᵀ to the change in logits. The full Hessian would need (N*K)² entries. The row probabilities stay fixed throughout the inner solve.
    scale_into(direction, penalty, h);
    for row in rows {
        let mut u = direction.predict_row(&row.x);
        let mean = dot(&row.p, &u);
        for (d, p) in u.iter_mut().zip(&row.p) {
            *d = p * (*d - mean);
        }
        outer_add(h, &row.x, &u);
    }
}

// Solve H d = -gradient approximately using preconditioned conjugate gradients. Stop early far from the optimum. In finite precision the method can need more than one step per independent coefficient.
fn correction<'a, const N: usize, const K: usize>(
    rows: &[Row<N, K>],
    penalty: f64,
    preconditioner: Factor<N, 1>,
    descent: &Linear<N, K>,
    [d, residual, v, work]: &'a mut [Linear<N, K>; 4],
) -> Result<&'a Linear<N, K>, Error> {
    d.weights.fill([0.; K]);
    residual.weights.copy_from_slice(descent.weights());
    v.weights.copy_from_slice(descent.weights());
    preconditioner.solve_columns(v)?;
    let mut rho = inner(residual, v);
    // Squared residual norm in the inverse metric. The relative tolerance on the norm is min(1/2, sqrt(initial norm)).
    let threshold = rho * rho.sqrt().min(0.25);
    for _ in 0..LIMIT {
        hessian_product(rows, v, penalty, work);
        let step = rho / inner(v, work);
        if !(step > 0. && step.is_finite()) {
            return Err(Error::NonFinite);
        }
        d.add_scaled(step, v);
        residual.add_scaled(-step, work);
        // Reuse the Hessian product buffer for the preconditioned residual.
        work.weights.copy_from_slice(residual.weights());
        preconditioner.solve_columns(work)?;
        let next = inner(residual, work);
        if next <= threshold {
            break;
        }
        work.add_scaled(next / rho, v);
        std::mem::swap(v, work);
        rho = next;
    }
    center(d);
    Ok(d)
}

fn solve<const N: usize, const K: usize>(
    rows: &mut [Row<N, K>],
    penalty: f64,
) -> Result<Linear<N, K>, Error> {
    let mut model = Linear::zeros()?;
    let mut g = Linear::zeros()?;
    let mut cg = std::array::from_fn(|_| model.clone());
    for _ in 0..NEWTON_STEPS {
        scale_into(&model, -penalty, &mut g);
        let mut build = Curvature::new(Factor::regularized(penalty)?, rows.len());
        // Near the optimum the line search compares losses separated by a few ulps.
        // Keep the rounding residual on both passes, including repeated rows.
        let mut loss = Continuation::new(0.5 * penalty * inner(&model, &model));
        for row in &mut *rows {
            let logits = model.predict_row(&row.x);
            let (_, best) =
                root::masked_argmax(&logits, None, None).map_err(|_| Error::NonFinite)?;
            row.p = logits;
            let z = root::boltzmann(&mut row.p, best, 1., 0.);
            let term = gaps(&logits, row.target.into_iter(), best, z.ln())
                .map_err(|_| Error::NonFinite)?;
            loss = loss.plus(Continuation::new(term));
            // Replace each categorical covariance by its mean eigenvalue on the centered subspace only when building the QR factor.
            let trace = row.p.iter().map(|p| p * (1. - p)).sum::<f64>();
            let scale = (trace / (K - 1) as f64).sqrt();
            build.add(row.x.map(|v| scale * v))?;
            let mut residual = row.target;
            for (r, p) in residual.iter_mut().zip(&row.p) {
                *r -= p;
            }
            outer_add(&mut g, &row.x, &residual);
        }
        let loss = loss.value();
        center(&mut g);
        let norm2 = inner(&g, &g);
        if !loss.is_finite() || !norm2.is_finite() {
            return Err(Error::NonFinite);
        }
        // Ridge bounds the remaining objective gap by ||g||²/(2*penalty).
        if 0.5 * norm2 / penalty <= TOLERANCE * (1. + loss) {
            return Ok(model);
        }
        let delta = correction(rows, penalty, build.finish()?, &g, &mut cg)?;
        let gain = inner(&g, delta);
        // The line search no longer needs the gradient. Use its buffer for the trial model.
        model.backtrack(&mut g, delta, loss, gain, |candidate| {
            let mut total = Continuation::new(0.5 * penalty * inner(candidate, candidate));
            for row in &*rows {
                let term = cross_entropy(&candidate.predict_row(&row.x), &row.target)
                    .map_err(|_| Error::NonFinite)?;
                total = total.plus(Continuation::new(term));
            }
            let total = total.value();
            if !total.is_finite() {
                return Err(Error::NonFinite);
            }
            Ok(total)
        })?;
        // A truncated linear solve can have a tiny decrement even with a large residual. Recheck the true gradient after every step.
        center(&mut model);
    }
    Err(Error::NoConvergence)
}
