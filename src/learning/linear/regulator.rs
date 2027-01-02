//! Solve an unconstrained continuous decision at a tree leaf.
//!
//! A linear quadratic regulator minimizes the sum of discounted state and control costs. Each step backs up every action analytically.
//! Use the feedback directly, give a search the negative cost of the best continuation, or score a finite menu by the cost of deviating from the best first action. The continuation still assumes unrestricted actions. Use a tree for future limits, nonlinear dynamics, or terminal states.
//!
//! `Linear` stores one row per **input**. The transition is
//! `state.predict(x) + control.predict(u)`. Choose coordinates with the equilibrium at zero.
//!
//! ```
//! use arbolearn::learning::linear::{Linear, regulator::{Quadratic, Regulator}};
//! // x' = x + u. Pay x² + u² now and (x')² at the next state.
//! let unit = Linear::from_weights([[1.]])?;
//! let goal = Quadratic::diagonal([1.])?;
//! let model = Regulator::new(unit.clone(), unit, goal.clone(), [1.], 1.)?;
//! let root = model.backup(&goal)?;
//! let [u] = root.actor().predict([2.]);
//! assert!((u + 1.).abs() < 1e-12);
//! assert!((root.value().cost([2.]) - 6.).abs() < 1e-12);
//! assert!((root.extra([2.], [0.]) - 2.).abs() < 1e-12);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use super::{Factor, Linear};
use std::num::NonZeroU32;

/// Invalid objective or arithmetic during elimination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    StateCost,
    Effort,
    Discount,
    Linear(super::Error),
}

impl From<super::Error> for Error {
    fn from(value: super::Error) -> Self {
        Self::Linear(value)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::StateCost => "expected finite nonnegative state costs",
            Self::Effort => "expected finite positive control costs",
            Self::Discount => "expected a discount in [0, 1]",
            Self::Linear(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Linear(e) => Some(e),
            _ => None,
        }
    }
}

fn dot<const N: usize>(x: &[f64; N], y: &[f64; N]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// A nonnegative cost represented by the rows of its square root.
/// Zero costs and rank deficient state costs are allowed.
#[derive(Clone, Debug)]
pub struct Quadratic<const N: usize> {
    rows: Vec<[f64; N]>,
}

// Row and column indices both traverse a dimension fixed at N.
#[allow(clippy::indexing_slicing)]
impl<const N: usize> Quadratic<N> {
    /// Cost equal to the squared norm of `factor.predict(state)`.
    pub fn from_factor(factor: &Linear<N, N>) -> Self {
        let rows = (0..N)
            .map(|i| factor.weights.each_ref().map(|row| row[i]))
            .collect();
        Self { rows }
    }

    /// Sum of squared coordinates multiplied by the given weights.
    ///
    /// # Errors
    ///
    /// Needs a positive dimension and finite, nonnegative weights.
    pub fn diagonal(weights: [f64; N]) -> Result<Self, Error> {
        if N == 0 {
            return Err(super::Error::Dimensions.into());
        }
        let mut rows = vec![[0.; N]; N];
        for (i, weight) in weights.into_iter().enumerate() {
            if !weight.is_finite() || weight < 0. {
                return Err(Error::StateCost);
            }
            rows[i][i] = weight.sqrt();
        }
        Ok(Self { rows })
    }

    /// Evaluate in ordinary floating point, as for [`Linear::predict`].
    #[must_use]
    pub fn cost(&self, state: [f64; N]) -> f64 {
        self.rows.iter().map(|row| dot(row, &state).powi(2)).sum()
    }
}

/// An unconstrained linear step with state costs and diagonal control costs.
#[derive(Clone, Debug)]
pub struct Regulator<const N: usize, const U: usize> {
    state: Linear<N, N>,
    control: Linear<U, N>,
    cost: Quadratic<N>,
    effort: [f64; U],
    scale: f64,
}

/// Solution for the first action of a finite horizon.
#[derive(Clone, Debug)]
pub struct Feedback<const N: usize, const U: usize> {
    value: Quadratic<N>,
    actor: Linear<N, U>,
    residual: Factor<U, N>,
}

impl<const N: usize, const U: usize> Feedback<N, U> {
    /// Minimum cost including the current step and the discounted continuation.
    #[must_use]
    pub fn value(&self) -> &Quadratic<N> {
        &self.value
    }

    /// Unconstrained minimizing action as a function of the current state.
    #[must_use]
    pub fn actor(&self) -> &Linear<N, U> {
        &self.actor
    }

    /// Additional cost of choosing `action` first with an optimal continuation.
    /// Negate for a reward advantage. Evaluating a squared residual avoids subtracting nearly equal costs. Check finiteness for unbounded inputs.
    #[must_use]
    pub fn extra(&self, state: [f64; N], action: [f64; U]) -> f64 {
        self.residual
            .rows()
            .map(|(u, x)| (dot(&u, &action) - dot(&x, &state)).powi(2))
            .sum()
    }
}

impl<const N: usize, const U: usize> Regulator<N, U> {
    /// Penalize each squared control by its corresponding effort.
    ///
    /// # Errors
    ///
    /// Each effort must be positive and finite. The discount must lie in [0, 1].
    pub fn new(
        state: Linear<N, N>,
        control: Linear<U, N>,
        cost: Quadratic<N>,
        effort: [f64; U],
        discount: f64,
    ) -> Result<Self, Error> {
        if effort.iter().any(|v| *v <= 0. || !v.is_finite()) {
            return Err(Error::Effort);
        }
        if !(0. ..=1.).contains(&discount) {
            return Err(Error::Discount);
        }
        Ok(Self {
            state,
            control,
            cost,
            effort: effort.map(f64::sqrt),
            scale: discount.sqrt(),
        })
    }

    /// One Bellman backup with `next` as the leaf cost. A sequence of calls in reverse time can use different dynamics or costs at each step.
    ///
    /// # Errors
    ///
    /// Rejects non-finite intermediate factors or gains.
    // Enumerate fixed-size effort and state coordinates.
    #[allow(clippy::indexing_slicing)]
    pub fn backup(&self, next: &Quadratic<N>) -> Result<Feedback<N, U>, Error> {
        // QR on [sqrt(R), 0] and sqrt(gamma) [S B, S A], where
        // ||S x||² is the future cost. Eliminate u first. Remaining rows involve x alone and join the current state cost. A second
        // QR keeps exactly N rows for the next backup.
        let mut residual = Factor::<U, N>::diagonal(0.)?;
        for (i, &weight) in self.effort.iter().enumerate() {
            let mut row = [0.; U];
            row[i] = weight;
            residual.add(row, [0.; N])?;
        }
        let mut value = Factor::<N, 1>::diagonal(0.)?;
        for &row in &self.cost.rows {
            value.add(row, [0.])?;
        }
        for row in &next.rows {
            let s = row.map(|v| v * self.scale);
            let u = self.control.weights.each_ref().map(|b| dot(b, &s));
            let x = self.state.weights.each_ref().map(|a| -dot(a, &s));
            value.add(residual.add_residual(u, x)?, [0.])?;
        }
        let rows: Vec<_> = value.rows().map(|(r, _)| r).collect();
        if !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err(super::Error::NonFinite.into());
        }
        let solution = residual.clone().solve()?;
        let mut actor = Linear::zeros()?;
        for (i, row) in actor.weights.iter_mut().enumerate() {
            *row = solution.weights.each_ref().map(|source| source[i]);
        }
        Ok(Feedback {
            value: Quadratic { rows },
            actor,
            residual,
        })
    }

    /// Back up `steps` decisions assuming stationary dynamics and costs.
    /// Reuse the first decision as a receding-horizon policy.
    ///
    /// # Errors
    ///
    /// Propagates any error of [`Self::backup`].
    pub fn plan(
        &self,
        steps: NonZeroU32,
        terminal: &Quadratic<N>,
    ) -> Result<Feedback<N, U>, Error> {
        let mut feedback = self.backup(terminal)?;
        for _ in 1..steps.get() {
            feedback = self.backup(feedback.value())?;
        }
        Ok(feedback)
    }
}

#[cfg(test)]
mod tests;
