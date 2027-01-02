//! Apply Givens rotations once per observation. The transformed rows preserve changes in squared error for every candidate linear map.

use super::{Error, Linear};

mod curvature;
pub(super) use curvature::{Curvature, LeastSquares};

// Eliminate b, applying the same orthogonal rotation to every pair of trailing entries. Callers skip b == 0. The usual case needs only two divisions for the entire row.
pub(super) fn rotate<'a>(
    a: f64,
    b: f64,
    points: impl Iterator<Item = (&'a mut f64, &'a mut f64)>,
) -> f64 {
    let norm = a.hypot(b);
    if !norm.is_finite() {
        return norm;
    }
    // A rounded subnormal norm can give c = s = 1. Normalize at full precision, keeping the original scale for the new pivot.
    let (p, q, r) = if norm.is_subnormal() {
        let p = a / f64::MIN_POSITIVE;
        let q = b / f64::MIN_POSITIVE;
        (p, q, p.hypot(q))
    } else {
        (a, b, norm)
    };
    let (c, s) = (p / r, q / r);
    if (p == 0. || c.is_normal()) && s.is_normal() {
        for (u, v) in points {
            (*u, *v) = (c * *u + s * *v, c * *v - s * *u);
        }
    } else {
        for (u, v) in points {
            (*u, *v) = (
                scaled(c, p, r, *u) + scaled(s, q, r, *v),
                scaled(c, p, r, *v) - scaled(s, q, r, *u),
            );
        }
    }
    norm
}

// For 0 < |p|/r < 2^-1022, |p| < 4 and r > 2^-52. Shift the ratio by 1200 binary places so even 2^-1074 / MAX is normal.
// Undo the shift on both sides of the multiplication to keep its intermediate result finite. Any earlier underflow also rounds to zero at the final scale.
#[cold]
fn scaled(ratio: f64, p: f64, r: f64, x: f64) -> f64 {
    if ratio.is_normal() || p == 0. {
        return ratio * x;
    }
    let up = 2_f64.powi(600);
    let down = 1. / up;
    ((p * up) / (r * down)) * (x * down) * down
}

#[derive(Clone, Debug)]
pub(super) struct Factor<const N: usize, const M: usize> {
    upper: Vec<[f64; N]>,
    rhs: Linear<N, M>,
}

impl<const N: usize, const M: usize> Factor<N, M> {
    pub(super) fn regularized(penalty: f64) -> Result<Self, Error> {
        if N == 0 || M == 0 {
            return Err(Error::Dimensions);
        }
        if !penalty.is_finite() || penalty <= 0.0 {
            return Err(Error::Penalty);
        }
        Self::diagonal(penalty.sqrt())
    }

    pub(super) fn diagonal(ridge: f64) -> Result<Self, Error> {
        let mut upper = vec![[0.0; N]; N];
        let rhs = Linear::zeros()?;
        for (diagonal, row) in upper.iter_mut().enumerate() {
            *row.get_mut(diagonal).ok_or(Error::Dimensions)? = ridge;
        }
        Ok(Self { upper, rhs })
    }

    pub(super) fn add(&mut self, x: [f64; N], y: [f64; M]) -> Result<(), Error> {
        self.add_residual(x, y).map(drop)
    }

    // The final row has no dependence on the fitted variables. Ordinary ridge regression discards it. A Bellman backup needs its norm.
    pub(super) fn add_residual(
        &mut self,
        mut x: [f64; N],
        mut y: [f64; M],
    ) -> Result<[f64; M], Error> {
        if !x.iter().chain(&y).all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }
        for (i, (row, target)) in self
            .upper
            .iter_mut()
            .zip(self.rhs.weights.iter_mut())
            .enumerate()
        {
            let (a, right) = row
                .get_mut(i..)
                .and_then(|tail| tail.split_first_mut())
                .ok_or(Error::Dimensions)?;
            let &b = x.get(i).ok_or(Error::Dimensions)?;
            if b == 0.0 {
                continue;
            }
            let rest = right.iter_mut().zip(x.iter_mut().skip(i + 1));
            let norm = rotate(*a, b, rest.chain(target.iter_mut().zip(&mut y)));
            if !norm.is_finite() {
                return Err(Error::NonFinite);
            }
            *a = norm;
        }
        Ok(y)
    }

    pub(super) fn scale(&mut self, factor: f64) {
        for x in self
            .upper
            .iter_mut()
            .flatten()
            .chain(self.rhs.weights.iter_mut().flatten())
        {
            *x *= factor;
        }
    }

    pub(super) fn rows(&self) -> impl Iterator<Item = ([f64; N], [f64; M])> + '_ {
        self.upper
            .iter()
            .copied()
            .zip(self.rhs.weights.iter().copied())
    }

    pub(super) fn solve(mut self) -> Result<Linear<N, M>, Error> {
        Self::back_substitute(&self.upper, &mut self.rhs)?;
        Ok(self.rhs)
    }

    fn back_substitute(upper: &[[f64; N]], rhs: &mut Linear<N, M>) -> Result<(), Error> {
        // Back substitution. Each solved row supplies one feature's weights for all outputs.
        for (i, row) in upper.iter().enumerate().rev() {
            let (head, solved) = rhs.weights.split_at_mut(i + 1);
            let target = head.last_mut().ok_or(Error::Dimensions)?;
            for (coefficient, known) in row.iter().skip(i + 1).zip(solved) {
                for (y, weight) in target.iter_mut().zip(known) {
                    *y -= coefficient * *weight;
                }
            }
            let diagonal = row.get(i).ok_or(Error::Dimensions)?;
            for weight in target {
                *weight /= diagonal;
                if !weight.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        Ok(())
    }
}

impl<const N: usize> Factor<N, 1> {
    // Given H = RᵀR, solve `H x = rhs`. Policy fitting accumulates the gradient independently of R, even when an action has zero mass.
    pub(super) fn solve_gram(mut self, rhs: [f64; N]) -> Result<Linear<N, 1>, Error> {
        for ([v], b) in self.rhs.weights.iter_mut().zip(rhs) {
            *v = b;
        }
        Self::substitute(&self.upper, &mut self.rhs)?;
        Ok(self.rhs)
    }

    // A single triangular factor serves all the columns of a score map.
    pub(super) fn solve_columns<const K: usize>(
        &self,
        rhs: &mut Linear<N, K>,
    ) -> Result<(), Error> {
        Self::substitute(&self.upper, rhs)
    }

    fn substitute<const K: usize>(upper: &[[f64; N]], rhs: &mut Linear<N, K>) -> Result<(), Error> {
        for (i, row) in upper.iter().enumerate() {
            let (current, rest) = rhs.weights.split_at_mut(i + 1);
            let values = current.last_mut().ok_or(Error::Dimensions)?;
            let diagonal = row.get(i).ok_or(Error::Dimensions)?;
            for value in &mut *values {
                *value /= diagonal;
            }
            for (tail, coefficient) in rest.iter_mut().zip(row.iter().skip(i + 1)) {
                for (b, value) in tail.iter_mut().zip(&*values) {
                    *b -= coefficient * value;
                }
            }
        }
        Factor::<N, K>::back_substitute(upper, rhs)
    }
}
