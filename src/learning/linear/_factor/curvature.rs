//! Block QR for policy updates and least squares. Eliminate one panel per feature. Policy fits accumulate the gradient separately and omit the right-hand sides from the reflectors.

use super::{Error, Factor, Linear};

const ROWS: usize = 32;
type Column = [f64; ROWS];

pub(in crate::learning::linear) type Curvature<const N: usize> = Panel<N, 1, false>;
pub(in crate::learning::linear) type LeastSquares<const N: usize, const M: usize> =
    Panel<N, M, true>;

pub(in crate::learning::linear) struct Panel<const N: usize, const M: usize, const TARGETS: bool> {
    factor: Factor<N, M>,
    columns: Vec<Column>,
    used: usize,
}

impl<const N: usize, const M: usize, const TARGETS: bool> Panel<N, M, TARGETS> {
    pub(in crate::learning::linear) fn new(factor: Factor<N, M>, rows: usize) -> Self {
        let columns = if N >= 4 && rows >= ROWS {
            vec![[0.; ROWS]; if TARGETS { N + M } else { N }]
        } else {
            Vec::new()
        };
        Self {
            factor,
            columns,
            used: 0,
        }
    }

    fn push(&mut self, x: [f64; N], y: [f64; M]) -> Result<(), Error> {
        // Keep squaring and summing a panel far from overflow. Use scaled Givens rotations for exceptional feature magnitudes.
        if self.columns.is_empty() {
            return self.factor.add(x, y);
        }
        if !x
            .iter()
            .chain(&y)
            .all(|v| *v == 0. || (1e-120..=1e120).contains(&v.abs()))
        {
            self.tail()?;
            self.columns.clear();
            return self.factor.add(x, y);
        }
        let (features, targets) = self.columns.split_at_mut(N);
        for (column, value) in features.iter_mut().zip(x) {
            *column.get_mut(self.used).ok_or(Error::Dimensions)? = value;
        }
        for (column, value) in targets.iter_mut().zip(y) {
            *column.get_mut(self.used).ok_or(Error::Dimensions)? = value;
        }
        self.used += 1;
        if self.used == ROWS {
            self.reduce()?;
            self.used = 0;
        }
        Ok(())
    }

    fn tail(&mut self) -> Result<(), Error> {
        for i in 0..self.used {
            let mut x = [0.; N];
            let mut y = [0.; M];
            for (v, column) in x.iter_mut().chain(&mut y).zip(&self.columns) {
                *v = *column.get(i).ok_or(Error::Dimensions)?;
            }
            self.factor.add(x, y)?;
        }
        self.used = 0;
        Ok(())
    }

    fn reduce(&mut self) -> Result<(), Error> {
        let (mut columns, outputs) = self.columns.split_at_mut(N);
        let factor = &mut self.factor;
        for (i, row) in factor.upper.iter_mut().enumerate() {
            let (v, rest) = columns.split_first_mut().ok_or(Error::Dimensions)?;
            columns = rest;
            let (diagonal, upper) = row
                .get_mut(i..)
                .and_then(|r| r.split_first_mut())
                .ok_or(Error::Dimensions)?;
            let norm = length(v);
            if norm == 0. {
                continue;
            }
            // [a; x] -> [-r; 0] with H = I - tau [1; v][1; v]^T.
            // The diagonal a stays nonnegative, including in a protected group.
            let a = *diagonal;
            let r = a.hypot(norm);
            *diagonal = r;
            let c = a / r;
            let tau = 1. + c;
            let scale = 1. / (a + r);
            if scale.is_finite() {
                for x in &mut *v {
                    *x *= scale;
                }
            } else {
                // A group without a ridge can have a subnormal pivot.
                for x in &mut *v {
                    *x /= a + r;
                }
            }
            let apply = |b: &mut f64, w: &mut Column| {
                let d = dot(v, w);
                let change = tau * (*b + d);
                // Flip the reflected top row to maintain a positive diagonal. Avoid cancellation in tau * b - b for a << r.
                *b = c * *b + tau * d;
                for (y, x) in w.iter_mut().zip(&*v) {
                    *y -= change * x;
                }
            };
            // Keep the long feature loop contiguous. Policy updates skip the separate loop over target columns entirely.
            for (b, w) in upper.iter_mut().zip(&mut *columns) {
                apply(b, w);
            }
            if TARGETS {
                let targets = factor.rhs.weights.get_mut(i).ok_or(Error::Dimensions)?;
                for (b, w) in targets.iter_mut().zip(&mut *outputs) {
                    apply(b, w);
                }
            }
        }
        Ok(())
    }

    pub(in crate::learning::linear) fn finish(mut self) -> Result<Factor<N, M>, Error> {
        self.tail()?;
        Ok(self.factor)
    }
}

impl<const N: usize, const M: usize> LeastSquares<N, M> {
    pub(in crate::learning::linear) fn add(
        &mut self,
        x: [f64; N],
        y: [f64; M],
    ) -> Result<(), Error> {
        self.push(x, y)
    }
}

impl<const N: usize> Curvature<N> {
    pub(in crate::learning::linear) fn add(&mut self, x: [f64; N]) -> Result<(), Error> {
        self.push(x, [0.])
    }

    pub(in crate::learning::linear) fn solve_gram(
        self,
        rhs: [f64; N],
    ) -> Result<Linear<N, 1>, Error> {
        self.finish()?.solve_gram(rhs)
    }
}

// Independent partial sums let LLVM vectorize both dot products and column updates without changing the order of floating-point operations.
fn dot(a: &Column, b: &Column) -> f64 {
    const LANES: usize = 8;
    const _: () = assert!(ROWS.is_multiple_of(LANES));
    let mut sums = [0.; LANES];
    for (u, v) in a
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(b.as_chunks::<LANES>().0)
    {
        for ((s, x), y) in sums.iter_mut().zip(u).zip(v) {
            *s += x * y;
        }
    }
    sums.iter().sum()
}

fn length(v: &Column) -> f64 {
    let sum = dot(v, v);
    if sum < f64::MIN_POSITIVE && v.iter().any(|x| *x != 0.) {
        // Earlier reflectors can leave a tiny residual in a nearly dependent column even when all inputs are moderate.
        v.iter().copied().fold(0., f64::hypot)
    } else {
        sum.sqrt()
    }
}

#[cfg(test)]
mod tests;
