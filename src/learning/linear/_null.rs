//! A marked group with zero projected residual can forbid every correction on its support. Preserve directions it cannot see.

use super::{Error, Factor, Linear};

fn dot<const N: usize>(x: &[f64; N], y: &[f64; N]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

// Rotate the free axes until only the first has a nonzero component along x. Remove that axis if x provides an independent constraint.
fn restrict<const N: usize>(x: [f64; N], axes: &mut [[f64; N]]) -> bool {
    let Some((first, rest)) = axes.split_first_mut() else {
        return false;
    };
    let peak = x.iter().fold(0_f64, |m, v| m.max(v.abs()));
    if peak == 0. {
        return false;
    }
    let scaled = x.map(|v| v / peak);
    let mut a = dot(first, &scaled);
    for other in rest {
        let b = dot(other, &scaled);
        if b == 0. {
            continue;
        }
        a = super::_factor::rotate(a, b, first.iter_mut().zip(other));
    }
    a.abs() > (N as f64) * f64::EPSILON
}

impl<const N: usize, const M: usize> Factor<N, M> {
    pub(super) fn restricted(
        &self,
        group: impl Iterator<Item = [f64; N]>,
    ) -> Result<Linear<N, M>, Error> {
        let mut basis = vec![[0.; N]; N];
        for (i, axis) in basis.iter_mut().enumerate() {
            *axis.get_mut(i).ok_or(Error::Dimensions)? = 1.;
        }
        let mut rank = 0;
        let mut fit = Self::diagonal(0.)?;
        // Use original constraints. Compressing duplicate rows first can leave a tiny spurious pivot that would then be normalized into an extra constraint. A genuinely small input row still deserves its own scale.
        for x in group {
            if rank == N {
                break;
            }
            if restrict(x, basis.get_mut(rank..).ok_or(Error::Dimensions)?) {
                // Pin discarded coordinates to zero. Regularization for the others is already present in the original factor.
                let mut unit = [0.; N];
                *unit.get_mut(rank).ok_or(Error::Dimensions)? = 1.;
                fit.add(unit, [0.; M])?;
                rank += 1;
            }
        }
        for (x, y) in self.rows() {
            let mut free = [0.; N];
            for (v, axis) in free.iter_mut().zip(&basis).skip(rank) {
                *v = dot(axis, &x);
            }
            fit.add(free, y)?;
        }
        let restricted = fit.solve()?;
        let mut out = Linear::zeros()?;
        for (axis, w) in basis.iter().zip(restricted.weights()).skip(rank) {
            for (row, c) in out.weights.iter_mut().zip(axis) {
                for (u, v) in row.iter_mut().zip(w) {
                    *u += c * v
                }
            }
        }
        out.checked()
    }
}
