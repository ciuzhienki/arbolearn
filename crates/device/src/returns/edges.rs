//! Ordinary search paths after all other terms have been folded into rewards and discounts.

use super::{TraceBatch, checked, dimensions};
use crate::Error;
use arbolearn::utility::Backup;

impl TraceBatch {
    /// Stack ordinary search edges in time-major order. Each lane is a path of [`Backup`] values. The continuation after the last edge is zero. Include a bootstrap with `edge.then(Backup { reward: value, discount: 0. })` or supply it as a final payoff.
    ///
    /// Use [`Self::run`] with both factors one for the exact path calculation. Other values multiply each discount first by gamma, then by lambda. A zero on any edge cuts the path at that step.
    ///
    /// ```
    /// use arbolearn::utility::Backup;
    /// use arbolearn_device::TraceBatch;
    /// let a=Backup{reward:2.,discount:0.5};
    /// let b=Backup{reward:3.,discount:0.};
    /// let paths=TraceBatch::from_edges(2,&[a,b,b,a])?;
    /// assert_eq!(paths.run(1.,1.)?,[a.then(b).reward,3.,3.,2.]);
    /// # Ok::<(),arbolearn_device::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires a nonempty rectangle of finite rewards and discounts in `[0,1]`. Invalid transitions report the first flat row.
    pub fn from_edges(lanes: usize, edges: &[Backup<f64>]) -> Result<Self, Error> {
        Self::pack_edges(edges.len(), lanes, |row| {
            edges.get(row).copied().ok_or(Error::Dimensions)
        })
    }

    /// Read [`Self::from_edges`] from separate planes and decode each input once. Both planes must have the same shape.
    ///
    /// # Errors
    ///
    /// Validates the rectangle and all decoded edges, including the last row, as in [`Self::from_edges`].
    pub fn from_edge_columns<N>(
        lanes: usize,
        rewards: &[N],
        discounts: &[N],
        number: impl Fn(&N) -> f64,
    ) -> Result<Self, Error> {
        if rewards.len() != discounts.len() {
            return Err(Error::Dimensions);
        }
        Self::pack_edges(rewards.len(), lanes, |row| {
            Ok(Backup {
                reward: number(rewards.get(row).ok_or(Error::Dimensions)?),
                discount: number(discounts.get(row).ok_or(Error::Dimensions)?),
            })
        })
    }

    pub(super) fn pack_edges(
        n: usize,
        lanes: usize,
        mut read: impl FnMut(usize) -> Result<Backup<f64>, Error>,
    ) -> Result<Self, Error> {
        dimensions(n, lanes)?;
        let mut data = vec![0.; 2 * n];
        let (r, d) = data.split_at_mut(n);
        for (row, (r, d)) in r.iter_mut().zip(d).enumerate() {
            let edge = read(row)?;
            if !edge.reward.is_finite() || !(0.0..=1.).contains(&edge.discount) {
                return Err(Error::Transition { row });
            }
            *r = edge.reward;
            // Segmented scans rely on a final cut even if the caller supplied a nonzero last discount.
            if row < n - lanes {
                *d = edge.discount;
            }
        }
        Ok(Self::dense(lanes, n, data))
    }

    pub(super) fn only_edges(&self) -> bool {
        debug_assert!(matches!(self.data.len() / self.stride, 2 | 4 | 5));
        self.data.len() == 2 * self.stride
    }

    pub(super) fn write_edges(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
    ) -> Result<(), Error> {
        #[cfg(target_arch = "x86_64")]
        if super::avx2::has_fma() {
            // SAFETY: Both features were detected. Narrow rows also
            // benefit from a native fused operation at every step.
            return unsafe { self.wide_edges(gamma, lambda, out) };
        }
        self.sweep_edges(gamma, lambda, out)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn wide_edges(&self, gamma: f64, lambda: f64, out: &mut [f64]) -> Result<(), Error> {
        self.sweep_edges(gamma, lambda, out)
    }

    #[inline(always)]
    fn sweep_edges(&self, gamma: f64, lambda: f64, out: &mut [f64]) -> Result<(), Error> {
        // On AArch64 per-row finite reductions serialize consecutive
        // backups. Validate just the heads, then locate a failure below.
        if !cfg!(target_arch = "aarch64") {
            return self.fold_edges::<false, true>(gamma, lambda, out);
        }
        // A frozen advantage path already includes gamma. Keep that
        // multiplication out of the row loop without reassociating
        // any other pair of factors.
        if gamma == 1. {
            self.fold_edges::<true, false>(gamma, lambda, out)?;
        } else {
            self.fold_edges::<false, false>(gamma, lambda, out)?;
        }
        // A non-finite continuation poisons the first row even through
        // zero coefficients. Replay the true cuts to identify the first
        // overflowing result in chronological order.
        if !super::columns::all_finite(out.split_at(self.lanes).0) {
            return self.fold_edges::<false, true>(gamma, lambda, out);
        }
        Ok(())
    }

    // Keep the next row in registers across the loop and retain the
    // exact sign of the reward on closed edges. Test every output in
    // case a zero discount masks an overflowing suffix.
    #[allow(clippy::indexing_slicing)]
    #[inline(always)]
    fn narrow_edges<const B: usize>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
    ) -> Result<(), Error> {
        let (r, d) = self.data.split_at(self.stride);
        let mut next = [0.; B];
        let mut valid = true;
        let rows = out
            .as_chunks_mut::<B>()
            .0
            .iter_mut()
            .zip(r.as_chunks::<B>().0)
            .zip(d.as_chunks::<B>().0);
        for ((dst, rewards), discounts) in rows.rev() {
            for j in 0..B {
                let reward = rewards[j];
                let factor = (gamma * discounts[j]) * lambda;
                let sum = factor.mul_add(next[j], reward);
                next[j] = std::hint::select_unpredictable(factor == 0., reward, sum);
                valid &= next[j].is_finite();
            }
            *dst = next;
        }
        if valid { Ok(()) } else { checked(out) }
    }

    #[inline(always)]
    fn fold_edges<const UNIT: bool, const CHECK_EACH: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
    ) -> Result<(), Error> {
        if !self.reversed {
            match self.lanes {
                1 => return self.narrow_edges::<1>(gamma, lambda, out),
                2 => return self.narrow_edges::<2>(gamma, lambda, out),
                3 => return self.narrow_edges::<3>(gamma, lambda, out),
                _ => {}
            }
        }
        let (rewards, discounts) = self.data.split_at(self.stride);
        let rewards = rewards.split_at(self.len).0;
        let discounts = discounts.split_at(self.len).0;
        let b = self.lanes;
        let mut rows = out
            .chunks_exact_mut(b)
            .rev()
            .zip(self.backward(rewards))
            .zip(self.backward(discounts));
        let Some(((mut later, last), _)) = rows.next() else {
            return Err(Error::Dimensions);
        };
        later.copy_from_slice(last);
        let mut valid = true;
        for ((dst, r), d) in rows {
            for (((v, &reward), &discount), &next) in dst.iter_mut().zip(r).zip(d).zip(later.iter())
            {
                let factor = if UNIT { discount } else { gamma * discount } * lambda;
                let sum = factor.mul_add(next, reward);
                // At a cut the sum equals the reward, except for the
                // sign of zero. Preserve that sign without masking any
                // exceptional continuation on the first pass.
                let closed = if CHECK_EACH {
                    reward
                } else {
                    sum.copysign(reward)
                };
                *v = std::hint::select_unpredictable(factor == 0., closed, sum);
                if CHECK_EACH {
                    valid &= v.is_finite();
                }
            }
            later = dst;
        }
        if valid { Ok(()) } else { checked(out) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_preserve_negative_zero_and_do_not_hide_overflow() -> Result<(), Error> {
        for lanes in [1, 8, 128, 129, 256, 1024] {
            let mut r = vec![1.; lanes * 4];
            let mut d = vec![1.; lanes * 4];
            let lane = lanes - 1;
            r[lane] = -0.;
            d[lane] = -0.;
            let data = TraceBatch::from_edge_columns(lanes, &r, &d, |x| *x)?;
            for gamma in [0.99, 1.] {
                let out = data.run(gamma, 1.)?;
                assert_eq!(out[lane].to_bits(), (-0_f64).to_bits());
            }
            r[lanes + lane] = f64::MAX;
            r[2 * lanes + lane] = f64::MAX;
            let data = TraceBatch::from_edge_columns(lanes, &r, &d, |x| *x)?;
            assert_eq!(
                data.run(1., 1.),
                Err(Error::Numerical { row: lanes + lane })
            );
        }
        Ok(())
    }
}
