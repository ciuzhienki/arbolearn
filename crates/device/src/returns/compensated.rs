//! Reproduce the core's reverse fold, including its retained rounding corrections.

use super::{TraceBatch, checked, validate};
use crate::Error;
use arbolearn::rl::returns::{Lambda, Trace};
use arbolearn::utility::{Backup, Continuation};

#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod wide;

impl TraceBatch {
    /// Retain one extra rounding correction per lane when summing a path. For Tree Backup and Retrace this matches [`arbolearn::rl::returns::off_policy_returns`] on the same estimates. Use [`Self::run`] for the faster scan with one f64 per value.
    ///
    /// Inputs are the frozen planes. This corrects rounding *between* backups, without reversing any earlier rounding in the scores, V-trace mixture, or centered rewards.
    ///
    /// ```
    /// use arbolearn_device::TraceBatch;
    /// let m = 2f64.powi(54);
    /// let path = TraceBatch::from_edge_columns(1, &[-m, m, 1.], &[1.; 3], |x| *x)?;
    /// assert_eq!(path.run_compensated(1.,1.)?, [1., m, 1.]);
    /// # Ok::<(),arbolearn_device::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects invalid parameters and non-finite results, reporting the first bad row as `time * lanes + lane`.
    pub fn run_compensated(&self, gamma: f64, lambda: f64) -> Result<Vec<f64>, Error> {
        validate(gamma, lambda)?;
        let mut result = vec![0.; self.len];
        self.write_compensated(gamma, lambda, &mut result)?;
        Ok(result)
    }

    /// Write [`Self::run_compensated`] to caller-owned storage of the same length as the original rewards.
    ///
    /// # Errors
    ///
    /// As for [`Self::run_compensated`]. Discard the output on failure.
    pub fn write_compensated(&self, gamma: f64, lambda: f64, out: &mut [f64]) -> Result<(), Error> {
        if out.len() != self.len {
            return Err(Error::Dimensions);
        }
        validate(gamma, lambda)?;
        if gamma == 0. || (self.only_edges() && lambda == 0.) {
            self.copy_rewards(out);
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if self.lanes >= 4
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: Both extensions were detected at runtime. All indexing uses checked slices.
            unsafe { self.wide(gamma, lambda, out) };
            if super::columns::all_finite(out) {
                return Ok(());
            }
        }
        self.scalar(gamma, lambda, out)
    }

    #[allow(clippy::indexing_slicing)]
    fn scalar(&self, gamma: f64, lambda: f64, out: &mut [f64]) -> Result<(), Error> {
        let decay = Lambda::new(lambda).map_err(|_| Error::Config)?;
        let mut tails = vec![Continuation::new(0.); self.lanes];
        let [r, d, v, q, c] = self.planes();
        let edges = self.only_edges();
        for (t, row) in out.chunks_exact_mut(self.lanes).enumerate().rev() {
            for (lane, (cell, tail)) in row.iter_mut().zip(&mut tails).enumerate() {
                let i = self.start_of(t) + lane;
                let edge = Backup {
                    reward: r[i],
                    discount: gamma * d[i],
                };
                *tail = if edges {
                    tail.prepend(Backup {
                        reward: edge.reward,
                        discount: edge.discount * lambda,
                    })
                } else {
                    let trace = Trace::tree_backup(v[i], q[i], c[i]);
                    // Continue through errors so a cut can isolate them and we can report the earliest affected row.
                    trace
                        .backup(edge, decay, *tail)
                        .unwrap_or_else(|_| Continuation::new(f64::NAN))
                };
                *cell = tail.value();
            }
        }
        checked(out)
    }
}
