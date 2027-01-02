//! Return a fresh result or fill an existing time-major matrix.

use super::{Error, VTraceColumns, validate};

impl VTraceColumns<'_> {
    /// Run [`Self::run`] into a caller-owned row-major output with one
    /// value per reward. A scan uses one additional row for the terminal
    /// continuation. Previous contents of the destination are ignored.
    ///
    /// # Errors
    ///
    /// Same as [`Self::run`]. Rejects a mismatched destination before
    /// writing. Discard the output if the scan fails.
    pub fn write_into(self, gamma: f64, lambda: f64, out: &mut [f64]) -> Result<(), Error> {
        self.write_into_with(gamma, lambda, out, |x| *x, |x| *x)
    }

    /// Fill a destination as in [`Self::write_into`], computing the
    /// centered corrections of [`Self::advantages`].
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::advantages`] plus the destination length.
    /// Discard the output on failure.
    pub fn write_advantages(self, gamma: f64, lambda: f64, out: &mut [f64]) -> Result<(), Error> {
        self.write_advantages_with(gamma, lambda, out, |x| *x, |x| *x)
    }
}

impl<N, F> VTraceColumns<'_, N, F> {
    /// Like [`VTraceColumns::write_into`] with stable numeric and mask decoders.
    ///
    /// # Errors
    ///
    /// Same as [`VTraceColumns::write_into`] on the decoded columns.
    pub fn write_into_with(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<(), Error> {
        self.write::<false>(gamma, lambda, out, number, flag)
    }

    /// Like [`VTraceColumns::write_advantages`] with stable numeric and mask decoders.
    ///
    /// # Errors
    ///
    /// Same as [`VTraceColumns::write_advantages`] on the decoded columns.
    pub fn write_advantages_with(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<(), Error> {
        self.write::<true>(gamma, lambda, out, number, flag)
    }

    fn write<const CENTERED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<(), Error> {
        if self.rewards.len() != out.len() {
            return Err(Error::Dimensions);
        }
        self.check_lengths()?;
        validate(gamma, lambda)?;
        self.fill::<CENTERED>(gamma, lambda, out, number, flag)
    }

    pub(super) fn compute<const CENTERED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<Vec<f64>, Error> {
        self.check_lengths()?;
        validate(gamma, lambda)?;
        let mut result = vec![0.; self.rewards.len()];
        self.fill::<CENTERED>(gamma, lambda, &mut result, number, flag)?;
        Ok(result)
    }

    fn fill<const CENTERED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<(), Error> {
        // A final marker does not require a branch in every backup.
        // Sample the prefix first so frequent resets stay inexpensive.
        // The complete remainder is always checked before omitting it.
        let cuts = self.cuts.filter(|flags| {
            let live = flags.split_at(flags.len() - self.lanes).0;
            let (first, rest) = live.split_at(live.len().min(128));
            first.iter().any(&flag) || rest.iter().fold(false, |seen, x| seen | flag(x))
        });
        let path = Self { cuts, ..*self };
        let direct =
            |out: &mut [f64]| path.evaluate::<CENTERED, false>(gamma, lambda, out, &number, &flag);
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let valid = direct(out);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let valid = if CENTERED
            && !lambda.is_sign_negative()
            && out.len() >= 65536
            && self.lanes <= 512
            && self.values.as_ptr().wrapping_add(self.lanes) != self.next_values.as_ptr()
            && ((self.target.is_some() && (self.lanes == 8 || self.lanes >= 32))
                || (self.lanes >= 32 && out.len() >= 131072 && cuts.is_some()))
        {
            path.tiled(gamma, lambda, out, &number, &flag, 2048)
        } else {
            direct(out)
        };
        if !valid {
            // Resolve unused successors, overflowing differences and
            // the first invalid row with the scalar tree rules.
            let batch = self.pack(CENTERED.then_some(gamma), number, flag)?;
            return batch.write_into(if CENTERED { 1. } else { gamma }, lambda, out);
        }
        Ok(())
    }
}

#[cfg(any(test, all(target_arch = "aarch64", target_feature = "neon")))]
impl<N, F> VTraceColumns<'_, N, F> {
    // For wide and off-policy batches the forward load of a block of
    // independent TD errors can cost less than a reverse interleaved
    // scan. Write the errors into their final slots. Only the current
    // block of continuation coefficients needs extra storage.
    fn tiled(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
        target: usize,
    ) -> bool {
        let b = self.lanes;
        let block = (target / b).max(1) * b;
        let mut scratch = vec![0.; block + b];
        let (weights, last) = scratch.split_at_mut(block);
        let mut later = &*last;
        for (j, chunk) in out.chunks_mut(block).enumerate().rev() {
            let coef = weights.split_at_mut(chunk.len()).0;
            if !self.sweep::<true, true>(
                gamma,
                1.,
                super::Strip {
                    later: coef,
                    rows: std::iter::once((j * block, &mut *chunk)),
                },
                number,
                flag,
            ) {
                return false;
            }
            for (row, keep) in chunk.chunks_exact_mut(b).zip(coef.chunks_exact(b)).rev() {
                for ((delta, &weight), &g) in row.iter_mut().zip(keep).zip(later) {
                    *delta = (weight * lambda).mul_add(g, *delta);
                }
                later = row;
            }
        }
        // Zero times infinity still propagates a failed intermediate.
        super::all_finite(later)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_carry_the_same_corrections_across_partial_blocks_and_resets() {
        for lanes in [8, 31, 64, 128] {
            let n = lanes * 89;
            let r: Vec<_> = [1., -0., 1e15, -1e15, 4. / 3.]
                .into_iter()
                .cycle()
                .take(n)
                .collect();
            let d: Vec<_> = (0..n)
                .map(|i| if i % 37 == 0 { 0. } else { 0.95 })
                .collect();
            let v: Vec<_> = (0..n).map(|i| (i % 83) as f64 / 11. - 2.).collect();
            let next: Vec<_> = (0..n)
                .map(|i| {
                    if i % 37 == 0 {
                        f64::NAN
                    } else {
                        (i % 47) as f64 / 7. - 1.
                    }
                })
                .collect();
            let p: Vec<_> = (0..n).map(|i| (i % 29) as f64 / 29.).collect();
            let mu = vec![0.5; n];
            let cuts: Vec<_> = (0..n).map(|i| i % 31 == 9).collect();
            for off in [false, true] {
                for reset in [false, true] {
                    let data = VTraceColumns {
                        lanes,
                        rewards: &r,
                        discounts: &d,
                        values: &v,
                        next_values: &next,
                        target: off.then_some(&p),
                        behavior: off.then_some(&mu),
                        cuts: reset.then_some(&cuts),
                    };
                    for lambda in [0., 0.85, 1.] {
                        let mut want = vec![0.; n];
                        assert!(data.evaluate::<true, false>(
                            0.97,
                            lambda,
                            &mut want,
                            |x| *x,
                            |x| *x
                        ));
                        let mut out = vec![f64::NAN; n];
                        for target in [17, 337, 2048] {
                            assert!(data.tiled(0.97, lambda, &mut out, &|x| *x, &|x| *x, target));
                            assert!(
                                out.iter()
                                    .zip(&want)
                                    .all(|(x, y)| x.to_bits() == y.to_bits())
                            );
                        }
                    }
                }
            }
        }
    }
}
