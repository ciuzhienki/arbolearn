//! Split lanes, keeping each trajectory and its rounding order intact.
//! Rows within a strip need not be contiguous. Split the result once so
//! workers can write the final time-major layout in place.

use super::super::sweep::split;
use super::{Error, VTraceColumns, validate};

pub(super) struct Strip<'a, I> {
    pub(super) later: &'a mut [f64],
    pub(super) rows: I,
}

impl VTraceColumns<'_> {
    /// Run [`Self::run`] on at most `workers` CPU threads. Independent lanes
    /// share the input columns without a copy. Each lane still consumes
    /// rewards in reverse time order. Small batches stay on this thread.
    ///
    /// # Errors
    ///
    /// As for [`Self::run`]. Zero workers is invalid.
    pub fn run_parallel(self, gamma: f64, lambda: f64, workers: usize) -> Result<Vec<f64>, Error> {
        self.parallel::<false>(gamma, lambda, workers)
    }

    /// Run [`Self::advantages`] with the same lane scheduling as [`Self::run_parallel`].
    ///
    /// # Errors
    ///
    /// As for [`Self::advantages`]. Zero workers is invalid.
    pub fn advantages_parallel(
        self,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        self.parallel::<true>(gamma, lambda, workers)
    }

    fn parallel<const CENTERED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        if workers == 0 {
            return Err(Error::Config);
        }
        self.check_lengths()?;
        validate(gamma, lambda)?;
        let n = self.rewards.len();
        let lanes = self.lanes;
        let count = workers.min(n / 16384).min(lanes / 16);
        let serial = || self.compute::<CENTERED>(gamma, lambda, |x| *x, |x| *x);
        if count < 2 {
            return serial();
        }
        let workers = crate::workers::Workers::new(count);
        if workers.limit < 2 {
            return serial();
        }
        let mut result = vec![0.; n + lanes];
        let (dest, extra) = result.split_at_mut(n);
        let mut jobs = split(lanes, workers.limit, dest, extra);
        workers.each(jobs.iter_mut(), |(start, later, pieces, valid)| {
            let rows = pieces
                .drain(..)
                .enumerate()
                .rev()
                .map(|(t, row)| (t * lanes + *start, row));
            *valid = self.dispatch::<CENTERED, false>(
                gamma,
                lambda,
                Strip { later, rows },
                |x| *x,
                |x| *x,
            );
        });
        // A malformed row or an overflowing difference must be resolved in
        // chronological order, independent of the worker that saw it first.
        if jobs.iter().any(|job| !job.3) {
            return serial();
        }
        result.truncate(n);
        Ok(result)
    }
}
