//! Uniform averages of a fixed number of recent optimizer iterates.

use crate::Error;

/// Collect weights **after** equally spaced optimizer updates, ending at the
/// last update. This affects the exported student only. Adam, batch order,
/// loss reporting and the live training weights are unchanged.
///
/// For example a count of three and an interval of four after 15 updates take
/// the mean of iterates 7, 11 and 15. The initial parameters never contribute.
/// The default keeps only the last iterate and needs no extra storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailAverage {
    count: usize,
    interval: usize,
}

impl Default for TailAverage {
    fn default() -> Self {
        Self {
            count: 1,
            interval: 1,
        }
    }
}

impl TailAverage {
    /// # Errors
    ///
    /// Both arguments must be positive and the required step count must fit
    /// in a `usize`. Each fit also checks that its schedule is long enough.
    pub fn new(count: usize, interval: usize) -> Result<Self, Error> {
        if count == 0 || interval == 0 || count - 1 > (usize::MAX - 1) / interval {
            return Err(Error::InvalidInterval);
        }
        Ok(Self { count, interval })
    }

    /// One-based update numbers, in chronological order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInterval`] when any sample would precede step one.
    pub fn steps(self, total: usize) -> Result<impl ExactSizeIterator<Item = usize>, Error> {
        let span = (self.count - 1) * self.interval;
        if span >= total {
            return Err(Error::InvalidInterval);
        }
        Ok((0..self.count).map(move |i| total - span + i * self.interval))
    }

    #[cfg(any(feature = "cpu-fast", test))]
    pub(crate) fn start(self, total: usize) -> Result<Average, Error> {
        let first = self.steps(total)?.next().ok_or(Error::InvalidInterval)?;
        Ok(Average {
            plan: self,
            next: first,
            total,
            sum: Vec::new(),
        })
    }
}

#[cfg(any(feature = "cpu-fast", test))]
pub(crate) struct Average {
    plan: TailAverage,
    next: usize,
    total: usize,
    sum: Vec<f64>,
}

#[cfg(any(feature = "cpu-fast", test))]
impl Average {
    // Accumulate CPU checkpoints in double precision without copying
    // the current weights. CUDA applies the same schedule on its stream.
    pub(crate) fn sample<T: AsRef<[f32]>>(
        &mut self,
        step: usize,
        read: impl FnOnce() -> Result<T, Error>,
    ) -> Result<(), Error> {
        if step == self.next && step < self.total {
            let weights = read()?;
            let weights = weights.as_ref();
            if self.sum.is_empty() {
                self.sum.resize(weights.len(), 0.);
            }
            if self.sum.len() != weights.len() {
                return Err(Error::Dimensions);
            }
            for (s, &w) in self.sum.iter_mut().zip(weights) {
                *s += f64::from(w);
            }
            self.next += self.plan.interval;
        }
        Ok(())
    }

    pub(crate) fn finish(self, mut last: Vec<f32>) -> Result<Vec<f32>, Error> {
        if self.plan.count > 1 {
            if self.next != self.total || self.sum.len() != last.len() {
                return Err(Error::Dimensions);
            }
            for (w, s) in last.iter_mut().zip(self.sum) {
                *w = ((s + f64::from(*w)) / self.plan.count as f64) as f32;
                if !w.is_finite() {
                    return Err(Error::Output);
                }
            }
        }
        Ok(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_are_aligned_to_the_end_and_exclude_initial_weights() -> Result<(), Error> {
        for (n, by) in [(0, 1), (1, 0), (2, usize::MAX), (usize::MAX, 2)] {
            assert_eq!(TailAverage::new(n, by), Err(Error::InvalidInterval));
        }
        let plan = TailAverage::new(3, 4)?;
        assert!(plan.steps(8).is_err());
        assert_eq!(plan.steps(9)?.collect::<Vec<_>>(), [1, 5, 9]);
        assert_eq!(plan.steps(15)?.collect::<Vec<_>>(), [7, 11, 15]);
        let mut avg = plan.start(15)?;
        let mut reads = Vec::new();
        for step in 1..=15 {
            avg.sample(step, || {
                reads.push(step);
                Ok([step as f32, f32::MAX])
            })?;
        }
        assert_eq!(reads, [7, 11]);
        assert_eq!(avg.finish(vec![15., f32::MAX])?, [11., f32::MAX]);
        Ok(())
    }
}
