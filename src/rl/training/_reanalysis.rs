//! Refresh labels on demand for the rows sampled by a replay trainer.

use super::{PrioritizedTrainer, PrioritySample, ReplayTrainer};
use crate::rl::{BatchError, BatchPolicy, Decision, reanalyze_in_batches};
use std::convert::Infallible;
use std::fmt::{self, Debug};
use std::num::{NonZeroU64, NonZeroUsize};

mod _windows;
pub use _windows::SequenceLabels;
#[cfg(test)]
mod _tests;

/// A teacher rejected a batch or the learner rejected its update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReanalysisError<P, L> {
    Teacher(BatchError<Infallible, P>),
    Learner(L),
}

impl<P: Debug, L: Debug> fmt::Display for ReanalysisError<P, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Teacher(error) => write!(f, "could not refresh replay labels ({error})"),
            Self::Learner(error) => write!(f, "learner rejected refreshed labels ({error:?})"),
        }
    }
}

impl<P: Debug, L: Debug> std::error::Error for ReanalysisError<P, L> {}

impl<T> ReplayTrainer<T> {
    /// Bound simultaneous teacher roots in ordinary and sequence reanalysis.
    /// This controls temporary observation copies and search trees. The
    /// learner still receives the complete sample. The limit applies after
    /// deduplication of overlapping windows. It defaults to `None` and is
    /// independent of the persisted replay schedule. Set it again on resume.
    pub fn set_reanalysis_limit(&mut self, limit: Option<NonZeroUsize>) {
        self.reanalysis_limit = limit;
    }

    /// Current limit for each teacher call. `None` evaluates the whole sample.
    pub fn reanalysis_limit(&self) -> Option<NonZeroUsize> {
        self.reanalysis_limit
    }

    /// Sample one pending batch and call [`reanalyze_in_batches`] with the current teacher before learning. Returns `Ok(None)` without calling either component when caught up.
    ///
    /// `root` selects a stable seed and a stored observation. `train` receives the original rows and fresh decisions in matching order. The replay, including any behavior actions and rewards, stays intact. Use [`Self::completed`] when choosing a different seed schedule for each update.
    ///
    /// # Errors
    ///
    /// A failure in either stage leaves the sampling stream and update count unchanged. Retrying with the same buffer and root function reproduces the input batch. The teacher and learner own any changes to their internal state.
    pub fn update_reanalyzed<O: Clone, P: BatchPolicy<O>, R, E>(
        &mut self,
        teacher: &mut P,
        root: impl Fn(&T) -> (u64, &O),
        mut train: impl FnMut(&[&T], &[Decision<P::Action, P::Info>]) -> Result<R, E>,
    ) -> Result<Option<R>, ReanalysisError<P::Error, E>> {
        let limit = self.reanalysis_limit();
        self.update(&mut |batch: &[&T]| {
            let labels = reanalyze_in_batches(teacher, batch.iter().map(|&row| root(row)), limit)
                .map_err(ReanalysisError::Teacher)?;
            train(batch, &labels).map_err(ReanalysisError::Learner)
        })
    }
}

impl<T> PrioritizedTrainer<T> {
    /// Draw one priority batch and label each sampled observation with the
    /// current teacher. The learner sees the original replay probability,
    /// the matching teacher decision, and a mutable priority per draw.
    ///
    /// # Errors
    ///
    /// Teacher or learner failure leaves the sampling stream, priorities,
    /// and pending count unchanged, as in [`Self::update`].
    pub fn update_reanalyzed<O: Clone, P: BatchPolicy<O>, R, E>(
        &mut self,
        teacher: &mut P,
        root: impl Fn(&T) -> (u64, &O),
        train: impl FnOnce(
            &[PrioritySample<'_, T>],
            &[Decision<P::Action, P::Info>],
            &mut [NonZeroU64],
        ) -> Result<R, E>,
    ) -> Result<Option<R>, ReanalysisError<P::Error, E>> {
        let limit = self.reanalysis_limit();
        self.update(|samples, priorities| {
            let labels =
                reanalyze_in_batches(teacher, samples.iter().map(|item| root(item.row)), limit)
                    .map_err(ReanalysisError::Teacher)?;
            train(samples, &labels, priorities).map_err(ReanalysisError::Learner)
        })
    }
}
