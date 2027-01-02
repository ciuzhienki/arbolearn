//! Paired differences in a scalar metric across matching evaluation trials.

use super::{Episode, Report};
pub use crate::root::Comparison;
use crate::root::PairedSamples;
use crate::utility::Utility;

#[cfg(test)]
mod _tests;

/// Why two reports could not be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairError {
    Seed,
    TimeLimit,
    EpisodeCount,
    NonFinite,
}

impl std::fmt::Display for PairError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Seed => "evaluation seeds differ",
            Self::TimeLimit => "evaluation time limits differ",
            Self::EpisodeCount => "evaluation episode counts differ",
            Self::NonFinite => "expected finite differences between scores",
        })
    }
}

impl std::error::Error for PairError {}

impl Report<f64> {
    /// Compare undiscounted episode rewards. A positive change favors this report.
    ///
    /// # Errors
    ///
    /// See [`Self::paired_by`] for the pairing requirements.
    pub fn paired_rewards(&self, baseline: &Self) -> Result<Comparison, PairError> {
        self.paired_by(baseline, |episode| episode.reward)
    }
}

impl<R: Utility> Report<R> {
    pub(super) fn check_protocol(&self, baseline: &Self) -> Result<(), PairError> {
        if self.seed != baseline.seed {
            return Err(PairError::Seed);
        }
        if self.max_steps != baseline.max_steps {
            return Err(PairError::TimeLimit);
        }
        if self.episodes.len() != baseline.episodes.len() {
            return Err(PairError::EpisodeCount);
        }
        Ok(())
    }

    /// Pair each trial with the corresponding baseline trial in seed order. For example, use
    /// `candidate.paired_by(&baseline, |e| e.steps as f64)` for episode lengths.
    /// Supply the same task, reset semantics, and score definition for both reports. Batch widths can differ.
    ///
    /// # Errors
    ///
    /// Requires the same evaluation seed, time limit and trial count, and finite per-pair differences.
    pub fn paired_by(
        &self,
        baseline: &Self,
        score: impl Fn(&Episode<R>) -> f64,
    ) -> Result<Comparison, PairError> {
        self.check_protocol(baseline)?;
        let mut paired = PairedSamples::new();
        for (after, before) in self.episodes.iter().zip(&baseline.episodes) {
            // The count fits in `usize` because both reports own a slice.
            paired
                .observe(score(after), score(before))
                .map_err(|_| PairError::NonFinite)?;
        }
        paired.comparison().map_err(|_| PairError::EpisodeCount)
    }
}
