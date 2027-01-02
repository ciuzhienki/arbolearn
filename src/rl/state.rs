//! Training state for caller-owned persistence. Record at step or update boundaries. The library imposes no encoding on environment state, observations, actions, or replay data.
//!
//! Save a [`RunnerState`] with the task state and recurrent policy memory for each lane. For replay, keep [`ReplayState`] with the buffer's rows in chronological order. Save the original rows from [`super::returns::NStep::pending_rows`] separately. A neural network checkpoint alone describes the learner.

use super::training::{ConfigError, ReplayConfig};
use crate::rng::Rng;
use std::num::NonZeroUsize;

#[cfg(test)]
mod _tests;

/// Everything [`super::Runner`] owns apart from the environment. Stream words are in [`Rng::state`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunnerState<O> {
    /// `None` means the next call resets the task.
    pub observation: Option<O>,
    pub elapsed: usize,
    pub time_limit: Option<NonZeroUsize>,
    /// A reset observation can be ready before the scalar policy has received its reset.
    pub reset_policy: bool,
    pub resets: [u64; 4],
    pub dynamics: [u64; 4],
    pub actions: [u64; 4],
}

/// Progress of a [`super::training::ReplayTrainer`]. The actual experiences are available separately through [`super::Replay::iter`] so saving need not copy them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayState {
    pub config: ReplayConfig,
    pub sampling: [u64; 4],
    pub seen: u64,
    pub completed: u64,
    pub pending: u64,
    /// New rows until the next trigger.
    pub remaining: usize,
}

impl ReplayState {
    // The constructor validates the configuration first. At saturation the counters no longer recover the precise total, so retain the saved countdown.
    pub(super) fn check_schedule(&self) -> Result<(), ResumeError> {
        let c = self.config;
        if self.seen == u64::MAX {
            return if (1..=c.every).contains(&self.remaining) {
                Ok(())
            } else {
                Err(ResumeError::Schedule)
            };
        }
        let (remaining, due) = c.schedule_at(self.seen);
        let recorded = u128::from(self.completed) + u128::from(self.pending);
        if remaining != self.remaining || recorded > due || recorded < due.min(u128::from(u64::MAX))
        {
            return Err(ResumeError::Schedule);
        }
        Ok(())
    }
}

/// A malformed collector or replay snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeError {
    Stream,
    PolicyReset,
    ReplayConfig(ConfigError),
    RowCount,
    Schedule,
}

impl std::fmt::Display for ResumeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Stream => "invalid random stream",
            Self::PolicyReset => "a policy reset requires a new episode",
            Self::ReplayConfig(error) => return std::fmt::Display::fmt(error, f),
            Self::RowCount => "stored row count does not match replay progress",
            Self::Schedule => "replay counters do not match the update schedule",
        })
    }
}
impl std::error::Error for ResumeError {}

pub(super) fn stream(words: [u64; 4]) -> Result<Rng, ResumeError> {
    Rng::from_state(words).ok_or(ResumeError::Stream)
}
