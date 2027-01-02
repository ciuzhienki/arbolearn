//! Schedule learner updates independently of collection and inference batch sizes.
//!
//! Collect with [`super::Runner`] or [`super::step_batch`], append completed rows, then call [`ReplayTrainer::update`] until it returns `None`. Use [`Learner::update`] directly for offline data.
//! With known collection and replay limits, [`ReplayConfig::from_budget`] derives a fixed schedule for either replay trainer.
//! Use [`ReplayConfig::scheduled_updates`] for the number of learner calls in a learning rate schedule. The learner, schedules, and data ordering functions are shared with [`crate::learning`].

use super::Replay;
use super::state::{ReplayState, ResumeError, stream};
pub use crate::learning::{
    EpochOrder, Learner, alternating_views, balanced_views, cosine_decay, cyclic_views,
    linear_warmup,
};
use crate::rng::Rng;
use std::num::NonZeroUsize;

mod _budget;
mod _priority;
mod _reanalysis;
mod _sequences;
pub use _priority::{PrioritizedTrainer, PrioritySample};
pub use _reanalysis::{ReanalysisError, SequenceLabels};

/// All counts must be positive. The first trigger occurs when `warmup` experience rows have arrived. Each subsequent group of `every` new rows triggers another `updates` calls to the learner.
/// Use [`Self::offline`] for a fixed dataset or [`Self::from_budget`] to derive a streaming schedule from resource limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayConfig {
    pub capacity: usize,
    pub warmup: usize,
    pub every: usize,
    /// Learner calls per trigger. A learner can take several optimizer steps on one sampled batch.
    pub updates: usize,
    /// Samples are drawn with replacement, so this may exceed the current buffer length.
    pub batch_size: usize,
}

impl ReplayConfig {
    fn checked_capacity(&self) -> Result<NonZeroUsize, ConfigError> {
        let capacity = NonZeroUsize::new(self.capacity).ok_or(ConfigError::ZeroCount)?;
        if [self.warmup, self.every, self.updates, self.batch_size].contains(&0) {
            return Err(ConfigError::ZeroCount);
        }
        if self.warmup > self.capacity {
            return Err(ConfigError::WarmupExceedsCapacity);
        }
        Ok(capacity)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConfigError {
    ZeroCount,
    WarmupExceedsCapacity,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ZeroCount => "all replay counts must be positive",
            Self::WarmupExceedsCapacity => "replay capacity must cover the warmup",
        })
    }
}

impl std::error::Error for ConfigError {}

/// A replay buffer, an independent sampling stream, and the outstanding update count. Pending work records how many updates to run. Sampling uses the buffer at update time.
#[derive(Clone, Debug)]
pub struct ReplayTrainer<T> {
    config: ReplayConfig,
    replay: Replay<T>,
    reanalysis_limit: Option<NonZeroUsize>,
    rng: Rng,
    remaining: usize,
    pending: u64,
    seen: u64,
    completed: u64,
}

impl<T> ReplayTrainer<T> {
    /// # Errors
    ///
    /// Rejects zero counts and a warmup larger than capacity.
    pub fn new(config: ReplayConfig, seed: u64) -> Result<Self, ConfigError> {
        let capacity = config.checked_capacity()?;
        Ok(Self {
            config,
            replay: Replay::new(capacity),
            reanalysis_limit: None,
            rng: Rng::new(seed),
            remaining: config.warmup,
            pending: 0,
            seen: 0,
            completed: 0,
        })
    }

    /// Snapshot the sampling stream and schedule without touching stored experiences. Persist [`Self::replay`] in [`Replay::iter`] order alongside this metadata.
    pub fn state(&self) -> ReplayState {
        ReplayState {
            config: self.config,
            sampling: self.rng.state(),
            seen: self.seen,
            completed: self.completed,
            pending: self.pending,
            remaining: self.remaining,
        }
    }

    /// Resume from the exact saved buffer, oldest to newest. Loading the rows schedules no additional learner calls.
    ///
    /// # Errors
    ///
    /// Rejects invalid configuration, stream, count, or schedule. The caller is responsible for row contents and ordering.
    pub fn from_state(
        state: ReplayState,
        rows: impl IntoIterator<Item = T>,
    ) -> Result<Self, ResumeError> {
        let mut trainer = Self::new(state.config, 0).map_err(ResumeError::ReplayConfig)?;
        trainer.rng = stream(state.sampling)?;
        state.check_schedule()?;
        let count = state.seen.min(state.config.capacity as u64) as usize;
        let mut rows = rows.into_iter();
        trainer.replay.extend(rows.by_ref().take(count));
        if trainer.replay.len() != count || rows.next().is_some() {
            return Err(ResumeError::RowCount);
        }
        trainer.seen = state.seen;
        trainer.completed = state.completed;
        trainer.pending = state.pending;
        trainer.remaining = state.remaining;
        Ok(trainer)
    }

    pub fn config(&self) -> ReplayConfig {
        self.config
    }
    pub fn replay(&self) -> &Replay<T> {
        &self.replay
    }
    /// Total rows accepted, including those since evicted.
    pub fn seen(&self) -> u64 {
        self.seen
    }
    /// Scheduled learner calls still due, including any rejected call.
    pub fn pending(&self) -> u64 {
        self.pending
    }
    /// Successful learner calls. Use the learner's report to count its internal optimizer steps.
    pub fn completed(&self) -> u64 {
        self.completed
    }

    /// Add one experience, returning the evicted row when full.
    pub fn push(&mut self, row: T) -> Option<T> {
        let old = self.replay.push(row);
        self.seen = self.seen.saturating_add(1);
        self.remaining -= 1;
        if self.remaining == 0 {
            self.pending = self.pending.saturating_add(self.config.updates as u64);
            self.remaining = self.config.every;
        }
        old
    }

    /// Run one pending update. Returns `Ok(None)` if the learner has caught up.
    ///
    /// # Errors
    ///
    /// A rejected update preserves the sampling stream and update count. If no new rows arrive, a retry sees the same batch. Retry transient failures. For invalid data, correct the saved rows before calling [`Self::from_state`] or the same update can fail indefinitely. The learner is responsible for its own state on failure.
    pub fn update<L: Learner<T> + ?Sized>(
        &mut self,
        learner: &mut L,
    ) -> Result<Option<L::Report>, L::Error> {
        self.attempt(|replay, rng, size| {
            let Some(batch) = replay.sample(rng, size) else {
                return Ok(None);
            };
            learner.update(&batch).map(Some)
        })
    }

    // Sampling, optional teacher work, and the learner must all succeed before a pending update consumes a word from the persistent stream.
    fn attempt<R, E>(
        &mut self,
        step: impl FnOnce(&Replay<T>, &mut Rng, usize) -> Result<Option<R>, E>,
    ) -> Result<Option<R>, E> {
        if self.pending == 0 {
            return Ok(None);
        }
        let mut rng = self.rng.clone();
        let Some(report) = step(&self.replay, &mut rng, self.config.batch_size)? else {
            return Ok(None);
        };
        self.rng = rng;
        self.pending -= 1;
        self.completed = self.completed.saturating_add(1);
        Ok(Some(report))
    }
}

impl<T> Extend<T> for ReplayTrainer<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, rows: I) {
        for row in rows {
            self.push(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: ReplayConfig = ReplayConfig {
        capacity: 7,
        warmup: 4,
        every: 3,
        updates: 2,
        batch_size: 9,
    };

    #[test]
    fn one_dynamic_learner_keeps_its_state_across_offline_and_replay_batches() {
        let mut total = 0u32;
        let mut add = |rows: &[&u32]| {
            total += rows.iter().copied().sum::<u32>();
            Ok::<_, ()>(total)
        };
        let learner: &mut dyn Learner<u32, Report = u32, Error = ()> = &mut add;
        let offline = crate::learning::train_batches(learner, &[2, 4], NonZeroUsize::MAX);
        assert!(offline.eq([Ok(6)]));

        let mut replay = ReplayTrainer::new(ReplayConfig::offline(1, 1, 2).unwrap(), 7).unwrap();
        replay.push(3);
        assert_eq!(replay.update(learner), Ok(Some(12)));
        assert_eq!(replay.update(learner), Ok(None));
    }

    #[test]
    fn warmup_and_update_rate_count_rows_across_uneven_batches() {
        let mut trainer = ReplayTrainer::new(CONFIG, 91).unwrap();
        let mut counter = |rows: &[&i32]| Ok::<_, ()>(rows.len());
        trainer.extend(0..3);
        assert_eq!(trainer.update(&mut counter), Ok(None));
        trainer.push(3);
        assert_eq!(trainer.pending(), 2);
        assert_eq!(trainer.update(&mut counter), Ok(Some(9)));
        trainer.extend(4..12);
        assert_eq!(
            (trainer.seen(), trainer.pending(), trainer.completed()),
            (12, 5, 1)
        );
        let mut copy = trainer.clone();
        let mut sum = |rows: &[&i32]| Ok::<i32, ()>(rows.iter().copied().copied().sum());
        while trainer.pending() > 0 {
            assert_eq!(copy.update(&mut sum), trainer.update(&mut sum));
        }
        assert_eq!(trainer.completed(), 6);
        assert!(trainer.replay().iter().copied().eq(5..12));
        assert_eq!(trainer.config(), CONFIG);
    }

    #[test]
    fn a_failed_update_replays_the_same_minibatch() {
        let mut trainer = ReplayTrainer::new(CONFIG, 21).unwrap();
        trainer.extend(1..=4);
        let mut rejected = vec![];
        let result = trainer.update(&mut |rows: &[&u32]| {
            rejected.extend(rows.iter().map(|&&x| x));
            Err::<(), _>("device busy")
        });
        assert_eq!(result, Err("device busy"));
        assert_eq!(trainer.pending(), 2);
        trainer
            .update(&mut |rows: &[&u32]| {
                assert!(rows.iter().map(|&&x| x).eq(rejected.iter().copied()));
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(trainer.completed(), 1);
    }

    #[test]
    fn invalid_schedules_are_rejected_before_collection() {
        for cfg in [
            ReplayConfig {
                capacity: 0,
                ..CONFIG
            },
            ReplayConfig {
                updates: 0,
                ..CONFIG
            },
            ReplayConfig {
                batch_size: 0,
                ..CONFIG
            },
            ReplayConfig { every: 0, ..CONFIG },
            ReplayConfig {
                warmup: 0,
                ..CONFIG
            },
        ] {
            assert_eq!(cfg.scheduled_updates(10), None);
            assert_eq!(
                ReplayTrainer::<()>::new(cfg, 0).err(),
                Some(ConfigError::ZeroCount)
            );
        }
        let invalid = ReplayConfig {
            warmup: 8,
            ..CONFIG
        };
        assert_eq!(invalid.scheduled_updates(0), None);
        assert_eq!(
            ReplayTrainer::<()>::new(invalid, 0).err(),
            Some(ConfigError::WarmupExceedsCapacity)
        );
    }
}
