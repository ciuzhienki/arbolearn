//! Turn finite collection and sampling limits into an ordinary replay schedule.

use super::{ConfigError, ReplayConfig};

impl ReplayConfig {
    /// Schedule `updates` learner calls once all `rows` of a fixed dataset
    /// have arrived. Both replay trainers sample with replacement.
    ///
    /// Stop pushing after loading the dataset. Further pushes evict the
    /// oldest rows and each additional group of `rows` schedules another
    /// `updates` calls. Pending calls always sample the current buffer.
    ///
    /// # Errors
    ///
    /// Rejects zero rows, updates or batch size.
    pub fn offline(rows: usize, updates: usize, batch_size: usize) -> Result<Self, ConfigError> {
        let config = Self {
            capacity: rows,
            warmup: rows,
            every: rows,
            updates,
            batch_size,
        };
        config.checked_capacity()?;
        Ok(config)
    }

    /// Plan up to `draws` sampled rows over `rows` accepted experiences. The buffer stores at most `capacity` rows. Each learner call uses at most `max_batch` draws. Sequence replay charges one draw per sampled start.
    ///
    /// Stop pushing at `rows` and drain pending updates. The schedule repeats beyond that point. Save the stopping point alongside the ordinary replay state. Collection in chunks may change the sampled data.
    ///
    /// After any `n` accepted rows, completed and pending updates together cost `(n / every) * updates * batch_size` draws with integer division. This never exceeds `n * draws / rows`. Partial windows and batches go unused. Increasing only `draws` never reduces the allowance at any prefix. There is no bound on the cost of retries or label generation.
    ///
    /// ```
    /// use arbolearn::rl::training::{ReplayConfig, ReplayTrainer};
    /// let config = ReplayConfig::from_budget(4_096, 8_192, 2_048, 16)?;
    /// assert_eq!((config.every, config.updates, config.batch_size), (64, 8, 16));
    /// assert_eq!(config.scheduled_updates(4_096), Some(512));
    /// let mut trainer = ReplayTrainer::new(config, 7)?;
    /// trainer.extend(0..63);
    /// assert_eq!(trainer.pending(), 0);
    /// trainer.push(63);
    /// assert_eq!(trainer.pending(), 8);
    /// # Ok::<(), arbolearn::rl::training::ConfigError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects zero limits. If `capacity * draws < rows`, even one draw needs more accepted experiences than the maximum allowed warmup.
    pub fn from_budget(
        rows: usize,
        draws: usize,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self, ConfigError> {
        if rows == 0 || draws == 0 || capacity == 0 || max_batch == 0 {
            return Err(ConfigError::ZeroCount);
        }
        // Balance rows per window against the number of windows. The first window must fit in memory and pay for at least one draw.
        let every = rows.isqrt().min(capacity).max(rows.div_ceil(draws));
        if every > capacity {
            return Err(ConfigError::WarmupExceedsCapacity);
        }
        // Two `usize` factors fit in `u128`. Since `every <= rows`, this quotient is at most `draws` and fits back into `usize`.
        let allowance = (every as u128 * draws as u128 / rows as u128) as usize;
        let batch_size = allowance.min(every).min(max_batch);
        Ok(Self {
            capacity,
            warmup: every,
            every,
            updates: allowance / batch_size,
            batch_size,
        })
    }

    /// Count all learner calls due after accepting `rows` experiences, including any still pending. This works for both manual schedules and [`Self::from_budget`]. Returns `Some(0)` before warmup and `None` for an invalid configuration or a count that exceeds `usize::MAX`.
    ///
    /// For one optimizer step per call, use the total for the learning rate schedule. Index it by completed updates so a rejected batch retries at the same rate. The draw limit can include unused work in the final window.
    ///
    /// ```
    /// use arbolearn::rl::training::{ReplayConfig, ReplayTrainer, cosine_decay};
    /// let rows = 23;
    /// let config = ReplayConfig::from_budget(rows, 55, 5, 3)?;
    /// let steps = config.scheduled_updates(rows).unwrap();
    /// assert_eq!(steps, 15);
    /// assert_eq!(steps.checked_mul(config.batch_size), Some(45));
    /// let mut replay = ReplayTrainer::new(config, 7)?;
    /// replay.extend(0..rows);
    /// let mut rates = cosine_decay(steps, 0.01, 0.001).unwrap();
    /// let next = rates.nth(replay.completed() as usize);
    /// assert_eq!(next, Some(0.01));
    /// # Ok::<(), arbolearn::rl::training::ConfigError>(())
    /// ```
    #[must_use]
    pub fn scheduled_updates(&self, rows: usize) -> Option<usize> {
        self.checked_capacity().ok()?;
        let (_, due) = self.schedule_at(rows as u64);
        usize::try_from(due).ok()
    }

    // Both callers validate the config first. A checkpoint can span more rows
    // than usize holds and more calls than either of its u64 counters holds.
    pub(in crate::rl) fn schedule_at(&self, seen: u64) -> (usize, u128) {
        if seen < self.warmup as u64 {
            return (self.warmup - seen as usize, 0);
        }
        let active = seen - self.warmup as u64;
        let remaining = self.every - (active % self.every as u64) as usize;
        // Positive warmup leaves room for the first trigger even at u64::MAX.
        let triggers = 1 + active / self.every as u64;
        (remaining, u128::from(triggers) * self.updates as u128)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::training::{PrioritizedTrainer, ReplayTrainer, cosine_decay};
    use std::num::NonZeroU64;

    fn scheduled(config: ReplayConfig, seen: usize) -> usize {
        config.scheduled_updates(seen).unwrap() * config.batch_size
    }

    #[test]
    fn offline_replay_fills_once_and_restoring_does_not_schedule_another_pass() {
        for (n, updates, batch) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
            assert_eq!(
                ReplayConfig::offline(n, updates, batch),
                Err(ConfigError::ZeroCount)
            );
        }
        let config = ReplayConfig::offline(3, 2, 5).unwrap();
        let mut replay = ReplayTrainer::new(config, 7).unwrap();
        replay.extend(0..2);
        assert_eq!(replay.pending(), 0);
        replay.push(2);
        assert_eq!(replay.pending(), 2);
        let mut draw = |rows: &[&i32]| Ok::<_, ()>(rows.len());
        assert_eq!(replay.update(&mut draw), Ok(Some(5)));
        let mut restored = ReplayTrainer::from_state(replay.state(), 0..3).unwrap();
        assert_eq!(restored.pending(), 1);
        restored.extend(3..5);
        assert_eq!(restored.pending(), 1);
        assert_eq!(restored.push(5), Some(2));
        assert_eq!(restored.pending(), 3);
    }

    #[test]
    fn every_prefix_respects_the_budget_and_grows_with_it() {
        for rows in 1..=20 {
            for capacity in 1..=rows + 1 {
                for max_batch in 1..=rows + 1 {
                    let mut previous = None;
                    for draws in 1..=3 * rows {
                        let plan = ReplayConfig::from_budget(rows, draws, capacity, max_batch);
                        if capacity * draws < rows {
                            assert_eq!(plan, Err(ConfigError::WarmupExceedsCapacity));
                            continue;
                        }
                        let plan = plan.unwrap();
                        assert_eq!(plan.capacity, capacity);
                        assert_eq!(plan.warmup, plan.every);
                        assert!((1..=capacity.min(rows)).contains(&plan.every));
                        assert!((1..=plan.every.min(max_batch)).contains(&plan.batch_size));
                        assert!(scheduled(plan, rows) * 4 > draws);
                        for n in 0..=rows {
                            let due = scheduled(plan, n);
                            assert!(due <= n * draws / rows);
                            if let Some(old) = previous {
                                assert!(due >= scheduled(old, n));
                            }
                        }
                        previous = Some(plan);
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_draws_can_delay_the_first_update_to_the_capacity() {
        let plan = ReplayConfig::from_budget(31, 3, 11, 32).unwrap();
        assert_eq!((plan.every, plan.updates, plan.batch_size), (11, 1, 1));
        assert_eq!(scheduled(plan, 31), 2);
        assert_eq!(
            ReplayConfig::from_budget(31, 3, 10, 32),
            Err(ConfigError::WarmupExceedsCapacity)
        );
    }

    #[test]
    fn extreme_limits_need_no_allocation_or_narrow_products() {
        for (r, d, c, b) in [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)] {
            assert_eq!(
                ReplayConfig::from_budget(r, d, c, b),
                Err(ConfigError::ZeroCount)
            );
        }
        let top = usize::MAX;
        for (rows, draws, capacity, max_batch) in [
            (1, top, 1, 1),
            (top, 1, top, top),
            (top, top, top, top),
            (top - 1, top, top, 3),
            (top, top - 1, top, 1),
        ] {
            let plan = ReplayConfig::from_budget(rows, draws, capacity, max_batch).unwrap();
            let group = plan.updates as u128 * plan.batch_size as u128;
            assert!(group * rows as u128 <= plan.every as u128 * draws as u128);
            assert!(scheduled(plan, rows) > draws / 4);
        }
    }

    #[test]
    fn scheduling_counts_calls_independently_of_batch_size_and_checks_overflow() {
        let config = ReplayConfig {
            capacity: 1,
            warmup: 1,
            every: 1,
            updates: 1,
            batch_size: usize::MAX,
        };
        assert_eq!(config.scheduled_updates(usize::MAX), Some(usize::MAX));
        let doubled = ReplayConfig {
            updates: 2,
            ..config
        };
        assert_eq!(
            doubled.scheduled_updates(usize::MAX / 2),
            Some(usize::MAX - 1)
        );
        assert_eq!(doubled.scheduled_updates(usize::MAX / 2 + 1), None);
    }

    #[test]
    fn both_trainers_match_the_schedule_before_and_after_evictions() {
        let manual = ReplayConfig {
            capacity: 7,
            warmup: 6,
            every: 2,
            updates: 3,
            batch_size: 4,
        };
        for config in [
            manual,
            ReplayConfig {
                warmup: 2,
                every: 6,
                ..manual
            },
            ReplayConfig::from_budget(23, 55, 5, 3).unwrap(),
            ReplayConfig::offline(3, 2, 5).unwrap(),
        ] {
            let mut uniform = ReplayTrainer::new(config, 17).unwrap();
            let mut priority = PrioritizedTrainer::new(config, 17).unwrap();
            for n in 0usize..=23 {
                if n > 0 {
                    uniform.push(n);
                    priority.push(n, NonZeroU64::MIN);
                }
                if n.is_multiple_of(3) {
                    let a = uniform.update(&mut |batch: &[&usize]| Ok::<_, ()>(batch.len()));
                    let b = priority.update(|batch, _| Ok::<_, ()>(batch.len()));
                    assert_eq!(a, b);
                }
                let due = config.scheduled_updates(n).unwrap() as u64;
                assert_eq!(uniform.completed() + uniform.pending(), due);
                assert_eq!(priority.completed() + priority.pending(), due);
                assert_eq!(uniform.state().check_schedule(), Ok(()));
                assert_eq!(priority.state().check_schedule(), Ok(()));
            }
        }
    }

    #[test]
    fn resume_mid_window_with_work_pending_and_rows_evicted() {
        let plan = ReplayConfig::from_budget(23, 55, 5, 3).unwrap();
        let steps = plan.scheduled_updates(23).unwrap();
        let rate = |trainer: &ReplayTrainer<u32>| {
            cosine_decay(steps, 0.01, 0.001)
                .unwrap()
                .nth(trainer.completed() as usize)
        };
        let mut trainer = ReplayTrainer::new(plan, 71).unwrap();
        trainer.extend(0..13);
        let mut read =
            |rows: &[&u32]| Ok::<_, ()>(rows.iter().copied().copied().collect::<Vec<_>>());
        assert!(trainer.update(&mut read).unwrap().is_some());
        let state = trainer.state();
        assert_eq!((state.completed, state.pending, state.remaining), (1, 8, 3));
        let mut restored = ReplayTrainer::from_state(state, 8..13).unwrap();
        trainer.extend(13..23);
        restored.extend(13..16);
        restored.extend(16..23);
        let rejected = restored.update(&mut |_: &[&u32]| Err::<(), _>("retry"));
        assert_eq!(rejected, Err("retry"));
        let mut last = None;
        while trainer.pending() > 0 {
            last = rate(&trainer);
            assert_eq!(last, rate(&restored));
            assert_eq!(trainer.update(&mut read), restored.update(&mut read));
        }
        assert_eq!(last, Some(0.001));
        assert_eq!(rate(&restored), None);
        assert_eq!(trainer.state(), restored.state());
        assert_eq!(trainer.completed(), 15);
        assert_eq!(scheduled(plan, 23), 45);
    }
}
