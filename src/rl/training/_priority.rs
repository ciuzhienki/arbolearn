//! Proportional replay under a mutable empirical root policy.

use super::{ConfigError, ReplayConfig, ReplayState, ReplayTrainer, ResumeError};
use crate::rl::Replay;
use crate::root::{Samples, VisitSampler};
use std::num::{NonZeroU64, NonZeroUsize};

/// One draw with replacement. All fields describe the buffer **before** the update.
/// Repeated draws of a row have the same probability and correction.
#[derive(Clone, Copy, Debug)]
pub struct PrioritySample<'a, T> {
    pub row: &'a T,
    /// Index in current oldest-first replay order. This changes on eviction.
    pub index: usize,
    /// Selection probability of this row on one draw.
    pub probability: f64,
    /// For a fixed model, multiply each loss or gradient by this factor before taking the batch mean to estimate the uniform replay mean. The ratio `1 / (len * probability)` uses integer masses before probability rounding. An exponent between zero and one gives partial correction.
    ///
    /// Rare rows can have weights above one. For ordered TD updates, see the rate bound in [`crate::rl::control::TableLearner::update_weighted`].
    pub uniform_weight: f64,
}

/// FIFO experience replay with a [`VisitSampler`] over the stored rows.
/// One positive integer mass per row determines its probability. Doubling every mass preserves the distribution. A mass of one keeps a rare row reachable even when the other priorities have a very large sum.
///
/// This shares scheduling, retry and checkpoint semantics with [`ReplayTrainer`].
/// Sampling and changing a priority take logarithmic time in the live row count.
/// No scan of the replay is needed to make an update.
///
/// ```
/// use arbolearn::rl::training::{PrioritizedTrainer, ReplayConfig};
/// use std::num::NonZeroU64;
/// let config = ReplayConfig { capacity: 16, warmup: 2, every: 1, updates: 1, batch_size: 8 };
/// let mut trainer = PrioritizedTrainer::new(config, 42)?;
/// trainer.push(0.25_f64, NonZeroU64::MIN);
/// trainer.push(1., NonZeroU64::new(4).unwrap());
/// let estimate = trainer.update(|samples, next| {
///     let mut sum = 0.;
///     for (sample, priority) in samples.iter().zip(next) {
///         sum += *sample.row * sample.uniform_weight;
///         *priority = NonZeroU64::MIN;
///     }
///     Ok::<_, std::convert::Infallible>(sum / samples.len() as f64)
/// })?;
/// assert!(estimate.is_some());
/// assert_eq!(trainer.pending(), 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct PrioritizedTrainer<T> {
    inner: ReplayTrainer<T>,
    counts: VisitSampler,
    // Physical slot of replay row zero. On eviction only this slot changes.
    oldest: usize,
}

impl<T> PrioritizedTrainer<T> {
    /// Start with an empty replay and an independent sampling stream.
    ///
    /// # Errors
    ///
    /// Rejects the same invalid schedules as [`ReplayTrainer::new`].
    pub fn new(config: ReplayConfig, seed: u64) -> Result<Self, ConfigError> {
        Ok(Self {
            inner: ReplayTrainer::new(config, seed)?,
            counts: VisitSampler::default(),
            oldest: 0,
        })
    }

    /// Limit simultaneous teacher roots as in [`ReplayTrainer::set_reanalysis_limit`].
    pub fn set_reanalysis_limit(&mut self, limit: Option<NonZeroUsize>) {
        self.inner.set_reanalysis_limit(limit);
    }

    /// Current limit for each teacher call. `None` evaluates the whole sample.
    pub fn reanalysis_limit(&self) -> Option<NonZeroUsize> {
        self.inner.reanalysis_limit()
    }

    /// Save alongside [`Self::entries`]. The caller owns serialization.
    pub fn state(&self) -> ReplayState {
        self.inner.state()
    }

    /// Restore saved rows and priority counts in oldest-first order.
    /// The next random draw is independent of the physical ring position.
    ///
    /// # Errors
    ///
    /// As [`ReplayTrainer::from_state`]. The caller supplies the original order.
    pub fn from_state(
        state: ReplayState,
        entries: impl IntoIterator<Item = (T, NonZeroU64)>,
    ) -> Result<Self, ResumeError> {
        let mut counts = VisitSampler::default();
        let rows = entries.into_iter().map(|(row, priority)| {
            counts.push(priority.get());
            row
        });
        let inner = ReplayTrainer::from_state(state, rows)?;
        Ok(Self {
            inner,
            counts,
            oldest: 0,
        })
    }

    /// Rows and their current masses, oldest first.
    pub fn entries(&self) -> impl Iterator<Item = (&T, NonZeroU64)> + Clone {
        let slots = (self.oldest..self.counts.len()).chain(0..self.oldest);
        self.replay()
            .iter()
            .zip(slots.filter_map(|slot| self.weight(slot)))
    }

    pub fn replay(&self) -> &Replay<T> {
        self.inner.replay()
    }
    pub fn pending(&self) -> u64 {
        self.inner.pending()
    }
    pub fn completed(&self) -> u64 {
        self.inner.completed()
    }

    /// Append a row and return any evicted row. Every priority is positive so uniform replay has full support for importance correction.
    pub fn push(&mut self, row: T, priority: NonZeroU64) -> Option<T> {
        let evicted = self.inner.push(row);
        if evicted.is_some() {
            self.counts.set(self.oldest, priority.get());
            self.oldest = (self.oldest + 1) % self.counts.len();
        } else {
            self.counts.push(priority.get());
        }
        evicted
    }

    /// Replace the mass of a row in current [`Replay::get`] order, for example when an updated successor changes an earlier target.
    /// Returns its previous mass or `None` for an unknown index.
    /// Eviction shifts the logical indices of all surviving entries.
    pub fn set_priority(&mut self, index: usize, mass: NonZeroU64) -> Option<NonZeroU64> {
        if index >= self.counts.len() {
            return None;
        }
        let slot = (self.oldest + index) % self.counts.len();
        NonZeroU64::new(self.counts.set(slot, mass.get())?)
    }

    fn weight(&self, slot: usize) -> Option<NonZeroU64> {
        NonZeroU64::new(self.counts.count(slot)?)
    }

    /// Run one pending update. The second slice starts with the current priorities. Write replacements there to affect subsequent batches.
    /// If a row occurs several times the last entry wins. All draws use the original distribution. Returns `Ok(None)` when caught up.
    ///
    /// # Errors
    ///
    /// On learner error the priorities, random stream, and update counts stay unchanged. The learner owns its internal state.
    pub fn update<R, E>(
        &mut self,
        train: impl FnOnce(&[PrioritySample<'_, T>], &mut [NonZeroU64]) -> Result<R, E>,
    ) -> Result<Option<R>, E> {
        self.attempt(|_, samples, next| train(samples, next).map(Some))
    }

    pub(super) fn attempt<R, E>(
        &mut self,
        train: impl FnOnce(
            &Replay<T>,
            &[PrioritySample<'_, T>],
            &mut [NonZeroU64],
        ) -> Result<Option<R>, E>,
    ) -> Result<Option<R>, E> {
        let Self {
            inner,
            counts,
            oldest,
        } = self;
        let first = *oldest;
        inner.attempt(|replay, rng, size| {
            let mut samples = Vec::with_capacity(size);
            let mut next = Vec::with_capacity(size);
            let Some(offset) = counts.prefix(first) else {
                return Ok(None);
            };
            let len = replay.len();
            for _ in 0..size {
                let Some(slot) = counts.draw_after(offset, rng) else {
                    return Ok(None);
                };
                let index = if slot >= first {
                    slot - first
                } else {
                    len - first + slot
                };
                let Some((row, priority)) = replay
                    .get(index)
                    .zip(counts.count(slot).and_then(NonZeroU64::new))
                else {
                    return Ok(None);
                };
                let mass = u128::from(priority.get());
                samples.push(PrioritySample {
                    row,
                    index,
                    probability: Samples::count_ratio(mass, counts.total()),
                    uniform_weight: Samples::count_ratio(counts.total(), len as u128 * mass),
                });
                next.push(priority);
            }
            let Some(report) = train(replay, &samples, &mut next)? else {
                return Ok(None);
            };
            for (sample, priority) in samples.iter().zip(next) {
                let slot = (sample.index + first) % len;
                counts.set(slot, priority.get());
            }
            Ok(Some(report))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    fn config(capacity: usize) -> ReplayConfig {
        ReplayConfig {
            capacity,
            batch_size: 31,
            warmup: 1,
            every: 1,
            updates: 2,
        }
    }
    fn priority(n: u64) -> NonZeroU64 {
        NonZeroU64::new(n).unwrap()
    }
    fn entries(t: &PrioritizedTrainer<u64>) -> Vec<(u64, NonZeroU64)> {
        t.entries().map(|(&row, n)| (row, n)).collect()
    }

    #[test]
    fn standardize_live_rows_after_wrap_and_restore_without_cloning_samples() {
        use crate::learning::Standardizer;

        struct Row([f64; 1]);
        let mut trainer = PrioritizedTrainer::new(config(4), 7).unwrap();
        for n in [99, 1, 1, 3, 3] {
            trainer.push(Row([n as f64]), priority(n));
        }
        let fit = Standardizer::fit(trainer.replay().iter().map(|row| &row.0)).unwrap();
        assert_eq!(fit.moments(), ([2.], [1.]));

        let rows = trainer.entries().map(|(row, p)| (Row(row.0), p));
        let restored = PrioritizedTrainer::from_state(trainer.state(), rows).unwrap();
        let features = restored.entries().map(|(row, _)| &row.0);
        assert_eq!(Standardizer::fit(features), Ok(fit));
    }

    #[test]
    fn wide_priorities_keep_the_integer_draw_and_round_each_report_once() {
        let first = (1_u64 << 63) + 1024;
        let masses = [first, u64::MAX];
        let mut trainer = PrioritizedTrainer::new(config(2), 71).unwrap();
        for (i, mass) in masses.into_iter().enumerate() {
            trainer.push(i, priority(mass));
        }
        let sampler: VisitSampler = masses.into_iter().collect();
        let mut rng = crate::rng::Rng::new(71);
        trainer
            .update(|samples, _| {
                for sample in samples {
                    assert_eq!(Some(sample.index), sampler.draw(&mut rng));
                    let expected = if sample.index == 0 {
                        ((1_f64 / 3.).next_up(), 1.5_f64.next_down())
                    } else {
                        (2. / 3., 0.75)
                    };
                    assert_eq!((sample.probability, sample.uniform_weight), expected);
                }
                Ok::<_, Infallible>(())
            })
            .unwrap()
            .unwrap();
        assert_eq!(trainer.inner.rng, rng);
    }

    #[test]
    fn unit_masses_match_uniform_batches_through_many_wraps() {
        for capacity in [1, 2, 3, 4, 7, 31, 32, 33] {
            let mut t = PrioritizedTrainer::new(config(capacity), 71).unwrap();
            let mut u = ReplayTrainer::new(config(capacity), 71).unwrap();
            assert!(
                t.update(|_, _| -> Result<(), ()> { panic!() })
                    .unwrap()
                    .is_none()
            );
            for i in 0..120_u64 {
                assert_eq!(t.push(i, priority(1)), u.push(i));
                let batch = u
                    .update(&mut |xs: &[&u64]| {
                        Ok::<_, ()>(xs.iter().map(|&&x| x).collect::<Vec<_>>())
                    })
                    .unwrap()
                    .unwrap();
                let ids = t
                    .update(|samples, masses| {
                        for (sample, &n) in samples.iter().zip(masses.iter()) {
                            assert_eq!(n, priority(1));
                            assert_eq!(sample.uniform_weight, 1.);
                            assert_eq!(Some(sample.row), u.replay().get(sample.index));
                        }
                        Ok::<_, ()>(samples.iter().map(|x| *x.row).collect::<Vec<_>>())
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(batch, ids);
                assert_eq!(t.state(), u.state());
            }
        }
    }

    #[test]
    fn rejected_priorities_retry_and_repeated_rows_use_the_last_replacement() {
        let mut t = PrioritizedTrainer::new(config(5), 270).unwrap();
        for i in 0..9 {
            t.push(i, priority(i + 1));
        }
        let state = t.state();
        let saved = entries(&t);
        let mut rejected = Vec::new();
        let failed = t.update(|samples, next| {
            for (x, p) in samples.iter().zip(next) {
                assert_eq!((*x.row, *p), saved[x.index]);
                assert_eq!(x.probability, p.get() as f64 / 35.);
                assert!((x.uniform_weight * x.probability - 0.2).abs() < 1e-15);
                rejected.push(x.index);
                *p = priority(u64::MAX);
            }
            Err::<(), _>("rejected")
        });
        assert_eq!(failed, Err("rejected"));
        assert_eq!(t.state(), state);
        assert_eq!(entries(&t), saved);
        let mut expected = saved;
        t.update(|samples, next| {
            assert_eq!(
                samples.iter().map(|x| x.index).collect::<Vec<_>>(),
                rejected
            );
            for (i, (x, p)) in samples.iter().zip(next).enumerate() {
                assert_eq!(p.get(), x.row + 1);
                *p = priority(15 + i as u64);
                expected[x.index].1 = *p;
            }
            Ok::<_, ()>(())
        })
        .unwrap();
        assert_eq!(entries(&t), expected);
        assert_eq!(t.completed(), 1);
    }

    fn step(t: &mut PrioritizedTrainer<u64>) -> Vec<(u64, u64, f64)> {
        t.update(|batch, next| {
            let mut draws = Vec::new();
            for (x, n) in batch.iter().zip(next) {
                draws.push((*x.row, n.get(), x.probability));
                *n = priority(n.get().rotate_left(3));
            }
            Ok::<_, Infallible>(draws)
        })
        .unwrap()
        .unwrap()
    }

    #[test]
    fn restored_priorities_draw_in_fifo_order_above_a_machine_word() {
        let mut a = PrioritizedTrainer::new(config(7), 881).unwrap();
        for i in 1..=27 {
            a.push(i, priority(u64::MAX / i));
            step(&mut a);
        }
        let checkpoint = entries(&a);
        let restored = PrioritizedTrainer::from_state(a.state(), checkpoint.clone());
        let mut b = restored.unwrap();
        assert_ne!(a.oldest, b.oldest);
        assert!(matches!(
            PrioritizedTrainer::from_state(a.state(), checkpoint.iter().copied().skip(1)),
            Err(ResumeError::RowCount)
        ));
        assert!(matches!(
            PrioritizedTrainer::from_state(
                a.state(),
                checkpoint.into_iter().chain([(1, priority(1))])
            ),
            Err(ResumeError::RowCount)
        ));
        for i in 28..200 {
            assert_eq!(step(&mut a), step(&mut b));
            assert_eq!(
                a.push(i, priority(u64::MAX - i)),
                b.push(i, priority(u64::MAX - i))
            );
            assert_eq!(entries(&a), entries(&b));
            assert_eq!(a.state(), b.state());
        }
    }

    #[test]
    fn external_changes_follow_current_positions_in_the_ring() {
        let mut t = PrioritizedTrainer::new(config(3), 17).unwrap();
        assert_eq!(t.set_priority(0, priority(7)), None);
        for i in 1_u64..=11 {
            t.push(i, priority(i));
        }
        let state = t.state();
        assert_eq!(t.set_priority(usize::MAX, priority(8)), None);
        assert_eq!(t.set_priority(3, priority(8)), None);
        assert_eq!(t.set_priority(0, priority(2)), Some(priority(9)));
        assert_eq!(t.set_priority(2, priority(3)), Some(priority(11)));
        assert_eq!(
            entries(&t),
            [(9, priority(2)), (10, priority(10)), (11, priority(3))]
        );
        assert_eq!(state, t.state());
        t.push(12, priority(4));
        assert_eq!(
            entries(&t),
            [(10, priority(10)), (11, priority(3)), (12, priority(4))]
        );
    }

    #[test]
    fn correction_recovers_a_uniform_average() {
        let mut t = PrioritizedTrainer::new(
            ReplayConfig {
                batch_size: 40_000,
                ..config(3)
            },
            10191,
        )
        .unwrap();
        t.push(-1., priority(1));
        t.push(0., priority(2));
        t.push(1., priority(7));
        let (raw, corrected) = t
            .update(|batch, _| {
                let n = batch.len() as f64;
                let raw = batch.iter().map(|s| *s.row).sum::<f64>() / n;
                let corrected = batch.iter().map(|s| *s.row * s.uniform_weight).sum::<f64>() / n;
                Ok::<_, ()>((raw, corrected))
            })
            .unwrap()
            .unwrap();
        assert!((raw - 0.60).abs() < 0.02);
        assert!(corrected.abs() < 0.03);
    }
}
