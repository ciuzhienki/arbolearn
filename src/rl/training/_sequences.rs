//! Sample recurrent windows with the ordinary replay schedule.

use super::{Learner, PrioritizedTrainer, PrioritySample, ReplayTrainer};
use crate::rl::{Sequence, Transition};
use std::num::{NonZeroU64, NonZeroUsize};

impl<O, A, U, I> ReplayTrainer<Transition<O, A, U, I>> {
    /// Spend one pending update on uniformly sampled sequence starts.
    /// The batch size counts windows, including shorter tails. Both the
    /// context and the learning window stop at a reset, even when a
    /// truncation has a live final value. No transition is cloned.
    ///
    /// Keep one chronological stream or append complete episodes. A ring
    /// overwrite can shorten the available context. See [`crate::rl::Replay::sequence`].
    ///
    /// # Errors
    ///
    /// As for [`Self::update`], a rejected batch leaves the schedule and
    /// sampling stream intact. A retry on the same replay sees the same
    /// windows. The learner manages its own state.
    pub fn update_sequences<L, R, E>(
        &mut self,
        learner: &mut L,
        history: usize,
        length: NonZeroUsize,
    ) -> Result<Option<R>, E>
    where
        for<'a> L: Learner<Sequence<'a, Transition<O, A, U, I>>, Report = R, Error = E>,
    {
        self.attempt(|replay, rng, size| {
            let starts = (0..size).map(|_| rng.index(replay.len()));
            let Some(windows) = replay.sequences(starts, history, length) else {
                return Ok(None);
            };
            let batch = windows.iter().collect::<Vec<_>>();
            learner.update(&batch).map(Some)
        })
    }
}

impl<O, A, U, I> PrioritizedTrainer<Transition<O, A, U, I>> {
    /// Draw windows with replacement using the priority of each starting
    /// row. Each draw returns its context, learning steps, selection
    /// probability and weight relative to uniform **starts**. Overlaps
    /// are allowed. To match uniform windows, average over each window's
    /// own steps before weighting its loss.
    ///
    /// Replacement priorities affect starts only. A repeated start uses
    /// its last replacement. Context and episode boundaries follow
    /// [`ReplayTrainer::update_sequences`].
    ///
    /// # Errors
    ///
    /// As for [`Self::update`], an error preserves every priority,
    /// the pending update and the stream of random draws.
    pub fn update_sequences<R, E>(
        &mut self,
        history: usize,
        length: NonZeroUsize,
        train: impl FnOnce(
            &[PrioritySample<'_, Sequence<'_, Transition<O, A, U, I>>>],
            &mut [NonZeroU64],
        ) -> Result<R, E>,
    ) -> Result<Option<R>, E> {
        self.attempt(|replay, samples, next| {
            let starts = samples.iter().map(|s| Some(s.index));
            let Some(windows) = replay.sequences(starts, history, length) else {
                return Ok(None);
            };
            let batch = samples
                .iter()
                .zip(&windows)
                .map(|(sample, row)| PrioritySample {
                    row,
                    index: sample.index,
                    probability: sample.probability,
                    uniform_weight: sample.uniform_weight,
                })
                .collect::<Vec<_>>();
            train(&batch, next).map(Some)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::{End, Replay, Step, training::ReplayConfig};

    // No Clone implementation is needed for replay payloads.
    struct Metadata;
    type Row = Transition<usize, (), f64, Metadata>;

    fn episode(i: usize) -> Row {
        let mut next = Step::new(i + 1, 1.);
        match i {
            3 => next.end = End::Truncated,
            5 => next.discount = 0.,
            6 => next = Step::terminal(i + 1, -1.),
            _ => {}
        }
        Transition {
            observation: i,
            action: (),
            next,
            info: Metadata,
        }
    }

    fn describe(batch: &[&Sequence<'_, Row>]) -> Vec<(usize, usize, usize)> {
        batch
            .iter()
            .map(|seq| (seq.start(), seq.history().len(), seq.steps().len()))
            .collect()
    }

    #[test]
    fn sorted_windows_recheck_the_previous_final_row_for_every_reset_mask() {
        for mask in 0..=u8::MAX {
            // Episode endpoints are exclusive. Vary all internal cuts after
            // the long prefix, including both sides of the physical wrap.
            let mut cuts = vec![0usize];
            cuts.extend((8..16).filter(|&i| mask & (1 << (i - 8)) != 0));
            cuts.push(16);
            let mut replay = Replay::new(NonZeroUsize::new(16).unwrap());
            replay.extend((0..5).map(episode));
            replay.extend((0..16).map(|i| {
                let mut row = episode(i);
                row.next.end = if cuts.contains(&(i + 1)) {
                    End::Truncated
                } else {
                    End::Continuing
                };
                row
            }));

            // Each first draw forces sharing. The sorted tail contains
            // duplicates and gaps, with a possible reset at any last row.
            let all = usize::MAX;
            for (first, history, length) in [(3, 3, 4), (0, 0, all), (7, all, 1), (4, all, all)] {
                let starts = [first, 15, 9, 12, 9, 7, 14, 8];
                let len = NonZeroUsize::new(length).unwrap();
                let batch = replay
                    .sequences(starts.into_iter().map(Some), history, len)
                    .unwrap();
                assert_eq!(batch.len(), starts.len());
                for (window, start) in batch.iter().zip(starts) {
                    let k = cuts.partition_point(|&cut| cut <= start);
                    let past = history.min(start - cuts[k - 1]);
                    let steps = length.min(cuts[k] - start);
                    assert_eq!(
                        (window.start(), window.history().len(), window.steps().len()),
                        (start, past, steps),
                        "mask={mask:08b} history={history} length={length}"
                    );
                }
            }
        }
    }

    #[test]
    fn windows_retry_and_resume_across_wrap_and_resets() {
        let cfg = ReplayConfig {
            capacity: 6,
            warmup: 6,
            every: 4,
            updates: 2,
            batch_size: 48,
        };
        let mut replay = ReplayTrainer::new(cfg, 504).unwrap();
        let length = NonZeroUsize::new(4).unwrap();
        let mut inspect = |xs: &[&Sequence<'_, Row>]| Ok::<_, ()>(describe(xs));
        assert_eq!(replay.update_sequences(&mut inspect, 3, length), Ok(None));
        replay.extend((0..9).map(episode));
        let state = replay.state();
        let mut first = Vec::new();
        let mut fail = |xs: &[&Sequence<'_, Row>]| {
            first = describe(xs);
            Err::<(), _>("rejected")
        };
        assert_eq!(
            replay.update_sequences(&mut fail, 3, length),
            Err("rejected")
        );
        assert_eq!(replay.state(), state);
        assert_eq!(first.len(), cfg.batch_size);
        // Retained rows are 3..=8. Context stops at the truncation
        // and at the terminal, while row 5 is still in the episode.
        for item in [
            (0, 0, 1),
            (1, 0, 3),
            (2, 1, 2),
            (3, 2, 1),
            (4, 0, 2),
            (5, 1, 1),
        ] {
            assert!(first.contains(&item));
        }
        assert_eq!(
            replay.update_sequences(&mut inspect, 3, length),
            Ok(Some(first))
        );
        let mut restored = ReplayTrainer::from_state(replay.state(), (3..9).map(episode)).unwrap();
        assert_eq!(
            restored.update_sequences(&mut inspect, 1, length),
            replay.update_sequences(&mut inspect, 1, length)
        );
        assert_eq!(restored.state(), replay.state());
        assert_eq!(replay.pending(), 0);
        assert_eq!(replay.completed(), 2);
    }

    #[test]
    fn priority_is_on_the_start_and_retries_share_the_draws() {
        let cfg = ReplayConfig {
            capacity: 6,
            warmup: 6,
            every: 4,
            updates: 2,
            batch_size: 64,
        };
        let rows = |i| (episode(i), NonZeroU64::new(i as u64 + 1).unwrap());
        let mut replay = PrioritizedTrainer::new(cfg, 7245).unwrap();
        for (row, weight) in (0..9).map(rows) {
            replay.push(row, weight);
        }
        let state = replay.state();
        let mut direct = PrioritizedTrainer::from_state(state, (3..9).map(rows)).unwrap();
        let length = NonZeroUsize::new(4).unwrap();
        let mut draws = vec![];
        let rejected = replay.update_sequences(3, length, |batch, next| {
            for (s, mass) in batch.iter().zip(next) {
                assert_eq!(mass.get(), (s.index + 4) as u64);
                assert_eq!(s.row.start(), s.index);
                assert_eq!(s.probability, mass.get() as f64 / 39.);
                assert_eq!(s.uniform_weight, 39. / (6 * mass.get()) as f64);
                assert_eq!(s.row.steps().next().unwrap().observation, s.index + 3);
                draws.push(s.index);
                *mass = NonZeroU64::MIN;
            }
            Err::<(), _>("reject")
        });
        assert_eq!(rejected, Err("reject"));
        assert_eq!(state, replay.state());
        let edits = |next: &mut [NonZeroU64]| {
            for (i, p) in next.iter_mut().enumerate() {
                *p = NonZeroU64::new(i as u64 + 1).unwrap();
            }
        };
        for _ in 0..2 {
            let sample = direct
                .update(|xs, next| {
                    let ids = xs.iter().map(|s| s.index).collect::<Vec<_>>();
                    edits(next);
                    Ok::<_, ()>(ids)
                })
                .unwrap()
                .unwrap();
            let first = replay.completed() == 0;
            if first {
                assert_eq!(sample, draws);
            }
            replay
                .update_sequences(3, length, |xs, next| {
                    assert_eq!(xs.iter().map(|x| x.index).collect::<Vec<_>>(), sample);
                    for (x, p) in xs.iter().zip(next.iter()) {
                        let seq = direct.replay().sequence(x.index, 3, length).unwrap();
                        assert_eq!(describe(&[x.row]), describe(&[&seq]));
                        if first {
                            assert_eq!(p.get(), (x.index + 4) as u64);
                        }
                    }
                    edits(next);
                    Ok::<_, ()>(())
                })
                .unwrap()
                .unwrap();
            assert_eq!(replay.state(), direct.state());
            assert!(
                replay
                    .entries()
                    .map(|(_, p)| p)
                    .eq(direct.entries().map(|(_, p)| p))
            );
        }
    }

    #[test]
    fn shared_scans_preserve_sampling_order_priority_feedback_and_retries() {
        let config = ReplayConfig {
            capacity: 73,
            warmup: 73,
            every: 73,
            updates: 1,
            batch_size: 128,
        };
        let mut plain = ReplayTrainer::new(config, 93).unwrap();
        let mut priority = PrioritizedTrainer::new(config, 93).unwrap();
        for i in 0..100 {
            plain.push(episode(i));
            priority.push(episode(i), NonZeroU64::MIN);
        }
        let mut draws = ReplayTrainer::from_state(plain.state(), (27..100).map(episode)).unwrap();
        let length = NonZeroUsize::new(usize::MAX).unwrap();
        let expected = draws
            .update(&mut |batch: &[&Row]| {
                Ok::<_, ()>(batch.iter().map(|r| r.observation).collect::<Vec<_>>())
            })
            .unwrap()
            .unwrap();
        let before = plain.state();
        for result in [Err("retry"), Ok(())] {
            let check = |draw: usize, window: &Sequence<'_, Row>| {
                let start = expected[draw] - 27;
                assert_eq!(window.start(), start);
                assert_eq!(window.history().len(), start);
                assert_eq!(window.steps().len(), 73 - start);
            };
            let mut train = |batch: &[&Sequence<'_, Row>]| {
                for (draw, window) in batch.iter().enumerate() {
                    check(draw, window);
                }
                result
            };
            let a = plain.update_sequences(&mut train, usize::MAX, length);
            let b = priority.update_sequences(usize::MAX, length, |batch, next| {
                for (draw, (sample, mass)) in batch.iter().zip(next).enumerate() {
                    check(draw, sample.row);
                    assert_eq!(*mass, NonZeroU64::MIN);
                    *mass = NonZeroU64::new(draw as u64 + 2).unwrap();
                }
                result
            });
            assert_eq!(a, result.map(Some));
            assert_eq!(a, b);
            assert_eq!(priority.state(), plain.state());
            assert_eq!(
                plain.state(),
                if result.is_ok() {
                    draws.state()
                } else {
                    before
                }
            );
        }
        for (row, mass) in priority.entries() {
            let last = expected.iter().rposition(|&i| i == row.observation);
            assert_eq!(mass.get(), last.map_or(1, |i| i as u64 + 2));
        }
    }
}
