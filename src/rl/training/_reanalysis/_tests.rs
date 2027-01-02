use super::*;
use crate::rl::training::ReplayConfig;
use crate::rl::{BatchInput, Step, Transition};

type Row = Transition<u64, u8, f64, u64>;

#[derive(Default)]
struct Teacher {
    observations: Vec<Vec<(u64, u64)>>,
    fail: bool,
}

impl BatchPolicy<u64> for Teacher {
    type Action = u8;
    type Info = u64;
    type Error = &'static str;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<u64>],
    ) -> Result<Vec<Decision<u8, u64>>, Self::Error> {
        let sample = inputs
            .iter_mut()
            .map(|item| {
                assert!(item.first());
                let (obs, rng) = item.parts();
                (*obs, rng.next_u64())
            })
            .collect::<Vec<_>>();
        let decisions = sample
            .iter()
            .map(|&(obs, draw)| Decision {
                action: 1,
                info: obs ^ draw,
            })
            .collect();
        self.observations.push(sample);
        if self.fail {
            Err("inference")
        } else {
            Ok(decisions)
        }
    }
}

fn root(row: &Row) -> (u64, &u64) {
    (row.info, &row.observation)
}

#[test]
fn both_failures_retry_the_same_rows_and_never_overwrite_the_behavior() {
    let config = ReplayConfig {
        batch_size: 11,
        warmup: 5,
        capacity: 5,
        every: 1,
        updates: 1,
    };
    let mut trainer = ReplayTrainer::new(config, 312).unwrap();
    let mut teacher = Teacher {
        fail: true,
        ..Default::default()
    };
    let unexpected = |_: &[&Row], _: &[Decision<u8, u64>]| -> Result<(), &'static str> {
        panic!("unexpected update")
    };
    assert_eq!(
        trainer.update_reanalyzed(&mut teacher, root, unexpected),
        Ok(None)
    );
    trainer.extend((0..5).map(|i| Transition {
        observation: i,
        action: 0,
        info: 10 + i,
        next: Step::terminal(99, -(i as f64)),
    }));
    let saved = trainer.state();
    let rows = trainer.replay().iter().cloned().collect::<Vec<_>>();
    assert_eq!(
        trainer.update_reanalyzed(&mut teacher, root, unexpected),
        Err(ReanalysisError::Teacher(BatchError::Policy("inference")))
    );
    assert_eq!(trainer.state(), saved);
    teacher.fail = false;
    let mut rejected = Vec::new();
    let error = trainer.update_reanalyzed(&mut teacher, root, |_, labels| {
        rejected.extend_from_slice(labels);
        Err::<(), _>("backward")
    });
    assert_eq!(error, Err(ReanalysisError::Learner("backward")));
    assert_eq!(trainer.state(), saved);

    let mut plain = trainer.clone();
    let mut replay = ReplayTrainer::from_state(saved, rows.clone()).unwrap();
    let mut learn = |samples: &[&Row], labels: &[Decision<u8, u64>]| {
        assert_eq!(labels, rejected);
        for (row, label) in samples.iter().zip(labels) {
            assert_eq!((row.action, label.action), (0, 1));
            assert_eq!(row.next.reward, -(row.observation as f64));
            let draw = crate::rng::Rng::new(row.info).next_u64();
            assert_eq!(label.info, row.observation ^ draw);
        }
        Ok::<_, Infallible>(samples.len())
    };
    for t in [&mut trainer, &mut replay] {
        assert_eq!(
            t.update_reanalyzed(&mut teacher, root, &mut learn),
            Ok(Some(11))
        );
        assert_eq!(
            t.update_reanalyzed(&mut teacher, root, unexpected),
            Ok(None)
        );
        assert_eq!(t.completed(), 1);
        assert!(t.replay().iter().eq(rows.iter()));
    }
    assert_eq!(teacher.observations.len(), 4);
    assert!(
        teacher
            .observations
            .iter()
            .all(|sample| sample == &teacher.observations[0])
    );
    plain
        .update(&mut |_: &[&Row]| Ok::<_, Infallible>(()))
        .unwrap();
    assert_eq!(plain.state(), trainer.state());
    assert_eq!(trainer.state(), replay.state());
}

#[test]
fn search_labels_commit_with_priorities_only_after_both_stages() {
    let config = ReplayConfig {
        batch_size: 16,
        warmup: 4,
        capacity: 4,
        every: 1,
        updates: 1,
    };
    let mut t = PrioritizedTrainer::new(config, 714).unwrap();
    for i in 1..=4 {
        t.push(
            Transition {
                observation: i,
                action: 0,
                info: i + 100,
                next: Step::terminal(9, -(i as f64)),
            },
            NonZeroU64::new(i).unwrap(),
        );
    }
    let state = t.state();
    let mut teacher = Teacher {
        fail: true,
        ..Default::default()
    };
    let fail = |_: &[PrioritySample<'_, Row>], _: &[Decision<u8, u64>], _: &mut [NonZeroU64]| {
        panic!("unexpected update")
    };
    assert_eq!(
        t.update_reanalyzed(&mut teacher, root, fail),
        Err::<Option<()>, ReanalysisError<_, &str>>(ReanalysisError::Teacher(BatchError::Policy(
            "inference"
        )))
    );
    teacher.fail = false;
    let err = t.update_reanalyzed(&mut teacher, root, |_, _, p| {
        p.fill(NonZeroU64::MAX);
        Err::<(), _>("retry")
    });
    assert_eq!(err, Err(ReanalysisError::Learner("retry")));
    assert_eq!(state, t.state());
    let hits = t
        .update_reanalyzed(&mut teacher, root, |batch, labels, next| {
            let mut updated = [false; 4];
            for ((sample, label), n) in batch.iter().zip(labels).zip(next) {
                let row = sample.row;
                assert_eq!(n.get(), row.observation);
                assert_eq!(sample.probability, row.observation as f64 / 10.);
                assert_eq!(row.action, 0);
                assert_eq!(label.action, 1);
                assert_eq!(
                    label.info,
                    row.observation ^ crate::rng::Rng::new(row.info).next_u64()
                );
                *n = NonZeroU64::MAX;
                updated[sample.index] = true;
            }
            Ok::<_, Infallible>(updated)
        })
        .unwrap()
        .unwrap();
    for (i, (row, n)) in t.entries().enumerate() {
        assert_eq!(n.get(), if hits[i] { u64::MAX } else { row.observation });
        assert_eq!(row.action, 0);
    }
    assert!(
        teacher
            .observations
            .windows(2)
            .all(|pair| pair[0] == pair[1])
    );
    assert_eq!(t.pending(), 0);
}

mod windows {
    use super::*;
    use crate::rl::{End, Replay, Sequence};
    use std::num::NonZeroUsize;

    fn row(i: u64) -> Row {
        let mut next = Step::new(i + 1, -(i as f64));
        match i {
            4 => next.end = End::Truncated,
            7 => next.discount = 0.,
            10 => next = Step::terminal(i + 1, -(i as f64)),
            _ => {}
        }
        Transition {
            observation: i,
            action: 0,
            next,
            info: i + 17,
        }
    }

    fn check(i: usize, window: &Sequence<'_, Row>, labels: &SequenceLabels<u64>) {
        let rows = labels.get(i, window).unwrap();
        assert_eq!(rows.len(), window.steps().len());
        for (&info, data) in rows.iter().zip(window.steps()) {
            assert_eq!(
                info,
                data.observation ^ crate::rng::Rng::new(data.info).next_u64()
            );
            assert_eq!(
                (data.action, data.next.reward),
                (0, -(data.observation as f64))
            );
        }
    }

    #[test]
    fn overlapping_windows_share_searches_but_keep_their_own_history() {
        let config = ReplayConfig {
            capacity: 9,
            warmup: 9,
            batch_size: 36,
            every: 1,
            updates: 1,
        };
        let mut trainer = ReplayTrainer::new(config, 73).unwrap();
        let mut teacher = Teacher::default();
        let length = NonZeroUsize::new(4).unwrap();
        assert_eq!(
            trainer.update_reanalyzed_sequences(
                3,
                length,
                &mut teacher,
                root,
                |_, _| -> Result<(), ()> { panic!() }
            ),
            Ok(None)
        );
        trainer.extend((0..12).map(row));
        let before = trainer.state();
        let mut starts = Vec::new();
        let err =
            trainer.update_reanalyzed_sequences(3, length, &mut teacher, root, |batch, labels| {
                starts.extend(batch.iter().map(|w| w.start()));
                assert!(!labels.is_empty());
                assert_eq!(labels.len(), batch.len());
                assert!(labels.unique().len() <= config.capacity);
                let bad = labels.try_map(|_| Err::<(), _>("invalid target"));
                bad.map(|_| ())
            });
        assert_eq!(err, Err(ReanalysisError::Learner("invalid target")));
        assert_eq!(trainer.state(), before);
        let mut reference = trainer.clone();
        trainer
            .update_reanalyzed_sequences(3, length, &mut teacher, root, |batch, labels| {
                let mut seen = 0;
                let labels = labels.try_map(|d| {
                    assert_eq!(d.action, 1);
                    seen += 1;
                    Ok::<_, Infallible>(d.info)
                })?;
                assert_eq!(seen, labels.unique().len());
                assert!(batch.iter().map(|w| w.start()).eq(starts.iter().copied()));
                for (i, w) in batch.iter().enumerate() {
                    check(i, w, &labels);
                }
                Ok::<_, Infallible>(())
            })
            .unwrap()
            .unwrap();
        reference
            .update_sequences(
                &mut |batch: &[&Sequence<'_, Row>]| {
                    assert!(batch.iter().map(|w| w.start()).eq(starts.iter().copied()));
                    Ok::<_, Infallible>(())
                },
                3,
                length,
            )
            .unwrap();
        assert_eq!(trainer.state(), reference.state());
        assert_eq!(teacher.observations[0], teacher.observations[1]);
        let expected = starts
            .iter()
            .flat_map(|&start| {
                trainer
                    .replay()
                    .sequence(start, 3, length)
                    .unwrap()
                    .steps()
                    .map(|row| row.observation)
            })
            .collect::<std::collections::BTreeSet<_>>();
        assert!(teacher.observations[0].iter().map(|r| r.0).eq(expected));
    }

    #[test]
    fn limiting_teacher_batches_preserves_unique_labels_and_draws() {
        let config = ReplayConfig {
            capacity: 9,
            warmup: 9,
            batch_size: 36,
            every: 1,
            updates: 2,
        };
        let mut plain = ReplayTrainer::new(config, 73).unwrap();
        let mut prioritized = PrioritizedTrainer::new(config, 73).unwrap();
        for i in 0..9 {
            plain.push(row(i));
            prioritized.push(row(i), NonZeroU64::MIN);
        }
        let limit = NonZeroUsize::new(2);
        plain.set_reanalysis_limit(limit);
        prioritized.set_reanalysis_limit(limit);
        let length = NonZeroUsize::new(5).unwrap();
        let mut teacher = Teacher::default();
        let check = |n: usize, labels: SequenceLabels<Decision<u8, u64>>| {
            assert_eq!(n, config.batch_size);
            assert_eq!(labels.len(), n);
            Ok::<_, Infallible>(labels.unique().len())
        };
        let total = plain
            .update_reanalyzed_sequences(0, length, &mut teacher, root, |rows, labels| {
                check(rows.len(), labels)
            })
            .unwrap()
            .unwrap();
        let mut other = Teacher::default();
        let count = prioritized
            .update_reanalyzed_sequences(0, length, &mut other, root, |rows, labels, _| {
                check(rows.len(), labels)
            })
            .unwrap()
            .unwrap();
        for (t, n) in [(teacher, total), (other, count)] {
            assert!(n > 2);
            assert_eq!(t.observations.len(), n.div_ceil(2));
            assert!(t.observations.iter().all(|b| b.len() <= 2));
            assert_eq!(t.observations.into_iter().flatten().count(), n);
        }
        let mut teacher = Teacher::default();
        plain
            .update_reanalyzed(&mut teacher, root, |_, labels| {
                assert_eq!(labels.len(), config.batch_size);
                Ok::<_, Infallible>(())
            })
            .unwrap();
        assert_eq!(teacher.observations.len(), 18);
        prioritized.set_reanalysis_limit(None);
        prioritized
            .update_reanalyzed(&mut teacher, root, |_, labels, _| {
                assert_eq!(labels.len(), config.batch_size);
                Ok::<_, Infallible>(())
            })
            .unwrap();
        assert_eq!(teacher.observations.len(), 19);
    }

    #[test]
    fn gaps_context_and_truncation_do_not_trigger_extra_searches() {
        let mut replay = Replay::new(NonZeroUsize::new(10).unwrap());
        for i in 0..13 {
            replay.push(row(i));
        }
        let mut teacher = Teacher::default();
        let windows = [(5, 3), (1, 4), (3, 4), (3, 1), (5, 3), (9, 1)].map(|(i, n)| {
            replay
                .sequence(i, 4, NonZeroUsize::new(n).unwrap())
                .unwrap()
        });
        let labels = _windows::refresh(&mut teacher, windows.iter(), root, None)
            .unwrap()
            .try_map(|d| Ok::<_, Infallible>(d.info))
            .unwrap();
        assert!(
            teacher.observations[0]
                .iter()
                .map(|item| item.0)
                .eq([4, 6, 7, 8, 9, 10, 12])
        );
        assert!(windows[2].history().map(|r| r.observation).eq([5]));
        for (i, w) in windows.iter().enumerate() {
            check(i, w, &labels);
        }
        assert!(labels.get(2, &windows[3]).is_none());
        assert!(labels.get(1, &windows[5]).is_none());
        assert!(labels.get(6, &windows[0]).is_none());
        assert!(std::ptr::eq(
            labels.get(4, &windows[4]).unwrap(),
            labels.get(0, &windows[0]).unwrap()
        ));
        teacher.fail = true;
        let prepared = std::cell::Cell::new(0);
        let failed = _windows::refresh(
            &mut teacher,
            windows.iter(),
            |item| {
                prepared.set(prepared.get() + 1);
                root(item)
            },
            NonZeroUsize::new(2),
        );
        assert!(matches!(failed, Err(BatchError::Policy("inference"))));
        assert_eq!(prepared.get(), 2);
        assert_eq!(teacher.observations[1], teacher.observations[0][..2]);
    }

    #[test]
    fn priority_reanalysis_commits_only_after_a_successful_step() {
        let config = ReplayConfig {
            capacity: 10,
            warmup: 10,
            batch_size: 20,
            every: 1,
            updates: 1,
        };
        let mut trainer = PrioritizedTrainer::new(config, 49).unwrap();
        for i in 1..=10 {
            trainer.push(row(i), NonZeroU64::new(i).unwrap());
        }
        let mut teacher = Teacher {
            fail: true,
            ..Default::default()
        };
        let before = trainer.state();
        let length = NonZeroUsize::new(3).unwrap();
        let mut starts = Vec::new();
        for fail in [true, false] {
            teacher.fail = fail;
            let error = trainer.update_reanalyzed_sequences(
                2,
                length,
                &mut teacher,
                root,
                |batch, _, p| {
                    starts.extend(batch.iter().map(|s| s.index));
                    p.fill(NonZeroU64::MAX);
                    Err::<(), _>("retry")
                },
            );
            assert_eq!(
                error,
                Err(if fail {
                    ReanalysisError::Teacher(BatchError::Policy("inference"))
                } else {
                    ReanalysisError::Learner("retry")
                })
            );
            assert_eq!(trainer.state(), before);
        }
        let mut expected = (1..=10).collect::<Vec<_>>();
        trainer
            .update_reanalyzed_sequences(2, length, &mut teacher, root, |batch, labels, p| {
                assert!(batch.iter().map(|s| s.index).eq(starts));
                let labels = labels.try_map(|d| Ok::<_, Infallible>(d.info))?;
                for (i, (sample, next)) in batch.iter().zip(p).enumerate() {
                    assert_eq!(sample.probability, (sample.index + 1) as f64 / 55.);
                    assert_eq!(next.get(), (sample.index + 1) as u64);
                    check(i, sample.row, &labels);
                    *next = NonZeroU64::new(111 + i as u64).unwrap();
                    expected[sample.index] = next.get();
                }
                Ok::<_, Infallible>(())
            })
            .unwrap()
            .unwrap();
        assert!(trainer.entries().map(|(_, p)| p.get()).eq(expected));
        assert_eq!(trainer.pending(), 0);
        assert!(
            teacher
                .observations
                .windows(2)
                .all(|pair| pair[0] == pair[1])
        );
    }
}
