use super::*;
use crate::rl::returns::{Error, ReturnFit, reanalyze_returns};
use crate::rl::{End, Replay, Step};
use std::convert::Infallible;

type Row = Transition<usize, usize, f64, f64>;

fn stream() -> Replay<Row> {
    let mut replay = Replay::new(NonZeroUsize::new(15).unwrap());
    for i in 0..18 {
        let mut next = Step::new(i + 1, i as f64 - 6.);
        match i {
            6 => {
                next.end = End::Truncated;
                next.observation = 600;
            }
            9 => next.discount = 0.,
            12 => next = Step::terminal(1200, 3.),
            15 => next.discount = 0.75,
            _ => {}
        }
        replay.push(Transition {
            observation: i,
            action: 100 + i,
            next,
            info: 0.25 + 0.125 * (i % 5) as f64,
        });
    }
    replay
}

fn estimate(q: &ActionQuery<'_, usize, usize>) -> ActionEstimate {
    let value = *q.observation as f64 + q.seed as i64 as f64 / 10.;
    if let Some(&a) = q.action {
        assert_eq!(a, *q.observation + 100);
        ActionEstimate {
            value,
            probability: 0.25,
            q: value - 0.125,
        }
    } else {
        ActionEstimate::bootstrap(value)
    }
}

fn actual(batch: &[ActionQuery<'_, usize, usize>]) -> Result<Vec<ActionEstimate>, Infallible> {
    Ok(batch.iter().map(estimate).collect())
}

fn fitted_pair() -> ReturnPlan {
    let mut fit = ReturnFit::new(NonZeroUsize::new(2).unwrap());
    let calibration = fit
        .freeze()
        .edges([(Backup::identity(), 0.), (Backup::identity(), 2.)])
        .unwrap();
    fit.observe(calibration, 1.).unwrap();
    let plan = fit.freeze();
    assert_eq!(plan.weights().collect::<Vec<_>>(), [(1, 0.5), (2, 0.5)]);
    plan
}

#[test]
fn fitted_depths_restart_at_each_draw_and_query_only_their_union() {
    let replay = stream();
    let plan = fitted_pair();
    let windows = [(7, 5), (0, 1), (6, 4), (0, 4), (1, 2), (7, 5), (3, 1)].map(|(i, n)| {
        replay
            .sequence(i, 3, NonZeroUsize::new(n).unwrap())
            .unwrap()
    });
    let seed = u64::MAX - 1;
    let expected = windows.each_ref().map(|w| {
        let rows = w.steps().take(2).cloned().collect::<Vec<_>>();
        let at = seed.wrapping_add(w.start() as u64);
        plan.reanalyze(&rows, &mut actual, 0.75, at, None, |&p| Some(p))
            .unwrap()[0]
    });
    for limit in [None, NonZeroUsize::new(1), NonZeroUsize::new(3)] {
        let mut seen = Vec::new();
        let mut teacher = |batch: &[ActionQuery<'_, usize, usize>]| {
            assert!(limit.is_none_or(|n| batch.len() <= n.get()));
            seen.extend(
                batch
                    .iter()
                    .map(|q| (q.seed.wrapping_sub(seed), *q.observation, q.action.copied())),
            );
            actual(batch)
        };
        let mut links = 0;
        let labels = plan
            .reanalyze_starts(&windows.each_ref(), &mut teacher, 0.75, seed, limit, |&p| {
                links += 1;
                Some(p)
            })
            .unwrap();
        assert_eq!(labels.len(), windows.len());
        for (value, wanted) in labels.iter().zip(expected) {
            assert!((value - wanted).abs() < 1e-13);
        }
        assert_eq!(links, 3);
        assert_eq!(
            seen,
            [
                (0, 4, Some(104)),
                (1, 5, Some(105)),
                (2, 6, None),
                (3, 600, None),
                (7, 11, Some(111)),
                (8, 12, None),
            ]
        );
    }
}

#[test]
fn a_finite_mixture_cannot_hide_an_overflowing_active_return() {
    let half = fitted_pair();
    let size = 0.75 * f64::MAX;
    let mut replay = Replay::new(NonZeroUsize::new(2).unwrap());
    replay.extend([0, 1].map(|i| Row {
        observation: i,
        action: i,
        info: 1.,
        next: if i == 0 {
            Step::new(1, size)
        } else {
            Step::terminal(2, size)
        },
    }));
    let w = replay.sequence(0, 0, NonZeroUsize::MAX).unwrap();
    let mut teacher = |_: &[ActionQuery<'_, usize, usize>]| {
        Ok::<_, ()>(vec![ActionEstimate {
            value: -size,
            q: -size,
            probability: 1.,
        }])
    };
    // The one-step target is zero, and the two-step target is twice size.
    // Folding a scalar lambda first would return the representable midpoint.
    let config = TraceConfig {
        lambda: 0.5,
        ..Default::default()
    };
    assert_eq!(
        reanalyze_starts(&[&w], &mut teacher, config, |_| None),
        Ok(vec![size])
    );
    assert_eq!(
        half.reanalyze_starts(&[&w], &mut teacher, 1., 0, None, |_| None),
        Err(TraceError::Return(Error::NonFinite))
    );
}

#[test]
fn a_live_cut_can_overflow_as_a_suffix_but_not_as_a_sampled_return() {
    let pair = fitted_pair();
    for m in [f64::MAX, -f64::MAX] {
        let mut replay = Replay::new(NonZeroUsize::new(2).unwrap());
        replay.extend([0, 1].map(|i| Row {
            observation: i,
            action: i,
            info: 0.5,
            next: if i == 0 {
                Step::new(1, -m)
            } else {
                Step {
                    end: End::Truncated,
                    ..Step::new(2, m)
                }
            },
        }));
        let w = replay.sequence(0, 0, NonZeroUsize::MAX).unwrap();
        let suffix = replay.sequence(1, 0, NonZeroUsize::MAX).unwrap();
        let mut calls = 0;
        let mut teacher = |batch: &[ActionQuery<'_, usize, usize>]| {
            calls += batch.len();
            Ok::<_, ()>(
                batch
                    .iter()
                    .map(|q| {
                        if *q.observation == 2 {
                            ActionEstimate::bootstrap(m)
                        } else {
                            ActionEstimate {
                                value: 0.,
                                q: 0.,
                                probability: 0.5,
                            }
                        }
                    })
                    .collect::<Vec<_>>(),
            )
        };
        // -m + lambda * (m + m) with a matched behavior policy.
        for (lambda, expected) in [(0., -m), (0.25, -0.5 * m), (0.5, 0.), (1., m)] {
            let cfg = TraceConfig {
                lambda,
                ..Default::default()
            };
            assert_eq!(
                reanalyze_starts(&[&w], &mut teacher, cfg, |&p| Some(p)),
                Ok(vec![expected])
            );
        }
        assert_eq!(
            pair.reanalyze_starts(&[&w], &mut teacher, 1., 0, NonZeroUsize::new(1), |&p| Some(
                p
            )),
            Ok(vec![0.])
        );
        // A requested one-step target really does exceed MAX.
        assert_eq!(
            pair.reanalyze_starts(&[&suffix], &mut teacher, 1., 0, None, |_| panic!()),
            Err(TraceError::Return(Error::NonFinite))
        );
        assert_eq!(calls, 1 + 3 * 2 + 2 + 1);
    }
}

#[test]
fn overflowing_prefix_and_suffix_cancel_before_a_zero_discount() {
    let m = f64::MAX;
    let mut replay = Replay::new(NonZeroUsize::new(5).unwrap());
    for (i, reward) in [-m, -m, m, m, f64::NAN].into_iter().enumerate() {
        let mut next = Step::new(i + 1, reward);
        if i == 3 {
            next.discount = 0.;
        }
        replay.push(Row {
            observation: i,
            action: i,
            info: 1.,
            next,
        });
    }
    let w = replay.sequence(0, 0, NonZeroUsize::MAX).unwrap();
    let mut teacher = |batch: &[ActionQuery<'_, usize, usize>]| {
        assert_eq!(batch.len(), 3);
        let estimate = ActionEstimate {
            value: 0.,
            q: 0.,
            probability: 1.,
        };
        Ok::<_, ()>(vec![estimate; batch.len()])
    };
    assert_eq!(
        reanalyze_starts(&[&w], &mut teacher, TraceConfig::default(), |_| None),
        Ok(vec![0.])
    );
}

#[test]
fn a_zero_trace_weight_drops_an_overflowing_suffix_but_still_checks_teacher_inputs() {
    let mut path = [
        Edge {
            backup: Backup::identity(),
            next: Some(ActionEstimate {
                value: 7.,
                q: f64::NAN, // Unused when the recorded action has probability zero.
                probability: 0.,
            }),
            behavior: None,
        },
        Edge {
            backup: Backup {
                reward: f64::MAX,
                discount: 1.,
            },
            next: Some(ActionEstimate::bootstrap(f64::MAX)),
            behavior: None,
        },
    ];
    let lambda = Lambda::new(1.).unwrap();
    assert_eq!(backup::<_, ()>(&path, lambda), Ok(7.));
    path[1].next = Some(ActionEstimate::bootstrap(f64::NAN));
    assert_eq!(
        backup::<_, ()>(&path, lambda),
        Err(TraceError::Return(Error::NonFinite))
    );
}

#[test]
fn sampled_actions_share_successors_and_match_separate_path_backups() {
    let replay = stream();
    let windows = [
        (5, 5),
        (0, 2),
        (5, 2),
        (2, 9),
        (3, 1),
        (5, 5),
        (7, 8),
        (12, 3),
        (13, 1),
    ]
    .map(|(i, n)| {
        replay
            .sequence(i, 3, NonZeroUsize::new(n).unwrap())
            .unwrap()
    });
    let batch = windows.each_ref();
    for lambda in [0., 0.125, 0.75, 1.] {
        for gamma in [0., 0.9375, 1.] {
            for behavior in [false, true] {
                let mu = |&p: &f64| behavior.then_some(p);
                let settings = TraceConfig {
                    lambda,
                    gamma,
                    seed: u64::MAX - 4,
                    batch_limit: None,
                };
                let expected = windows
                    .iter()
                    .map(|w| {
                        let rows = w.steps().cloned().collect::<Vec<_>>();
                        let config = TraceConfig {
                            seed: settings.seed.wrapping_add(w.start() as u64),
                            ..settings
                        };
                        reanalyze_returns(&rows, &mut actual, config, mu).unwrap()[0]
                    })
                    .collect::<Vec<_>>();
                for limit in [None, NonZeroUsize::new(1), NonZeroUsize::new(3)] {
                    let mut seen = Vec::new();
                    let mut target = |queries: &[ActionQuery<'_, usize, usize>]| {
                        assert!(!queries.is_empty());
                        if let Some(limit) = limit {
                            assert!(queries.len() <= limit.get());
                        }
                        seen.extend(queries.iter().map(|q| {
                            (
                                q.seed.wrapping_sub(settings.seed),
                                *q.observation,
                                q.action.copied(),
                            )
                        }));
                        actual(queries)
                    };
                    let labels = reanalyze_starts(
                        &batch,
                        &mut target,
                        TraceConfig {
                            batch_limit: limit,
                            ..settings
                        },
                        mu,
                    )
                    .unwrap();
                    assert_eq!(labels, expected, "{settings:?}");
                    let ids = seen.iter().map(|p| p.0).collect::<Vec<_>>();
                    if gamma == 0. {
                        assert!(ids.is_empty());
                    } else if lambda == 0. {
                        assert_eq!(ids, [0, 2, 3, 5, 7, 12, 13]);
                        assert!(seen.iter().all(|p| p.2.is_none()));
                    } else {
                        assert_eq!(ids, [0, 1, 2, 3, 5, 7, 8, 12, 13, 14]);
                        // A new start exactly at a cutoff does not turn
                        // a bootstrap into a query for the next action.
                        assert_eq!(seen[1], (1, 5, None));
                        assert_eq!(seen[2], (2, 6, Some(106)));
                        assert_eq!(seen[3], (3, 600, None));
                        assert_eq!(seen[4], (5, 9, Some(109)));
                        assert_eq!(seen[9], (14, 18, None));
                    }
                }
            }
        }
    }
}

#[test]
fn wrong_stream_and_invalid_labels_are_rejected() {
    let a = stream();
    let b = a.clone();
    fn make(buffer: &Replay<Row>) -> Sequence<'_, Row> {
        buffer
            .sequence(0, 1, NonZeroUsize::new(2).unwrap())
            .unwrap()
    }
    let windows = [make(&a), make(&b)];
    let config = TraceConfig::default();
    assert_eq!(
        reanalyze_starts(&windows.each_ref(), &mut actual, config, |_| None),
        Err(TraceError::MixedReplay)
    );
    assert_eq!(
        fitted_pair().reanalyze_starts(&windows.each_ref(), &mut actual, 1., 0, None, |_| None),
        Err(TraceError::MixedReplay)
    );
    let batch = [&windows[0]];
    assert_eq!(
        reanalyze_starts(&batch, &mut actual, config, |_| Some(0.)),
        Err(TraceError::Return(Error::InvalidProbability))
    );
    assert_eq!(
        reanalyze_starts(
            &batch,
            &mut |_: &[ActionQuery<'_, usize, usize>]| Err::<Vec<ActionEstimate>, _>("model"),
            config,
            |_| None
        ),
        Err(TraceError::Prediction("model"))
    );
    assert_eq!(
        reanalyze_starts(
            &batch,
            &mut |_: &[ActionQuery<'_, usize, usize>]| Ok::<Vec<ActionEstimate>, ()>(vec![]),
            config,
            |_| None
        ),
        Err(TraceError::Count {
            expected: 2,
            received: 0
        })
    );
    assert!(
        reanalyze_starts(&[], &mut actual, config, |_: &f64| None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn stop_at_zero_discount_without_querying_the_rest_of_the_window() {
    let replay = stream();
    let w = replay
        .sequence(6, 2, NonZeroUsize::new(4).unwrap())
        .unwrap();
    assert_eq!(w.steps().len(), 4);
    assert_eq!(w.first_step().observation, 9);
    let mut teacher =
        |_: &[ActionQuery<'_, usize, usize>]| -> Result<Vec<ActionEstimate>, ()> { panic!() };
    let labels =
        reanalyze_starts(&[&w], &mut teacher, TraceConfig::default(), |_| panic!()).unwrap();
    assert_eq!(labels, [3.]);
}

#[test]
fn invalid_later_transition_never_reaches_the_teacher_even_with_small_batches() {
    let mut replay = Replay::new(NonZeroUsize::new(2).unwrap());
    for (i, reward) in [1., f64::NAN].into_iter().enumerate() {
        replay.push(Transition {
            observation: i,
            action: i,
            next: Step::new(i + 1, reward),
            info: (),
        });
    }
    let w = replay
        .sequence(0, 0, NonZeroUsize::new(2).unwrap())
        .unwrap();
    // The uncalibrated plan stops at one, including validation and inference.
    let cold = ReturnFit::<f64>::new(NonZeroUsize::MAX).freeze();
    let mut bootstrap = |batch: &[ActionQuery<'_, usize, usize>]| {
        assert_eq!(batch.len(), 1);
        assert!(batch[0].action.is_none());
        actual(batch)
    };
    assert_eq!(
        cold.reanalyze_starts(&[&w], &mut bootstrap, 1., 0, None, |_| panic!()),
        Ok(vec![2.])
    );
    for batch_limit in [None, NonZeroUsize::new(1)] {
        let config = TraceConfig {
            batch_limit,
            lambda: 1.,
            gamma: 1.,
            ..Default::default()
        };
        let mut calls = 0;
        let result = reanalyze_starts(
            &[&w],
            &mut |_: &[ActionQuery<'_, usize, usize>]| {
                calls += 1;
                Err::<Vec<ActionEstimate>, _>("teacher")
            },
            config,
            |_| None,
        );
        assert_eq!(result, Err(TraceError::Return(Error::NonFinite)));
        assert_eq!(calls, 0);
    }
}
