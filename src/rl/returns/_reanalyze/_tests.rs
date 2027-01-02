mod precision;

use super::*;
use crate::rl::{
    ActionEstimate, Discrete, Step,
    control::{EpsilonGreedy, QTable},
    returns::off_policy_returns,
};

#[test]
fn skipped_rows_keep_seed_positions_and_cuts_request_only_the_last_observation() {
    let mut rows = (0..7)
        .map(|i| Transition {
            observation: i,
            action: i + 7,
            info: 0.25,
            next: Step::new(i + 1, i as f64),
        })
        .collect::<Vec<_>>();
    rows[1].next.end = End::Terminated;
    rows[2].next.discount = 0.;
    rows[4].next.end = End::Truncated;
    rows[4].next.observation = 77;
    for limit in [None, NonZeroUsize::new(1), NonZeroUsize::new(3)] {
        let cfg = TraceConfig {
            seed: u64::MAX - 1,
            gamma: 0.5,
            lambda: 0.75,
            batch_limit: limit,
        };
        let mut calls = Vec::new();
        let mut seen = Vec::new();
        let value = |i: usize| ActionEstimate {
            value: i as f64,
            q: 2.,
            probability: 0.125,
        };
        let mut teacher = |batch: &[ActionQuery<'_, usize, usize>]| {
            calls.push(batch.len());
            seen.extend(
                batch
                    .iter()
                    .map(|q| (q.seed, *q.observation, q.action.copied())),
            );
            Ok::<Vec<_>, ()>(batch.iter().map(|q| value(*q.observation)).collect())
        };
        let out = reanalyze_returns(&rows, &mut teacher, cfg, |&p| Some(p)).unwrap();
        let expected = off_policy_returns(
            &rows,
            cfg.gamma,
            cfg.lambda,
            |r| value(r.observation).retrace(r.info),
            |_, &s| s as f64,
        )
        .unwrap();
        assert_eq!(out, expected);
        assert_eq!(calls.iter().sum::<usize>(), 5);
        assert!(
            calls
                .iter()
                .all(|&n| n > 0 && n <= limit.map_or(5, NonZeroUsize::get))
        );
        assert_eq!(
            seen,
            [
                (u64::MAX - 1, 1, Some(8)),
                (1, 4, Some(11)),
                (2, 77, None),
                (3, 6, Some(13)),
                (4, 7, None),
            ]
        );
    }
}

#[test]
fn table_keeps_the_behavior_data_and_obeys_ties_and_time_limits() {
    let rows = [
        Transition {
            observation: Discrete::new(0, [3]),
            action: 3,
            info: 0.,
            next: Step::new(Discrete::new(1, [7, 9]), 1.),
        },
        Transition {
            observation: Discrete::new(1, [7, 9]),
            action: 9,
            info: 0.25,
            next: Step::new(Discrete::new(2, [3]), 2.),
        },
    ];
    let saved = rows.clone();
    let mut table = QTable::default();
    table.set(2, 3, 4.).unwrap();
    let mut target = table.policy(EpsilonGreedy::GREEDY);
    let cfg = TraceConfig::default();
    assert_eq!(
        reanalyze_returns(&rows, &mut target, cfg, |_| None).unwrap(),
        [4., 6.]
    );
    assert_eq!(
        reanalyze_returns(&rows, &mut target, cfg, |&p| Some(p)).unwrap(),
        [7., 6.]
    );
    assert_eq!(
        reanalyze_returns(&rows, &mut target, cfg, |_| Some(0.)),
        Err(TraceError::Return(Error::InvalidProbability))
    );
    assert_eq!(rows, saved);
}

#[test]
fn reject_missing_extra_and_failed_predictions_and_avoid_dead_queries() {
    let rows = [Transition {
        observation: (),
        action: (),
        info: (),
        next: Step::new((), 5.),
    }];
    let cfg = TraceConfig::default();
    let mut bad = |_: &[ActionQuery<'_, (), ()>]| Err(7);
    assert_eq!(
        reanalyze_returns(&rows, &mut bad, cfg, |_| None),
        Err(TraceError::Prediction(7))
    );
    for received in [0, 2] {
        let mut short = |_: &[ActionQuery<'_, (), ()>]| {
            Ok::<_, ()>(vec![ActionEstimate::bootstrap(2.); received])
        };
        assert_eq!(
            reanalyze_returns(&rows, &mut short, cfg, |_| None),
            Err(TraceError::Count {
                expected: 1,
                received
            })
        );
    }
    for gamma in [0., -1., f64::NAN] {
        let out = reanalyze_returns(&rows, &mut bad, TraceConfig { gamma, ..cfg }, |_| panic!());
        if gamma == 0. {
            assert_eq!(out.unwrap(), [5.]);
        } else {
            assert_eq!(out, Err(TraceError::Return(Error::InvalidDiscount)));
        }
    }
    assert!(
        reanalyze_returns(&rows[..0], &mut bad, cfg, |_| panic!())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn an_invalid_slice_never_reaches_the_teacher_even_for_one_step_or_baselines() {
    use crate::rl::returns::{ReturnFit, reanalyze_vtrace};

    let plan = ReturnFit::<f64>::new(NonZeroUsize::new(2).unwrap()).freeze();
    for (reward, discount, error) in [
        (f64::NAN, 0., Error::NonFinite),
        (1., -1., Error::InvalidDiscount),
    ] {
        let mut last = Step::terminal((), reward);
        last.discount = discount;
        let rows = [Step::new((), 1.), last].map(|next| Transition {
            observation: (),
            action: (),
            info: (),
            next,
        });
        for batch_limit in [None, Some(NonZeroUsize::MIN)] {
            let mut calls = 0;
            let mut teacher = |_: &[ActionQuery<'_, (), ()>]| {
                calls += 1;
                Err::<Vec<ActionEstimate>, _>("teacher")
            };
            let expected = TraceError::Return(error);
            for lambda in [0., 1.] {
                let cfg = TraceConfig {
                    lambda,
                    batch_limit,
                    ..Default::default()
                };
                assert_eq!(
                    reanalyze_returns(&rows, &mut teacher, cfg, |_| None).unwrap_err(),
                    expected
                );
                assert_eq!(
                    reanalyze_advantages(&rows, &mut teacher, cfg, |_| None).unwrap_err(),
                    expected
                );
                assert_eq!(
                    reanalyze_vtrace(&rows, &mut teacher, cfg, |_| 1.).unwrap_err(),
                    expected
                );
            }
            assert_eq!(
                plan.reanalyze(&rows, &mut teacher, 1., 0, batch_limit, |_| None)
                    .unwrap_err(),
                expected
            );
            assert_eq!(
                plan.reanalyze_forecasts(&rows, &mut teacher, 1., 0, batch_limit, |_| None)
                    .unwrap_err(),
                expected
            );
            assert_eq!(calls, 0);
        }
    }
}

#[test]
fn a_failed_streaming_batch_leaves_the_invalid_next_step_unread() {
    let steps = [Step::new((), 1.), Step::terminal((), f64::NAN)];
    let mut stream = steps.iter();
    let mut teacher = |_: &[ActionQuery<'_, (), ()>]| Err::<Vec<ActionEstimate>, _>("teacher");
    assert_eq!(
        bootstrap_returns(&mut stream, &mut teacher, -1., 0, None),
        Err(TraceError::Return(Error::InvalidDiscount))
    );
    assert_eq!(stream.len(), steps.len());
    assert_eq!(
        bootstrap_returns(&steps, &mut teacher, 1., 0, None),
        Err(TraceError::Return(Error::NonFinite))
    );
    assert_eq!(
        bootstrap_returns(&mut stream, &mut teacher, 1., 0, Some(NonZeroUsize::MIN)),
        Err(TraceError::Prediction("teacher"))
    );
    assert_eq!(stream.len(), 1);
    assert_eq!(
        bootstrap_returns(&mut stream, &mut teacher, 1., 0, None),
        Err(TraceError::Return(Error::NonFinite))
    );
}

#[test]
fn at_zero_lambda_shuffled_actions_keep_their_own_successors() {
    let rows = [6_usize, 9, 4, 0, 1, 3].map(|i| Transition {
        observation: i,
        action: 2,
        info: (),
        next: match i {
            9 => Step::terminal(i + 1, 2.),
            4 => Step {
                discount: 0.,
                ..Step::new(i + 1, 3.)
            },
            0 => Step {
                end: End::Truncated,
                discount: 0.5,
                ..Step::new(i + 1, -1.)
            },
            _ => Step::new(i + 1, 1.),
        },
    });
    for batch_limit in [None, NonZeroUsize::new(1), NonZeroUsize::new(3)] {
        let cfg = TraceConfig {
            lambda: 0.,
            gamma: 0.5,
            seed: u64::MAX,
            batch_limit,
        };
        let mut seen = Vec::new();
        let mut teacher = |queries: &[ActionQuery<'_, usize, i32>]| {
            assert!(
                !queries.is_empty() && queries.len() <= batch_limit.map_or(6, NonZeroUsize::get)
            );
            Ok::<Vec<_>, ()>(
                queries
                    .iter()
                    .map(|q| {
                        assert!(q.action.is_none());
                        seen.push((q.seed, *q.observation));
                        ActionEstimate::bootstrap(*q.observation as f64)
                    })
                    .collect(),
            )
        };
        let values = reanalyze_returns(&rows, &mut teacher, cfg, |_| panic!()).unwrap();
        assert_eq!(values, [4.5, 2., 3., -0.75, 2., 3.]);
        assert_eq!(seen, [(u64::MAX, 7), (2, 1), (3, 2), (4, 4)]);
    }
}

#[test]
fn independent_steps_handle_vector_rewards_failures_and_closed_edges() {
    use crate::utility::GeneralSum;
    let mut steps = [
        Step::new(1, GeneralSum([1., 2.])),
        Step::terminal(2, GeneralSum([0., 2.])),
    ];
    let mut target = |batch: &[ActionQuery<'_, i32, ()>]| {
        assert_eq!(batch.len(), 1);
        Ok::<_, ()>(vec![ActionEstimate::bootstrap(GeneralSum([4., -2.]))])
    };
    assert_eq!(
        bootstrap_returns(&steps, &mut target, 0.5, 0, None).unwrap(),
        [GeneralSum([3., 1.]), GeneralSum([0., 2.])]
    );
    let mut fail = |_: &[ActionQuery<'_, i32, ()>]| Err(7);
    assert_eq!(
        bootstrap_returns(&steps, &mut fail, 0., 0, None).unwrap(),
        steps.each_ref().map(|s| s.reward)
    );
    assert_eq!(
        bootstrap_returns(&steps, &mut fail, 1., 0, None),
        Err(TraceError::Prediction(7))
    );
    let mut missing = |_: &[ActionQuery<'_, i32, ()>]| Ok::<_, ()>(vec![]);
    assert_eq!(
        bootstrap_returns(&steps, &mut missing, 1., 0, None),
        Err(TraceError::Count {
            expected: 1,
            received: 0
        })
    );
    let mut bad = |_: &[ActionQuery<'_, i32, ()>]| {
        Ok::<_, ()>(vec![ActionEstimate::bootstrap(GeneralSum([0., f64::NAN]))])
    };
    assert_eq!(
        bootstrap_returns(&steps, &mut bad, 1., 0, None),
        Err(TraceError::Return(Error::NonFinite))
    );
    steps[1].discount = -0.1;
    assert_eq!(
        bootstrap_returns(&steps, &mut target, 1., 0, None),
        Err(TraceError::Return(Error::InvalidDiscount))
    );
}

#[test]
fn one_baseline_per_decision_recovers_gae_and_shares_the_incoming_prediction() {
    use crate::rl::returns::gae;

    let mut rows: Vec<_> = (0..8)
        .map(|i| Transition {
            observation: i,
            info: f64::from(i),
            action: 0,
            next: Step::new(i + 1, 2.),
        })
        .collect();
    rows[1].next = Step::terminal(26, 4.);
    rows[2].next.end = End::Truncated;
    rows[2].next.observation = 19;
    rows[4].next.discount = 0.;
    rows[5].next.discount = 0.5;
    for gamma in [0., 0.5, 1.] {
        for lambda in [0., 0.75, 1.] {
            for batch_limit in [None, NonZeroUsize::new(1), NonZeroUsize::new(3)] {
                let cfg = TraceConfig {
                    gamma,
                    lambda,
                    seed: u64::MAX,
                    batch_limit,
                };
                let mut seen = Vec::new();
                let mut target = |queries: &[ActionQuery<'_, i32, i32>]| {
                    assert!(
                        !queries.is_empty()
                            && queries.len() <= batch_limit.map_or(10, NonZeroUsize::get)
                    );
                    Ok::<Vec<_>, ()>(
                        queries
                            .iter()
                            .map(|q| {
                                seen.push((*q.observation, q.seed, q.action.is_some()));
                                let v = f64::from(*q.observation);
                                ActionEstimate {
                                    value: v,
                                    q: v,
                                    probability: 0.5,
                                }
                            })
                            .collect(),
                    )
                };
                let got = reanalyze_advantages(&rows, &mut target, cfg, |_| Some(0.5)).unwrap();
                let expected = gae(&rows, gamma, lambda, |v| *v, |_, &obs| f64::from(obs)).unwrap();
                assert_eq!(got, expected);
                seen.sort();
                assert_eq!(seen.len(), if gamma == 0. { 8 } else { 10 });
                for (i, &query) in seen.iter().take(8).enumerate() {
                    let first = gamma == 0. || matches!(i, 0 | 2 | 3 | 5);
                    let offset = if first { 8 + i } else { i - 1 };
                    assert_eq!(
                        query,
                        (
                            i as i32,
                            u64::MAX.wrapping_add(offset as u64),
                            !first && lambda > 0.
                        )
                    );
                }
                if gamma > 0. {
                    assert_eq!(&seen[8..], &[(8, 6, false), (19, 1, false)]);
                }
            }
        }
    }
}

#[test]
fn reanalysis_retains_each_seeded_return_and_rejects_baseline_overflow() {
    let rows = [0, 1, 2, 3].map(|i| Transition {
        observation: i,
        action: i,
        info: 0.5,
        next: if i % 2 == 0 {
            Step::new(i + 1, 1.)
        } else {
            Step::terminal(i + 1, 2.)
        },
    });
    for lambda in [0., 0.8] {
        let cfg = TraceConfig {
            lambda,
            batch_limit: NonZeroUsize::new(3),
            ..Default::default()
        };
        let mut target = |queries: &[ActionQuery<'_, i32, i32>]| {
            Ok::<Vec<_>, ()>(
                queries
                    .iter()
                    .map(|q| ActionEstimate {
                        value: q.seed as f64,
                        q: 3.,
                        probability: 0.25,
                    })
                    .collect(),
            )
        };
        let labels = reanalyze_advantages(&rows, &mut target, cfg, |&p| Some(p)).unwrap();
        let returns = reanalyze_returns(&rows, &mut target, cfg, |&p| Some(p)).unwrap();
        // At the two live starts the next value minus the starting baseline is -4. The correction is lambda * 0.5 * (2 - 3). Computing G and then subtracting 6 can give an adjacent floating-point value.
        let shifted = -3. - 0.5 * lambda;
        for ((a, r), expected) in labels.iter().zip(returns).zip([shifted, 2., shifted, 0.]) {
            assert_eq!(a.target, r);
            assert!(
                a.advantage == expected
                    || a.advantage == expected.next_down()
                    || a.advantage == expected.next_up()
            );
        }
    }
    let mut bad =
        |_: &[ActionQuery<'_, i32, i32>]| Ok::<_, ()>(vec![ActionEstimate::bootstrap(-f64::MAX)]);
    let mut last = rows[1];
    last.next.reward = f64::MAX;
    assert_eq!(
        reanalyze_advantages(&[last], &mut bad, TraceConfig::default(), |_| None),
        Err(TraceError::Return(Error::NonFinite))
    );
}

#[test]
fn changing_the_reference_of_a_recorded_branch_preserves_small_advantages() {
    let rows = [1., 1., -1.].map(|reward| Transition {
        observation: 0,
        action: 0,
        info: (),
        next: Step::new(1, reward),
    });
    for gap in [0., 2.] {
        let mut target = |queries: &[ActionQuery<'_, i32, i32>]| {
            Ok::<_, ()>(
                queries
                    .iter()
                    .map(|q| ActionEstimate {
                        value: 1e16,
                        q: if q.action.is_some() {
                            1e16 + gap
                        } else {
                            f64::NAN
                        },
                        probability: 0.5,
                    })
                    .collect::<Vec<_>>(),
            )
        };
        for (mu, weight) in [(Some(0.5), 0.5), (None, 0.25)] {
            let cfg = TraceConfig {
                lambda: 0.5,
                ..Default::default()
            };
            let result = reanalyze_advantages(&rows, &mut target, cfg, |_| mu).unwrap();
            let last = -1.;
            let middle = 1. + weight * (last - gap);
            let first = 1. + weight * (middle - gap);
            assert_eq!(
                result.iter().map(|a| a.advantage).collect::<Vec<_>>(),
                [first, middle, last]
            );
        }
    }
}
