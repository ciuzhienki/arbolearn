use super::*;
use crate::rl::{ActionEstimate, ActionQuery, Replay, returns::TraceError};

const SEED: u64 = u64::MAX - 1;
type Row = Transition<usize, usize, f64, f64>;
type Query<'a> = ActionQuery<'a, usize, usize>;

fn stream() -> Vec<Row> {
    let mut rng = crate::rng::Rng::new(57_129);
    let mut rows = (0..43)
        .map(|i| Row {
            observation: i,
            action: i + 4,
            info: 0.125 + rng.open01() * 0.8,
            next: Step {
                discount: 0.3 + rng.open01() * 0.7,
                ..Step::new(i + 1, rng.open01() - 0.5)
            },
        })
        .collect::<Vec<_>>();
    rows[2].next.end = End::Terminated;
    rows[3].next.end = End::Truncated;
    rows[3].next.observation = 600;
    rows[7].next.discount = 0.;
    rows[19].next.end = End::Truncated;
    rows[19].next.observation = 500;
    rows
}

fn predict(s: usize, action: Option<usize>) -> ActionEstimate {
    let value = (s as f64).sin();
    let Some(a) = action else {
        return ActionEstimate {
            value,
            q: f64::NAN,
            probability: f64::NAN,
        };
    };
    let probability = (a % 5) as f64 / 4.;
    ActionEstimate {
        value,
        q: if probability == 0. {
            f64::NAN
        } else {
            (a as f64).cos()
        },
        probability,
    }
}

#[test]
fn seeded_batches_match_independent_traces_at_every_start_and_horizon() {
    let rows = stream();
    let saved = rows.clone();
    let mut replay = Replay::new(limit(rows.len()));
    replay.extend(rows.iter().cloned());
    let windows = (0..rows.len())
        .map(|i| replay.sequence(i, 0, NonZeroUsize::MAX).unwrap())
        .collect::<Vec<_>>();
    let batch = windows.iter().collect::<Vec<_>>();
    for retrace in [false, true] {
        let behavior = |&p: &f64| retrace.then_some(p);
        let trace = |r: &Row| {
            let e = predict(r.observation, Some(r.action));
            if retrace {
                e.retrace(r.info)
            } else {
                e.tree_backup()
            }
        };
        for depth in [1, 2, 5, 8, 17, usize::MAX] {
            let plan = spread(depth);
            let mut observed = Vec::new();
            let mut teacher = |batch: &[Query<'_>]| {
                assert!(batch.len() <= 3 && !batch.is_empty());
                Ok::<Vec<_>, ()>(
                    batch
                        .iter()
                        .map(|q| {
                            observed.push((q.seed, *q.observation, q.action.copied()));
                            predict(*q.observation, q.action.copied())
                        })
                        .collect(),
                )
            };
            let gamma = 0.93;
            let samples = plan
                .reanalyze_forecasts(&rows, &mut teacher, gamma, SEED, Some(limit(3)), behavior)
                .unwrap();
            let labels = plan
                .reanalyze(&rows, &mut teacher, gamma, SEED, Some(limit(3)), behavior)
                .unwrap();
            let sampled = plan
                .reanalyze_starts(&batch, &mut teacher, gamma, SEED, Some(limit(3)), behavior)
                .unwrap();
            let queries = rows
                .iter()
                .enumerate()
                .filter_map(|(i, r)| {
                    let next = rows.get(i + 1).filter(|_| depth > 1 && !r.next.end.done());
                    (r.next.backup(gamma).discount > 0.).then_some((
                        SEED.wrapping_add(i as u64),
                        r.next.observation,
                        next.map(|n| n.action),
                    ))
                })
                .collect::<Vec<_>>();
            assert_eq!(observed, queries.repeat(3));
            assert_eq!(samples.len(), rows.len());
            assert_eq!(labels.len(), rows.len());
            assert_eq!(sampled.len(), rows.len());
            for (start, (sample, label)) in samples.iter().zip(labels).enumerate() {
                let mut mean = 0.;
                let mut bootstrap = 0.;
                let mut count = 0;
                for ((n, value), (width, weight)) in sample.estimates().zip(plan.weights()) {
                    assert_eq!(n, width);
                    count += 1;
                    let end = start.saturating_add(n).min(rows.len());
                    let want = off_policy_returns(&rows[start..end], gamma, 1., trace, |_, &s| {
                        predict(s, None).value
                    })
                    .unwrap()[0];
                    assert!(
                        (want - value).abs() < 1e-13,
                        "{retrace} {start} {depth} {n}"
                    );
                    mean += weight * want;
                    let mut d = 1.;
                    for i in start..end {
                        let step = &rows[i].next;
                        d *= step.backup(gamma).discount;
                        if step.end.done() || d == 0. || i + 1 == rows.len() || depth == 1 {
                            break;
                        }
                        d *= trace(&rows[i + 1]).coefficient(Lambda(1.)).unwrap();
                    }
                    bootstrap += weight * d;
                }
                assert_eq!(count, plan.weights.len());
                assert!((mean - label).abs() < 1e-13);
                assert!((mean - sampled[start]).abs() < 1e-13);
                assert!((mean - sample.target()).abs() < 1e-13);
                assert!((bootstrap - sample.bootstrap()).abs() < 1e-13);
            }
        }
    }
    assert_eq!(rows, saved);
}

#[test]
fn one_step_uses_own_successors_and_only_calibration_needs_the_recorded_actions() {
    let mut rows = stream();
    rows.swap(0, 10);
    let cold = plan(5);
    let mut teacher = |batch: &[Query<'_>]| {
        Ok::<Vec<_>, ()>(
            batch
                .iter()
                .map(|q| {
                    assert!(q.action.is_none());
                    ActionEstimate::bootstrap(*q.observation as f64)
                })
                .collect(),
        )
    };
    let actual = cold
        .reanalyze(&rows, &mut teacher, 1., SEED, None, |_| panic!())
        .unwrap();
    let expected = rows
        .iter()
        .map(|r| {
            let edge = r.next.backup(1.);
            edge.discount
                .mul_add(r.next.observation as f64, edge.reward)
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
    let mut reject = |_: &[Query<'_>]| Err::<Vec<ActionEstimate>, _>(7);
    let plan = spread(5);
    assert!(
        plan.reanalyze(&[], &mut reject, 1., 0, None, |_: &f64| panic!())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        plan.reanalyze(&rows, &mut reject, 0., 0, None, |_| panic!())
            .unwrap(),
        rows.iter().map(|r| r.next.reward).collect::<Vec<_>>()
    );
    let closed = plan
        .reanalyze_forecasts(&rows, &mut reject, 0., 0, None, |_| panic!())
        .unwrap();
    assert!(closed.iter().all(|sample| sample.bootstrap() == 0.));
}

#[test]
fn a_rejected_prediction_or_invalid_input_returns_no_partial_batch() {
    let mut rows = stream();
    let plan = spread(5);
    for failure in [None, Some(0), Some(2)] {
        let mut calls = 0;
        let mut reject = |_: &[Query<'_>]| {
            calls += 1;
            let count = if calls == 2 { failure.ok_or(7)? } else { 1 };
            Ok(vec![ActionEstimate::bootstrap(0.); count])
        };
        let result = plan.reanalyze(&rows, &mut reject, 1., 0, Some(limit(1)), |_| None);
        assert_eq!(calls, 2);
        assert_eq!(
            result,
            Err(match failure {
                Some(received) => TraceError::Count {
                    expected: 1,
                    received
                },
                None => TraceError::Prediction(7),
            })
        );
    }
    let mut teacher =
        |batch: &[Query<'_>]| Ok::<_, ()>(vec![ActionEstimate::bootstrap(0.); batch.len()]);
    assert_eq!(
        plan.reanalyze(&rows, &mut teacher, 1., 0, None, |_| Some(0.)),
        Err(TraceError::Return(Error::InvalidProbability))
    );
    assert_eq!(
        plan.reanalyze(&rows, &mut teacher, f64::NAN, 0, None, |_| None),
        Err(TraceError::Return(Error::InvalidDiscount))
    );
    rows[2].next.discount = -1.;
    assert_eq!(
        plan.reanalyze(&rows, &mut teacher, 0., 0, None, |_| None),
        Err(TraceError::Return(Error::InvalidDiscount))
    );
}

#[test]
fn a_mixture_reaching_the_same_cut_uses_one_reverse_backup() {
    let mut plan = plan(8);
    plan.weights = vec![0., 0., 0.5, 0.5];
    let mut rows = [row(0), row(1), row(2)];
    for r in &mut rows[..2] {
        r.next.reward = 0.;
        r.next.discount = 2f64.powi(-600);
    }
    let payoff = 2f64.powi(1023);
    rows[2].next = Step::terminal(3, payoff);
    // The product of the discounts rounds to zero, but both successive
    // discounted rewards are normal. Neither horizon needs an earlier leaf.
    let expected = [2f64.powi(-177), 2f64.powi(423), payoff];
    assert_eq!(plan.targets(&rows, 1., |_| panic!()).unwrap(), expected);

    let mut teacher = |batch: &[ActionQuery<'_, usize, ()>]| {
        assert!(batch.iter().all(|q| q.action.is_some()));
        let matched = ActionEstimate {
            value: 0.,
            q: 0.,
            probability: 0.5,
        };
        Ok::<_, ()>(vec![matched; batch.len()])
    };
    let labels = plan
        .reanalyze(&rows, &mut teacher, 1., SEED, Some(limit(1)), |_| Some(0.5))
        .unwrap();
    assert_eq!(labels, expected);
}

#[test]
fn an_overflowing_block_and_sampled_suffix_keep_the_same_first_payoff() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let mut plan = plan(5);
    plan.weights = vec![0., 0., 0., 1.];
    let rows = [tiny, -m, -m, m, m, -m]
        .into_iter()
        .enumerate()
        .map(|(i, reward)| {
            let mut r = row(i);
            r.next.reward = reward;
            r
        })
        .collect::<Vec<_>>();
    let expected = [tiny, -m, 0., m, 0., -m];
    assert_eq!(plan.targets(&rows, 1., |_| 0.).unwrap(), expected);
    let mut teacher = |batch: &[ActionQuery<'_, usize, ()>]| {
        let branch = ActionEstimate {
            value: 0.,
            q: 0.,
            probability: 1.,
        };
        Ok::<_, ()>(vec![branch; batch.len()])
    };
    let labels = plan
        .reanalyze(&rows, &mut teacher, 1., SEED, None, |_| None)
        .unwrap();
    assert_eq!(labels, expected);
    let mut replay = Replay::new(limit(rows.len()));
    replay.extend(rows);
    let start = replay.sequence(0, 0, NonZeroUsize::MAX).unwrap();
    let sample = plan
        .reanalyze_starts(&[&start], &mut teacher, 1., SEED, None, |_| None)
        .unwrap();
    assert_eq!(sample, [tiny]);
}

#[test]
fn a_large_recorded_q_cancels_at_a_cut_without_absorbing_small_rewards() {
    let plan = spread(3);
    let mut rows = vec![row(0), row(1)];
    rows[0].next.reward = 1.;
    for (v, q) in [(2., 2f64.powi(54)), (f64::MAX, -f64::MAX)] {
        rows[1].next = Step::terminal(2, q);
        let mut teacher = |_: &[ActionQuery<'_, usize, ()>]| {
            Ok::<_, ()>(vec![ActionEstimate {
                value: v,
                q,
                probability: 1.,
            }])
        };
        let samples = plan
            .reanalyze_forecasts(&rows, &mut teacher, 1., 0, None, |_| None)
            .unwrap();
        assert_eq!(samples[0].values, [1. + v; 3]);
        assert_eq!(samples[1].values, [q; 3]);
    }
}

#[test]
fn an_unused_q_beyond_a_stop_cannot_leak_through_a_rounded_discount_product() {
    let plan = spread(3);
    let mut rows = vec![row(0), row(1), row(2)];
    rows[0].next.reward = 1.;
    rows[1].next.reward = 1.;
    rows[2].next = Step::terminal(3, 0.);
    let mut teacher = |_: &[ActionQuery<'_, usize, ()>]| {
        Ok::<_, ()>(
            [0., 1e250]
                .map(|q| ActionEstimate {
                    value: 0.,
                    q,
                    probability: 1.,
                })
                .to_vec(),
        )
    };
    let samples = plan
        .reanalyze_forecasts(&rows, &mut teacher, 0.9, 0, None, |_| None)
        .unwrap();
    assert_eq!(samples[0].values[1], 1.9);
}

#[test]
fn player_coordinates_and_unequal_discounts_share_one_plan() {
    let rows = [0, 1, 2, 3].map(|i| Transition {
        observation: i,
        action: (),
        info: 0.5,
        next: Step {
            discount: 0.25 * f64::from(i + 1),
            ..Step::new(i + 1, GeneralSum([f64::from(i), 1.]))
        },
    });
    let mut teacher = |batch: &[ActionQuery<'_, i32, ()>]| {
        Ok::<_, ()>(vec![
            ActionEstimate {
                value: GeneralSum([3., 2.]),
                q: GeneralSum([1., -2.]),
                probability: 0.25,
            };
            batch.len()
        ])
    };
    let mut plan = plan(3);
    plan.weights = vec![0.25, 0., 0.75];
    let labels = plan
        .reanalyze(&rows, &mut teacher, 0.5, 0, None, |&p| Some(p))
        .unwrap();
    let mut replay = Replay::new(limit(rows.len()));
    replay.extend(rows);
    let windows = [2, 0, 1, 0].map(|i| replay.sequence(i, 1, NonZeroUsize::MAX).unwrap());
    let sampled = plan
        .reanalyze_starts(&windows.each_ref(), &mut teacher, 0.5, 0, None, |&p| {
            Some(p)
        })
        .unwrap();
    assert_eq!(sampled, windows.each_ref().map(|w| labels[w.start()]));
    for (i, actual) in labels.iter().enumerate() {
        let mut expected = GeneralSum::zero();
        for (n, w) in plan.weights() {
            let end = (i + n).min(rows.len());
            let v = GeneralSum([3., 2.]);
            let q = GeneralSum([1., -2.]);
            let returns = off_policy_returns(
                &rows[i..end],
                0.5,
                1.,
                |_| Trace::retrace(v, q, 0.25, 0.5),
                |_, _| v,
            )
            .unwrap();
            expected = expected.plus_scaled(returns[0], w);
        }
        assert_eq!(*actual, expected);
    }
}
