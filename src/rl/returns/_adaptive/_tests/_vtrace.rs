use super::*;
use crate::rl::{
    ActionEstimate, ActionQuery, Discrete,
    options::{Input, Options, Sequences},
    returns::{Advantage, TraceError, gae},
};

type Query<'a> = ActionQuery<'a, usize, ()>;

fn predict(i: usize) -> ActionEstimate {
    ActionEstimate {
        q: f64::NAN,
        value: (i as f64).cos(),
        probability: match i {
            5 | 12 => 0.,
            _ => [0.25, 0.125, 0.5, 0.75, 1.][i % 5],
        },
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
}

#[test]
fn state_blocks_match_each_fresh_trace_and_share_queries_at_live_cuts() {
    let mut rows = (1..=33).map(row).collect::<Vec<_>>();
    rows[1].next.end = End::Truncated;
    rows[1].next.observation = 300;
    rows[2].next.end = End::Terminated;
    rows[3].next.discount = 0.;
    // Probability zero, including at a live time limit.
    rows[4].next.end = End::Truncated;
    rows[9].next.discount = 0.375;
    let estimate = |r: &Transition<usize, ()>| predict(r.observation).vtrace(0.5);
    let bootstrap = |_: usize, &i: &usize| predict(i).value;
    let seed = u64::MAX - 2;
    for gamma in [0., 0.93, 1.] {
        let mut queries = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (seed.wrapping_add(i as u64), r.observation, Some(())))
            .collect::<Vec<_>>();
        if gamma > 0. {
            queries.push((seed.wrapping_add(34), 300, None));
            queries.push((seed.wrapping_add(65), 34, None));
        }
        for n in [1, 2, 5, 8, 13, usize::MAX] {
            let plan = spread(n);
            let mut seen = Vec::new();
            let mut teacher = |batch: &[Query<'_>]| {
                assert!(!batch.is_empty() && batch.len() <= 3);
                Ok::<Vec<_>, ()>(
                    batch
                        .iter()
                        .map(|q| {
                            seen.push((q.seed, *q.observation, q.action.copied()));
                            predict(*q.observation)
                        })
                        .collect(),
                )
            };
            let samples = plan
                .reanalyze_vtrace_forecasts(
                    &rows,
                    &mut teacher,
                    gamma,
                    seed,
                    Some(limit(3)),
                    |_| 0.5,
                )
                .unwrap();
            let labels = plan
                .reanalyze_vtrace(&rows, &mut teacher, gamma, seed, Some(limit(3)), |_| 0.5)
                .unwrap();
            assert_eq!(
                labels,
                plan.vtrace(&rows, gamma, estimate, bootstrap).unwrap()
            );
            assert_eq!(seen, queries.repeat(2));
            for (i, sample) in samples.iter().enumerate() {
                let (mut target, mut advantage, mut live) = (0., 0., 0.);
                for ((n, mass), (depth, value)) in plan.weights().zip(sample.estimates()) {
                    assert_eq!(depth, n);
                    let slice = &rows[i..i.saturating_add(n).min(rows.len())];
                    let want = vtrace(slice, gamma, 1., estimate, bootstrap).unwrap()[0];
                    close(value, want.target);
                    target += mass * want.target;
                    advantage += mass * want.advantage;
                    let mut d = 1.;
                    for r in slice {
                        let trace = estimate(r);
                        d *=
                            (trace.target / trace.behavior).min(1.) * r.next.continuation() * gamma;
                        if r.next.end.done() || d == 0. {
                            break;
                        }
                    }
                    live += mass * d;
                }
                close(sample.target(), target);
                close(sample.bootstrap(), live);
                close(labels[i].target, target);
                close(labels[i].advantage, advantage);
            }
        }
    }
}

#[test]
fn a_fitted_two_depth_mixture_keeps_the_centered_residual_before_reset() {
    let m = 2f64.powi(60);
    let mut rows = [row(0), row(1), row(2)];
    rows[0].next.reward = 2.;
    rows[1].next = Step::new(31, 2.);
    rows[1].next.end = End::Truncated;
    rows[2].next = Step::terminal(3, -7.);
    let mut fit = ReturnFit::new(limit(2));
    fit.observe(leaves(&fit.freeze(), [0., 2.]), 1.).unwrap();
    let frozen = fit.freeze();
    fit.observe(leaves(&frozen, [0., 2.]), 2.).unwrap();
    assert_eq!(frozen.weights, [0.5, 0.5]);
    let start = |r: &Transition<usize, ()>| if r.observation < 2 { m } else { 0. };
    let bootstrap = |i: usize, &s: &usize| {
        assert_eq!((i, s), (1, 31));
        m
    };
    for p in [0., 0.5, 0.7, 1.] {
        let estimate = |r: &Transition<usize, ()>| VTrace {
            value: start(r),
            target: p,
            behavior: 1.,
        };
        let labels = frozen.vtrace(&rows, 1., estimate, bootstrap).unwrap();
        assert_eq!(labels[0].target, m);
        close(labels[0].advantage, 2. * p + p * p);
        close(labels[1].advantage, 2. * p);
        close(labels[2].advantage, -7. * p);
        if p == 1. {
            let data = rows.map(|r| Transition {
                observation: r.observation,
                action: (),
                info: start(&r),
                next: r.next,
            });
            assert_eq!(labels, gae(&data, 1., 0.5, |&v| v, bootstrap).unwrap());
        }
    }
}

#[test]
fn an_internal_on_policy_baseline_cannot_enter_the_final_state_value() {
    let mut rows = [row(0), row(1), row(2), row(3)];
    rows[0].next.reward = 1.;
    rows[1].next.reward = 1.;
    rows[2].next = Step::terminal(3, 1.);
    rows[3].next = Step::terminal(4, 1.);
    let mut plan = plan(3);
    plan.weights = vec![0., 0., 1.];
    let labels = plan
        .vtrace(
            &rows,
            0.9,
            |r| VTrace::on_policy(if r.observation == 2 { 1e250 } else { 0. }),
            |_, _| panic!("terminal"),
        )
        .unwrap();
    close(labels[0].target, 2.71);
    close(labels[0].advantage, 2.71);
    close(labels[1].target, 1.9);
    assert_eq!(labels[2].target, 1.);
}

#[test]
fn repeated_clipping_cannot_change_the_sign_of_a_small_advantage() {
    let m = 2f64.powi(60);
    for (n, p) in [(4, 0.73), (4, 0.8), (16, 0.9)] {
        let mut rows = (0..=n).map(row).collect::<Vec<_>>();
        for r in &mut rows {
            r.next.reward = 2.;
        }
        rows[n - 1].next.end = End::Truncated;
        rows[n].next = Step::terminal(n + 1, 0.);
        let mut plan = plan(n);
        plan.weights.fill(0.);
        *plan.weights.last_mut().unwrap() = 1.;
        let mut teacher = |batch: &[Query<'_>]| {
            Ok::<_, ()>(vec![
                ActionEstimate {
                    q: f64::NAN,
                    probability: p,
                    value: m
                };
                batch.len()
            ])
        };
        let samples = plan
            .reanalyze_vtrace_forecasts(&rows, &mut teacher, 1., 0, None, |_| 1.)
            .unwrap();
        let labels = plan
            .reanalyze_vtrace(&rows, &mut teacher, 1., 0, None, |_| 1.)
            .unwrap();
        let want = (0..n).fold(0., |v, _| p * (2. + v));
        assert_eq!(samples[0].target(), m);
        assert_eq!(labels[0].target, m);
        close(labels[0].advantage, want);
    }
}

#[test]
fn inactive_depth_overflow_only_rejects_calibration_and_active_training_targets() {
    let mut rows = [row(0), row(1), row(2), row(3)];
    for (r, value) in rows.iter_mut().zip([f64::MAX, f64::MAX, -f64::MAX, 0.]) {
        r.next.reward = value;
    }
    rows[2].next.end = End::Terminated;
    rows[3].next.end = End::Terminated;
    let mut plan = plan(3);
    let mut teacher = |batch: &[Query<'_>]| {
        Ok::<_, ()>(vec![
            ActionEstimate {
                q: f64::NAN,
                value: 0.,
                probability: 1.
            };
            batch.len()
        ])
    };
    let train = |plan: &ReturnPlan| {
        plan.vtrace(
            &rows,
            1.,
            |_| VTrace::on_policy(0.),
            |_, _| panic!("closed"),
        )
    };
    assert_eq!(train(&plan).unwrap()[0].target, f64::MAX);
    plan.weights = vec![0., 0., 1.];
    assert_eq!(
        train(&plan).unwrap()[0],
        Advantage {
            target: f64::MAX,
            advantage: f64::MAX
        }
    );
    assert!(matches!(
        plan.reanalyze_vtrace_forecasts(&rows, &mut teacher, 1., 0, None, |_| 1.),
        Err(TraceError::Return(Error::NonFinite))
    ));
    plan.weights = vec![0., 1., 0.];
    assert_eq!(train(&plan), Err(Error::NonFinite));
}

#[test]
fn one_option_counts_once_and_its_deadline_uses_the_actual_endpoint() {
    let mut program = Sequences::default();
    program.insert(2, [0, 0, 0]).unwrap();
    let mut options = Options::new(program, 0.5, limit(3)).unwrap();
    let input = Input::new(Discrete::new(1, [0]), 2, 7).with_remaining(limit(2));
    let outcome = options
        .run(input, |s, _| {
            Ok::<_, ()>(Step::new(Discrete::new(s.state + 1, [0]), 2.))
        })
        .unwrap();
    assert_eq!(outcome.next.end, End::Truncated);
    assert_eq!(outcome.next.discount, 0.5);
    let mut rows = [row(0), row(1), row(2)];
    rows[0].next.reward = 4.;
    rows[1].next = Step {
        observation: outcome.next.observation.state,
        reward: outcome.next.reward,
        discount: outcome.next.discount,
        end: outcome.next.end,
    };
    rows[2].next = Step::terminal(4, 1000.);
    let labels = spread(2)
        .vtrace(
            &rows,
            0.5,
            |r| VTrace {
                value: if r.observation == 1 { 6. } else { 2. },
                behavior: 1.,
                target: 0.5,
            },
            |i, &s| {
                assert_eq!((i, s), (1, 3));
                8.
            },
        )
        .unwrap();
    // The two-step option earns 2 + 0.5 * 2, then bootstraps at 0.5².
    assert_eq!(
        labels[1],
        Advantage {
            target: 5.5,
            advantage: -0.5
        }
    );
    assert_eq!(
        labels[0],
        Advantage {
            target: 4.4375,
            advantage: 2.4375
        }
    );
}

#[test]
fn a_second_player_keeps_the_clipped_subnormal_discount_during_an_overflow_retry() {
    let huge = 2f64.powi(1023);
    let m = f64::MAX;
    // The first player's one-step advantage is -1.25 MAX. The only
    // active horizon reaches a smaller state value with a finite residual.
    let rows = [0., 0., huge, 0.]
        .into_iter()
        .enumerate()
        .map(|(i, r)| Transition {
            observation: i,
            action: (),
            info: (),
            next: Step {
                end: if i >= 2 {
                    End::Terminated
                } else {
                    End::Continuing
                },
                discount: if i == 1 { f64::from_bits(3) } else { 1. },
                ..Step::new(i + 1, GeneralSum([0., r]))
            },
        })
        .collect::<Vec<_>>();
    let mut plan = plan(3);
    let predict = |i| ActionEstimate {
        value: GeneralSum([
            match i {
                0 => 0.75 * m,
                1 => -m,
                _ => 0.,
            },
            0.,
        ]),
        q: GeneralSum([f64::NAN; 2]),
        probability: if i == 1 { 0.75 } else { 1. },
    };
    let mut teacher = |batch: &[Query<'_>]| {
        Ok::<Vec<_>, ()>(batch.iter().map(|q| predict(*q.observation)).collect())
    };
    let samples = plan
        .reanalyze_vtrace_forecasts(&rows, &mut teacher, 0.5, 7, None, |_| 1.)
        .unwrap();
    assert_eq!(samples[0].target(), GeneralSum([-m / 2., 0.]));
    let train = |plan: &ReturnPlan| {
        plan.vtrace(
            &rows,
            0.5,
            |r| predict(r.observation).vtrace(1.),
            |_, _| panic!("closed"),
        )
    };
    assert_eq!(train(&plan), Err(Error::NonFinite));
    plan.weights = vec![0., 0., 1.];
    let states = train(&plan).unwrap();
    assert_eq!(states[0].target, GeneralSum([-m / 8., 2f64.powi(-52)]));
    assert_eq!(states[0].advantage.of(1), 2f64.powi(-52));
    assert_eq!(samples[0].values[2], states[0].target);
}

#[test]
fn invalid_current_probabilities_and_missing_predictions_return_no_partial_labels() {
    let mut rows = [row(0), row(1)];
    rows[1].next.end = End::Terminated;
    for plan in [plan(3), spread(3)] {
        assert_eq!(
            plan.vtrace(
                &rows,
                0.,
                |r| predict(r.observation).vtrace(-1.),
                |_, _| panic!("closed")
            ),
            Err(Error::InvalidProbability)
        );
        let mut empty = |_: &[Query<'_>]| Ok::<_, ()>(Vec::<ActionEstimate>::new());
        assert!(matches!(
            plan.reanalyze_vtrace_forecasts(&rows, &mut empty, 1., 7, None, |_| 1.),
            Err(TraceError::Count {
                expected: 2,
                received: 0
            })
        ));
    }
    rows[1].next.discount = -1.;
    let mut teacher =
        |_: &[Query<'_>]| -> Result<Vec<ActionEstimate>, ()> { panic!("invalid terminal edge") };
    assert_eq!(
        spread(2).reanalyze_vtrace(&rows, &mut teacher, 1., 7, Some(limit(1)), |_| 1.),
        Err(TraceError::Return(Error::InvalidDiscount))
    );
}

#[test]
fn a_live_final_step_rounds_once_for_training_and_calibration() {
    let tiny = f64::from_bits(1);
    let mut cut = row(0);
    cut.next = Step {
        reward: tiny,
        discount: tiny,
        end: End::Truncated,
        observation: 1,
    };
    let mut teacher = |batch: &[Query<'_>]| {
        Ok::<Vec<_>, ()>(
            batch
                .iter()
                .map(|q| ActionEstimate {
                    value: if q.action.is_some() { 0. } else { 0.5 },
                    probability: 1.,
                    q: f64::NAN,
                })
                .collect(),
        )
    };
    let plan = spread(3);
    let forecast = plan
        .reanalyze_vtrace_forecasts(&[cut], &mut teacher, 1., 0, None, |_| 1.)
        .unwrap();
    let train = plan
        .reanalyze_vtrace(&[cut], &mut teacher, 1., 0, None, |_| 1.)
        .unwrap();
    assert_eq!(forecast[0].values, [2. * tiny; 3]);
    assert_eq!(forecast[0].target(), train[0].target);
}

#[test]
fn shared_cutoffs_and_mixed_horizons_keep_the_same_live_discount_in_every_forecast() {
    let tiny = f64::from_bits(1);
    let check = |plan: ReturnPlan, rows: &[Transition<usize, ()>], expected| {
        let mut teacher = |batch: &[Query<'_>]| {
            Ok::<_, ()>(vec![
                ActionEstimate {
                    value: 0.,
                    probability: 1.,
                    q: 0.
                };
                batch.len()
            ])
        };
        let td = plan.forecast(rows, 1., |_| 0.).unwrap();
        let edges = plan
            .edges(rows.iter().map(|r| (r.next.backup(1.), 0.)))
            .unwrap();
        let q = plan
            .reanalyze_forecasts(rows, &mut teacher, 1., 0, None, |_| None)
            .unwrap();
        let v = plan
            .reanalyze_vtrace_forecasts(rows, &mut teacher, 1., 0, None, |_| 1.)
            .unwrap();
        for sample in [&td, &edges, &q[0], &v[0]] {
            assert_eq!(sample.bootstrap(), expected);
        }
    };
    let mut rows = [row(0), row(1), row(2)];
    rows[0].next.end = End::Truncated;
    for d in [tiny, 3. * tiny, 0.7, 1.] {
        rows[0].next.discount = d;
        for depth in [3, 13, usize::MAX] {
            check(spread(depth), &rows[..1], d);
        }
    }
    // At equal mass the two live horizons contribute 2/3 of a minimum
    // unit, which survives only if rounded after summing both terms.
    rows[0].next.end = End::Continuing;
    rows[0].next.discount = tiny;
    rows[2].next = Step::terminal(3, 0.);
    check(spread(3), &rows, tiny);
}
