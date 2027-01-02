use super::*;
use crate::rl::{End, Step, returns::gae};
use crate::utility::GeneralSum;

type Row = Transition<usize, usize, f64, f64>;

fn path() -> Vec<Row> {
    let mut rows = (0..7)
        .map(|i| Row {
            observation: i,
            action: i + 8,
            info: 0.5,
            next: Step::new(i + 1, 3. - i as f64),
        })
        .collect::<Vec<_>>();
    rows[0].next.discount = 0.5;
    rows[1].next.end = End::Truncated;
    rows[1].next.observation = 31;
    rows[3].next.end = End::Terminated;
    rows[4].next.discount = 0.;
    rows[5].info = f64::from_bits(1);
    rows
}

fn value(i: usize) -> f64 {
    i as f64 / 3.
}
fn prediction(i: usize) -> ActionEstimate {
    ActionEstimate {
        value: value(i),
        q: f64::NAN,
        probability: match i {
            2 => 0.,
            4 => 1.,
            _ => 0.125,
        },
    }
}

#[test]
fn state_targets_expand_the_current_branch_even_at_a_terminal() {
    let rows = path();
    for gamma in [0., 0.9, 1.] {
        for lambda in [0., 0.3, 1.] {
            let targets = vtrace(
                &rows,
                gamma,
                lambda,
                |r| prediction(r.observation).vtrace(r.info),
                |_, i| value(*i),
            )
            .unwrap();
            for (i, item) in targets.iter().enumerate() {
                let mut expected = 0.;
                let mut product = 1.;
                for r in &rows[i..] {
                    let d = gamma * r.next.continuation();
                    let pi = prediction(r.observation).probability;
                    let ratio = (pi / r.info).min(1.);
                    expected += product
                        * ratio
                        * (r.next.reward + d * value(r.next.observation) - value(r.observation));
                    if r.next.end.done() {
                        break;
                    }
                    product *= ratio * d * lambda;
                }
                assert!((item.advantage - expected).abs() < 1e-12);
                assert!((item.target - value(i) - expected).abs() < 1e-12);
            }
            assert_eq!(targets[2].advantage, 0.);
            assert_eq!(targets[3].target, 0.75);
        }
    }
}

#[test]
fn frozen_queries_keep_current_actions_seeds_and_final_observations() {
    let rows = path();
    let expected = vtrace(
        &rows,
        0.5,
        0.75,
        |r| prediction(r.observation).vtrace(r.info),
        |_, i| value(*i),
    )
    .unwrap();
    for limit in [None, NonZeroUsize::new(1), NonZeroUsize::new(3)] {
        let mut seen = vec![];
        let mut evaluator = |queries: &[ActionQuery<'_, usize, usize>]| {
            assert!(!queries.is_empty() && limit.is_none_or(|k| queries.len() <= k.get()));
            Ok::<_, ()>(
                queries
                    .iter()
                    .map(|q| {
                        seen.push((*q.observation, q.action.copied(), q.seed));
                        prediction(*q.observation)
                    })
                    .collect(),
            )
        };
        let config = TraceConfig {
            batch_limit: limit,
            gamma: 0.5,
            lambda: 0.75,
            seed: u64::MAX,
        };
        assert_eq!(
            reanalyze_vtrace(&rows, &mut evaluator, config, |&p| p).unwrap(),
            expected
        );
        assert_eq!(seen.len(), 9);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(
                seen[i],
                (i, Some(row.action), u64::MAX.wrapping_add(i as u64))
            );
        }
        assert_eq!(&seen[7..], &[(31, None, 7), (7, None, 12)]);
    }
    let mut none = |_: &[ActionQuery<'_, usize, usize>]| Ok::<_, ()>(vec![]);
    assert!(matches!(
        reanalyze_vtrace(&rows, &mut none, TraceConfig::default(), |&x| x),
        Err(TraceError::Count { .. })
    ));
}

#[test]
fn cuts_and_invalid_estimates_are_explicit() {
    let mut rows = path();
    rows.truncate(1);
    let run = |pi, mu| {
        vtrace(
            &rows,
            1.,
            1.,
            |_| VTrace {
                value: 2.,
                target: pi,
                behavior: mu,
            },
            |_, _| f64::NAN,
        )
    };
    assert_eq!(run(0., 1.).unwrap()[0].target, 2.);
    assert_eq!(run(1., 1.), Err(Error::NonFinite));
    for (p, m) in [(0.1, 0.), (1.1, 1.), (0., f64::NAN), (-0.1, 0.1)] {
        assert_eq!(run(p, m), Err(Error::InvalidProbability));
    }
    let current = VTrace {
        value: GeneralSum([f64::MAX, -f64::MAX]),
        target: 0.25,
        behavior: 0.5,
    };
    let edge = current
        .edge(Backup {
            reward: GeneralSum([-f64::MAX, f64::MAX]),
            discount: 0.5,
        })
        .unwrap();
    assert_eq!(edge.apply(GeneralSum([4., -2.])), GeneralSum([1., -0.5]));
}

#[test]
fn a_unit_ratio_reads_each_baseline_once() {
    let rows = path();
    let mut seen = Vec::new();
    let result = vtrace(
        &rows,
        0.9,
        0.7,
        |r| {
            seen.push(r.action);
            VTrace {
                value: r.info,
                target: r.info,
                behavior: r.info,
            }
        },
        |_, i| value(*i),
    )
    .unwrap();
    assert_eq!(
        seen,
        rows.iter().rev().map(|r| r.action).collect::<Vec<_>>()
    );
    assert_eq!(
        result,
        gae(&rows, 0.9, 0.7, |&x| x, |_, i| value(*i)).unwrap()
    );
}

#[test]
fn small_advantages_survive_a_common_baseline_and_time_limits() {
    let rows = [1., 1., -1.].map(|r| Row {
        observation: 0,
        action: 0,
        info: 1e16,
        next: Step::new(1, r),
    });
    let mut rows = rows;
    rows[1].next.end = End::Truncated;
    let labels = gae(&rows, 1., 0.5, |&v| v, |_, _| 1e16).unwrap();
    assert_eq!(
        labels.iter().map(|a| a.advantage).collect::<Vec<_>>(),
        [1.5, 1., -1.]
    );
    let clipped = vtrace(
        &rows,
        1.,
        0.5,
        |r| VTrace {
            value: r.info,
            target: 0.25,
            behavior: 0.5,
        },
        |_, _| 1e16,
    )
    .unwrap();
    assert_eq!(
        clipped.iter().map(|a| a.advantage).collect::<Vec<_>>(),
        [0.625, 0.5, -0.5]
    );
}

#[test]
fn large_advantages_do_not_hide_a_small_return_on_the_previous_step() {
    let rows = [
        Row {
            observation: 0,
            action: 0,
            info: 0.,
            next: Step::new(1, 0.),
        },
        Row {
            observation: 1,
            action: 0,
            info: 1e16,
            next: Step::terminal(2, 1.),
        },
    ];
    let result = gae(&rows, 0.5, 1., |&x| x, |_, _| panic!("terminal")).unwrap();
    assert_eq!(
        result[0],
        Advantage {
            target: 0.5,
            advantage: 0.5
        }
    );
}

#[test]
fn a_centered_trace_is_a_path_of_ordinary_backups() {
    let edge = Backup {
        reward: 1.,
        discount: 0.5,
    };
    let shift = VTrace {
        value: 5.,
        target: 0.25,
        behavior: 0.5,
    }
    .advantage_edge(edge, 0.5, 8.)
    .unwrap();
    assert_eq!(
        shift,
        Backup {
            reward: -1.,
            discount: 0.125
        }
    );
    let tail = VTrace::on_policy(8.)
        .advantage_edge(
            Backup {
                reward: 12.,
                discount: 0.,
            },
            1.,
            f64::NAN,
        )
        .unwrap();
    let path = Lambda::new(0.5).unwrap().edge(shift, 0.).then(tail);
    assert_eq!(
        path,
        Backup {
            reward: -0.75,
            discount: 0.
        }
    );
    let extreme = VTrace {
        value: f64::MAX,
        target: 0.125,
        behavior: 0.5,
    };
    let closing = Backup {
        reward: -f64::MAX,
        discount: 0.,
    };
    let corrected = extreme.advantage_edge(closing, 1., f64::NAN).unwrap();
    assert!((corrected.reward / f64::MAX + 0.5).abs() < 1e-15);
    assert_eq!(
        extreme.advantage_edge(edge, 1., f64::NAN),
        Err(Error::NonFinite)
    );
}

#[test]
fn keep_opposing_small_terms_when_a_large_reward_cancels_a_bootstrap() {
    // Only the second player has large predictions. In that coordinate delta_1 = -4. With gamma and lambda one half, delta_0 = -0.5 and the continuation contributes -1 before clipping.
    let m = 2f64.powi(54);
    let mut timeout = Step::new(9, GeneralSum([-2., -4.]));
    timeout.end = End::Truncated;
    let rows = [
        Transition {
            observation: 0,
            action: 0,
            info: (GeneralSum([2., 0.5]), 0.25, 0.5),
            next: Step::new(1, GeneralSum([1., -m])),
        },
        Transition {
            observation: 1,
            action: 1,
            info: (GeneralSum([4., 2. * m]), 0.75, 0.25),
            next: timeout,
        },
        Transition {
            observation: 2,
            action: 2,
            info: (GeneralSum([6., m]), 0.25, 0.5),
            next: Step::terminal(9, GeneralSum([2., -m])),
        },
    ];
    let bootstrap = |i, &s: &i32| {
        assert_eq!((i, s), (1, 9));
        GeneralSum([2., 4. * m])
    };
    let label = |g, a| Advantage {
        target: GeneralSum(g),
        advantage: GeneralSum(a),
    };
    let off = vtrace(
        &rows,
        0.5,
        0.5,
        |r| VTrace {
            value: r.info.0,
            target: r.info.1,
            behavior: r.info.2,
        },
        bootstrap,
    )
    .unwrap();
    let on = gae(&rows, 0.5, 0.5, |x| x.0, bootstrap).unwrap();
    let middle = label([-1., 2. * m - 4.], [-5., -4.]);
    assert_eq!(
        off,
        [
            label([1.875, -0.25], [-0.125, -0.75]),
            middle,
            label([4., 0.], [-2., -m])
        ]
    );
    assert_eq!(
        on,
        [
            label([1.75, -1.], [-0.25, -1.5]),
            middle,
            label([2., -m], [-4., -2. * m])
        ]
    );
}

#[test]
fn rounded_intermediate_labels_must_not_hide_a_later_unit_reward() {
    // At t=1 even correctly rounded labels (M, 2M) cannot tell whether the final payoff was zero or one.
    let m = 2f64.powi(54);
    for (gamma, lambda, scale) in [(1., 1., 1.), (0.5, 1., 0.5), (1., 0.5, 0.5)] {
        let rows = [
            Transition {
                observation: 0,
                action: 0,
                info: 0.,
                next: Step::new(1, -(gamma * (2. * lambda - 1.)) * m),
            },
            Transition {
                observation: 1,
                action: 0,
                info: -m,
                next: Step::new(2, m),
            },
            Transition {
                observation: 2,
                action: 0,
                info: 0.,
                next: Step::terminal(3, 1.),
            },
        ];
        let labels = gae(&rows, gamma, lambda, |&v| v, |_, _| f64::NAN).unwrap();
        assert_eq!(
            labels[1],
            Advantage {
                target: m,
                advantage: 2. * m
            }
        );
        let small = scale * scale;
        let expected = [small, m, 1.];
        let reference = |&i: &usize| rows[i].info;
        let values = crate::rl::returns::lambda_returns(&rows, gamma, lambda, reference).unwrap();
        assert_eq!(values, expected);
        for ratio in [None, Some(0.75)] {
            let result = crate::rl::returns::off_policy_returns(
                &rows,
                gamma,
                lambda,
                |r| {
                    let v = r.info;
                    if let Some(mu) = ratio {
                        crate::rl::returns::Trace::retrace(v, v, 1., mu)
                    } else {
                        crate::rl::returns::Trace::tree_backup(v, v, 1.)
                    }
                },
                |_, _| f64::NAN,
            )
            .unwrap();
            assert_eq!(result, expected);
        }
        assert_eq!(
            labels[0],
            Advantage {
                target: small,
                advantage: small
            }
        );
    }
}

#[test]
fn a_finite_advantage_can_round_back_from_overflow_without_clipping() {
    use crate::utility::ZeroSum;

    let m = 2_f64.powi(1023);
    let state = VTrace::on_policy(ZeroSum(-0.49999999999999994 * m));
    let step = Backup {
        reward: ZeroSum(m),
        discount: 0.5,
    };
    // Rounding the difference before adding the discounted child puts the sum exactly at overflow. Its low word brings it below the tie.
    let child = ZeroSum(0.9999999999999998 * m);
    assert_eq!(
        state.advantage_edge(step, 1., child).unwrap().reward,
        ZeroSum(f64::MAX)
    );
    assert_eq!(
        state.advantage_edge(step, 1., ZeroSum(m)),
        Err(Error::NonFinite)
    );
}

#[test]
fn clip_each_coordinate_when_the_uncorrected_difference_overflows() {
    let r = 2f64.powi(1023);
    let weight = 2f64.powi(-60);
    let expected = 2f64.powi(964);
    let state = VTrace {
        value: GeneralSum([-r, r, r]),
        target: weight,
        behavior: 1.,
    };
    let step = Backup {
        reward: GeneralSum([r, -r, 1.]),
        discount: 1.,
    };
    let next = GeneralSum([0., 0., r]);
    let wanted = GeneralSum([expected, -expected, weight]);
    assert_eq!(state.advantage_edge(step, 1., next).unwrap().reward, wanted);
    let rows = [Transition {
        observation: 0,
        action: 0,
        info: (),
        next: Step::new(1, step.reward),
    }];
    assert_eq!(
        vtrace(&rows, 1., 1., |_| state, |_, _| next).unwrap()[0].advantage,
        wanted
    );
}
