use super::*;
use crate::rl::{End, Step, returns::lambda_returns};
use crate::utility::GeneralSum;

type Row = Transition<usize, usize, f64>;

fn row(i: usize) -> Row {
    Row {
        observation: i,
        action: i % 3,
        info: (),
        next: Step::new(i + 1, 0.25 * i as f64 - 1.),
    }
}

#[test]
fn tree_backup_expands_a_single_branch_of_a_probability_tree() {
    let rows: Vec<_> = (0..12).map(row).collect();
    let pi = [0.25, 0.125, 0.625];
    let estimates = |s: usize| [s as f64, -0.5, 2.5];
    let expected = |s| {
        estimates(s)
            .into_iter()
            .zip(pi)
            .map(|(q, p)| p * q)
            .sum::<f64>()
    };
    for gamma in [0., 0.5, 0.99, 1.] {
        for lambda in [0., 0.2, 1.] {
            let result = off_policy_returns(
                &rows,
                gamma,
                lambda,
                |r| {
                    Trace::tree_backup(
                        expected(r.observation),
                        estimates(r.observation)[r.action],
                        pi[r.action],
                    )
                },
                |_, &s| expected(s),
            )
            .unwrap();
            // Independent enumeration. Keep sibling estimates and split the chosen branch between its estimate and a deeper sample.
            let mut deep = expected(rows.len());
            for (r, &actual) in rows.iter().zip(&result).rev() {
                let s = r.next.observation;
                let mut q = estimates(s);
                if let Some(next) = rows.get(s) {
                    q[next.action] = lambda * deep + (1. - lambda) * q[next.action];
                }
                deep = r.next.reward + gamma * pi.iter().zip(q).map(|(p, x)| p * x).sum::<f64>();
                assert!((actual - deep).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn retrace_matches_the_sum_of_weighted_td_errors_across_resets() {
    let mut rows: Vec<_> = (0..17).map(row).collect();
    rows[4].next.end = End::Truncated;
    rows[8].next.end = End::Terminated;
    rows[12].next.discount = 0.;
    rows[14].next.discount = 0.4;
    let (pi, mu) = ([0.1, 0.7, 0.2], [0.5, 0.2, 0.3]);
    let q = |r: &Row| r.action as f64 - r.observation as f64;
    let v = |s: usize| s as f64 + 1.;
    for gamma in [0., 0.87, 1.] {
        for lambda in [0., 0.73, 1.] {
            let mut cuts = Vec::new();
            let out = off_policy_returns(
                &rows,
                gamma,
                lambda,
                |r| {
                    assert!(![0, 5, 9, 13].contains(&r.observation));
                    Trace::retrace(v(r.observation), q(r), pi[r.action], mu[r.action])
                },
                |i, &s| {
                    cuts.push(i);
                    v(s)
                },
            )
            .unwrap();
            assert_eq!(cuts, if gamma == 0. { vec![] } else { vec![16, 4] });
            for (i, actual) in out.into_iter().enumerate() {
                let mut expected = q(&rows[i]);
                let mut weight = 1.;
                for (j, r) in rows.iter().enumerate().skip(i) {
                    if j > i {
                        weight *= lambda * (pi[r.action] / mu[r.action]).min(1.);
                    }
                    let d = gamma * r.next.continuation();
                    expected += weight * (r.next.reward + d * v(r.next.observation) - q(r));
                    weight *= d;
                    if r.next.end.done() {
                        break;
                    }
                }
                assert!((actual - expected).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn an_on_policy_trace_recovers_lambda_and_composes_in_player_coordinates() {
    let rows: Vec<_> = (0..6).map(row).collect();
    for weight in [0., 0.5, 1.] {
        let targets = lambda_returns(&rows, 0.85, weight, |&s| s as f64).unwrap();
        let actual = off_policy_returns(
            &rows,
            0.85,
            weight,
            |r| {
                let v = r.observation as f64;
                Trace::retrace(v, v, 0.125, 0.125)
            },
            |_, &s| s as f64,
        )
        .unwrap();
        for (a, b) in targets.into_iter().zip(actual) {
            assert!((a - b).abs() < 1e-12);
        }
    }
    let trace = Lambda::new(0.5).unwrap();
    let edge = Backup {
        reward: GeneralSum([2., -1.]),
        discount: 0.5,
    };
    let decision = Trace::tree_backup(GeneralSum([1., 2.]), GeneralSum([4., 0.]), 0.25);
    let path = decision.edge(edge, trace).unwrap().then(Backup {
        reward: GeneralSum([12., -8.]),
        discount: 0.,
    });
    assert_eq!(
        path,
        Backup {
            reward: GeneralSum([3., -0.5]),
            discount: 0.
        }
    );
}

#[test]
fn invalid_traces_fail_only_when_used() {
    let one = Lambda::new(1.).unwrap();
    let check = |pi, mu| Trace::retrace(1., 2., pi, mu).coefficient(one);
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(check(bad, 0.5), Err(Error::InvalidProbability));
        assert_eq!(check(0.5, bad), Err(Error::InvalidProbability));
    }
    assert_eq!(check(1., 0.), Err(Error::InvalidProbability));
    assert_eq!(check(1., f64::from_bits(1)), Ok(1.));
    let bad = Trace::tree_backup(0.5, f64::NAN, 0.1);
    assert_eq!(bad.edge(Backup::identity(), one), Err(Error::NonFinite));
    let step = Backup {
        reward: 1.,
        discount: 0.,
    };
    assert_eq!(bad.edge(step, one), Ok(step));
    assert_eq!(
        bad.edge(
            Backup {
                discount: 2.,
                ..step
            },
            one
        ),
        Err(Error::InvalidDiscount)
    );
    let skipped = Trace::tree_backup(0.5, f64::NAN, 0.);
    assert_eq!(skipped.edge(Backup::identity(), one).unwrap().reward, 0.5);
    let invalid = Trace::tree_backup(f64::INFINITY, 0., 1.);
    assert_eq!(invalid.edge(Backup::identity(), one), Err(Error::NonFinite));
    let empty: [Row; 0] = [];
    assert_eq!(
        off_policy_returns(&empty, 1., 1., |_| panic!(), |_, _| panic!()),
        Ok(vec![])
    );
}

#[test]
fn zero_lambda_validates_explicit_traces_and_uses_only_their_values() {
    let mut rows = [row(0), row(1)];
    rows[1].next = Step::terminal(2, 8.);
    let returns = |trace| {
        off_policy_returns(
            &rows,
            0.5,
            0.,
            |r| {
                assert_eq!(r.observation, 1);
                trace
            },
            |_, _| panic!("no cut"),
        )
    };
    let value = ActionEstimate::bootstrap(6.).tree_backup();
    let valid = Trace::retrace(6., f64::NAN, 1., 0.5);
    assert_eq!(returns(value), Ok(vec![2., 8.]));
    assert_eq!(returns(valid), returns(value));
    for bad in [
        Trace::retrace(6., 1., 1., 0.),
        Trace::tree_backup(6., 1., f64::NAN),
    ] {
        assert_eq!(returns(bad), Err(Error::InvalidProbability));
    }
}

#[test]
fn centered_edges_match_shifted_continuations_including_an_unused_q() {
    let edge = Backup {
        reward: 1.,
        discount: 0.5,
    };
    let baseline = 2.;
    for trace in [
        Trace::tree_backup(6., 4., 0.5),
        Trace::retrace(6., 4., 0.25, 0.5),
    ] {
        for lambda in [0., 0.5, 1.] {
            let decay = Lambda::new(lambda).unwrap();
            let branch = trace.edge(edge, decay).unwrap();
            let relative = trace.advantage_edge(edge, decay, baseline).unwrap();
            for value in [-8., 0., 1., 6., 16.] {
                assert_eq!(relative.apply(value - 6.), branch.apply(value) - baseline);
            }
        }
    }
    let one = Lambda::new(1.).unwrap();
    assert_eq!(
        Trace::tree_backup(6., f64::NAN, 0.)
            .advantage_edge(edge, one, 2.)
            .unwrap(),
        Backup {
            reward: 2.,
            discount: 0.
        }
    );
    let dead = Backup {
        reward: 1.,
        discount: 0.,
    };
    let invalid = Trace::retrace(f64::NAN, 0., 0., 0.);
    assert_eq!(
        invalid.advantage_edge(dead, one, 1.).unwrap(),
        Backup {
            reward: 0.,
            discount: 0.
        }
    );
    assert_eq!(
        invalid.advantage_edge(dead, one, f64::NAN),
        Err(Error::NonFinite)
    );
    let narrow = Backup {
        reward: 0.,
        discount: 0.25,
    };
    let overflow = Trace::tree_backup(f64::MAX, -f64::MAX, 0.25);
    let shifted = overflow.advantage_edge(narrow, one, 0.);
    // The difference in a transformed branch can overflow, but the discount makes its contribution finite.
    let got = shifted.unwrap().reward / f64::MAX;
    assert!((got - 0.375).abs() < 1e-15);
}

#[test]
fn centering_can_remove_an_overflowing_absolute_intercept() {
    use crate::rl::returns::VTrace;

    for v in [f64::MAX, -f64::MAX] {
        let step = Backup {
            reward: v,
            discount: 1.,
        };
        let trace = Trace::retrace(v, v, 0.25, 0.5);
        let state = VTrace::on_policy(v).advantage_edge(step, 1., v).unwrap();
        for lambda in [0., 0.5, 1.] {
            let decay = Lambda::new(lambda).unwrap();
            // V equals Q, so the action correction vanishes. The absolute intercept has magnitude at least 1.5 times MAX.
            assert_eq!(trace.edge(step, decay), Err(Error::NonFinite));
            let centered = trace.advantage_edge(step, decay, v).unwrap();
            assert_eq!(centered.reward, state.reward);
            assert_eq!(centered.reward, v);
            assert_eq!(centered.discount, 0.5 * lambda);
            assert_eq!(trace.advantage_edge(step, decay, 0.), Err(Error::NonFinite));
        }
    }
}

#[test]
fn overflow_and_cancellation_are_repaired_per_coordinate() {
    let (m, tiny, small) = (f64::MAX, f64::from_bits(1), f64::EPSILON / 4.);
    let step = Backup {
        reward: GeneralSum([m, tiny, m, small, 3.]),
        discount: 0.5,
    };
    let baseline = GeneralSum([m, m, -m, 0., 0.]);
    let trace = Trace::tree_backup(
        GeneralSum([m, m, -m, 2., 2.]),
        GeneralSum([-m, -m, m, 6., 0.]),
        0.5,
    );
    let decay = Lambda::new(1.).unwrap();
    let edge = trace.advantage_edge(step, decay, baseline).unwrap();
    // Both tiny and small survive cancellation. The last player has
    // neither cancellation nor overflow.
    assert_eq!(edge.reward, GeneralSum([m, tiny, m, small, 4.5]));
    assert_eq!(edge.discount, 0.25);
}

#[test]
fn centered_rewards_keep_low_bits_from_both_rounded_differences() {
    let s = 2f64.powi(54);
    let decay = Lambda::new(1.).unwrap();
    for sign in [-1., 1.] {
        for (r, q, expected) in [
            (1., 3. * s, 1.),      // TD rounded s + 1 to s.
            (1., 3. * s - 8., 5.), // The rounded result is nonzero.
            (-1.5 * s, 1., -0.5),  // V - Q rounded s - 1 to s.
        ] {
            let step = Backup {
                reward: sign * r,
                discount: 1.,
            };
            let v = sign * s;
            for t in [
                Trace::tree_backup(v, sign * q, 0.5),
                Trace::retrace(v, sign * q, 0.25, 0.5),
            ] {
                let centered = t.advantage_edge(step, decay, 0.).unwrap();
                assert_eq!(centered.reward, sign * expected);
                let target = t.backup(step, decay, Continuation::new(v)).unwrap();
                assert_eq!(centered.reward, target.value());
            }
        }
    }
}

#[test]
fn two_half_subnormal_terms_contribute_one_unit_to_the_advantage() {
    let tiny = f64::from_bits(1);
    let trace = Trace::retrace(tiny, 0., 0.5, 0.5);
    let step = Backup {
        reward: 0.,
        discount: 0.5,
    };
    let edge = trace
        .advantage_edge(step, Lambda::new(1.).unwrap(), 0.)
        .unwrap();
    assert_eq!(edge.reward, tiny);
}

#[test]
fn action_advantages_correct_a_bellman_baseline_only_on_live_successors() {
    use crate::rl::mdp::{Branch, Mdp};
    use crate::root::Rule;

    let first = Branch {
        discount: 0.5,
        ..Branch::new(1., 1, 2.)
    };
    let model = Mdp::new(
        0,
        vec![
            vec![vec![first], vec![]],
            vec![
                vec![Branch::new(0.5, 2, 5.), Branch::new(0.5, 2, -3.)],
                vec![Branch::new(1., 2, 3.)],
            ],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let gamma = 0.5;
    let policy = [[1., 0.], [0.5, 0.5], [0., 0.]];
    let values = model.evaluate_mixture(&policy, gamma, 2).unwrap();
    let plan = model.lookahead(gamma, 2, Rule::Visits, None).unwrap();
    assert_eq!(values, [2.5, 2., 0.]);
    assert_eq!(plan.source.at(0).unwrap().values, [(0, values[0])]);
    let q = model.action_value(1, 0, gamma, &values).unwrap();
    assert_eq!(q, 1.);

    let enter = |end| Row {
        observation: 0,
        action: 0,
        info: (),
        next: Step {
            observation: first.next,
            reward: first.reward,
            discount: first.discount,
            end,
        },
    };
    let payoff = Row {
        observation: 1,
        action: 0,
        info: (),
        next: Step {
            end: End::Terminated,
            ..Step::new(2, 5.)
        },
    };
    let rows = [
        enter(End::Truncated),
        enter(End::Continuing),
        payoff,
        enter(End::Continuing),
    ];
    for (trace, weight) in [
        (Trace::tree_backup(values[1], q, 0.5), 0.5),
        (Trace::retrace(values[1], q, 0.5, 1.), 0.5),
        (Trace::retrace(values[1], q, 0.5, 0.25), 1.),
    ] {
        for lambda in [0., 0.5, 1.] {
            let decay = Lambda::new(lambda).unwrap();
            let targets = off_policy_returns(
                &rows,
                gamma,
                lambda,
                |r| {
                    assert_eq!(r.observation, 1);
                    trace
                },
                |_, &next| values[next],
            )
            .unwrap();
            // The time limit and final window bootstrap before reset. The observed payoff differs from Q by four on the one linked pair.
            assert_eq!(targets, [2.5, 2.5 + lambda * weight, 5., 2.5]);
            let mut advantage = 0.;
            for (i, row) in rows.iter().enumerate().rev() {
                let successor = match row.next.end {
                    End::Terminated => Trace::retrace(f64::NAN, f64::NAN, 0., 0.),
                    End::Continuing if i + 1 < rows.len() => trace,
                    _ => ActionEstimate::bootstrap(values[row.next.observation]).tree_backup(),
                };
                let base = values[row.observation];
                let edge = successor
                    .advantage_edge(row.next.backup(gamma), decay, base)
                    .unwrap();
                advantage = edge.apply(advantage);
                assert_eq!(base + advantage, targets[i]);
            }
        }
    }
}

#[test]
fn a_shared_prediction_is_a_per_player_property() {
    let s = 2f64.powi(160);
    let c = 0.5 + f64::EPSILON;
    let x = s * (c - 1.);
    let v = s * c;
    let lambda = Lambda::new(1.).unwrap();
    // (1-c)*v + c*x is exactly zero. Applying the general branch
    // expansion instead can erase the reward, or the previous low word.
    for q in [0., 1.] {
        for reward in [1., s] {
            let t = Trace::tree_backup(GeneralSum([v, 0.]), GeneralSum([v, q]), c);
            let step = Backup {
                reward: GeneralSum([reward, 0.]),
                discount: 1.,
            };
            let out = t
                .backup(step, lambda, Continuation::new(GeneralSum([x, 0.])))
                .unwrap();
            assert_eq!(out.value(), GeneralSum([reward, -q * c]));
            let earlier = Backup {
                reward: GeneralSum([-reward, 0.]),
                discount: 1.,
            };
            assert_eq!(out.prepend(earlier).value(), GeneralSum([0., -q * c]));
        }
    }
}

#[test]
fn keep_the_low_word_of_an_oversized_branch_until_the_tail_is_added() {
    let m = f64::MAX;
    let k = 2f64.powi(1023);
    let ulp = 2f64.powi(971);
    let lambda = Lambda::new(1.).unwrap();
    for sign in [-1., 1.] {
        let trace = Trace::tree_backup(sign * k, -sign * ulp * 0.5, 1.);
        let step = Backup {
            reward: sign * (k - ulp),
            discount: 1.,
        };
        // The intercept alone rounds to infinity. Its sum with -MAX
        // has one unambiguous bit and is still representable.
        let tail = Continuation::new(-sign * m);
        let out = trace.backup(step, lambda, tail).unwrap();
        assert_eq!(out.value(), sign * 0.5 * ulp);
    }
}
