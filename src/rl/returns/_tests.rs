use super::*;
use crate::rl::{Replay, Step};
use crate::utility::{GeneralSum, ZeroSum};

type Row = Transition<usize, usize, f64, usize>;

fn row(i: usize, end: End) -> Row {
    Row {
        observation: i,
        action: i + 7,
        info: i * 9,
        next: Step {
            observation: i + 1,
            reward: i as f64 - 3.0,
            discount: [0.4, 1.0, 0.9, 0.5][i % 4],
            end,
        },
    }
}

#[test]
fn streaming_targets_match_explicit_discount_products_across_episodes_and_cuts() {
    let mut rows = (0..15).map(|i| row(i, End::Continuing)).collect::<Vec<_>>();
    rows[2].next.end = End::Terminated;
    rows[7].next.end = End::Truncated;
    rows[9].next.discount = 0.0;
    rows[10].next.end = End::Terminated;
    for gamma in [0.0, 0.8, 1.0] {
        for horizon in 1..=18 {
            let mut replay = Replay::new(NonZeroUsize::new(rows.len()).unwrap());
            let mut queue = NStep::new(NonZeroUsize::new(horizon).unwrap(), gamma).unwrap();
            for sample in &rows {
                replay.extend(queue.push(*sample).unwrap());
                assert!(queue.pending() < horizon);
                if sample.next.end.done() {
                    assert_eq!(queue.pending(), 0);
                }
            }
            let pending = queue.pending();
            replay.extend(queue.finish().unwrap());
            assert_eq!(queue.pending(), 0);
            assert!(queue.finish().unwrap().is_empty());
            assert_eq!(replay.len(), rows.len());
            for (i, actual) in replay.iter().enumerate() {
                let mut target = 0.0;
                let mut weight = 1.0;
                let mut last = i;
                for (j, item) in rows.iter().enumerate().skip(i).take(horizon) {
                    if j != i {
                        weight *= gamma;
                    }
                    target += weight * item.next.reward;
                    weight *= item.next.continuation();
                    last = j;
                    if item.next.end.done() {
                        break;
                    }
                }
                assert_eq!(
                    (actual.observation, actual.action, actual.info),
                    (i, i + 7, i * 9)
                );
                assert!((actual.next.reward - target).abs() < 1e-12);
                assert!((actual.next.discount - weight).abs() < 1e-12);
                assert_eq!(actual.next.observation, last + 1);
                let expected_end = if i >= rows.len() - pending {
                    End::Truncated
                } else {
                    rows[last].next.end
                };
                assert_eq!(actual.next.end, expected_end);
            }
        }
    }
}

#[test]
fn lambda_returns_only_read_critic_values_that_can_change_the_answer() {
    let rows = [
        row(0, End::Continuing),
        row(1, End::Truncated),
        row(2, End::Terminated),
        row(3, End::Continuing),
    ];
    let mut calls = Vec::new();
    let mc = lambda_returns(&rows, 0.5, 1.0, |&i| {
        calls.push(i);
        20.0 + i as f64
    })
    .unwrap();
    assert_eq!(calls, [4, 2]);
    // The truncated row bootstraps at observation 2. Its successor in the slice starts another episode.
    assert!((mc[0] - (-3.0 + 0.2 * 9.0)).abs() < 1e-12);
    assert_eq!(mc[1..], [9.0, -1.0, 6.0]);
    let td = lambda_returns(&rows, 0.5, 0.0, |&i| 20.0 + i as f64).unwrap();
    assert!((td[0] - 1.2).abs() < 1e-12);
    let mixed = lambda_returns(&rows, 0.5, 0.6, |&i| 20.0 + i as f64).unwrap();
    assert!((mixed[0] - (0.4 * td[0] + 0.6 * mc[0])).abs() < 1e-12);
    let immediate = lambda_returns(&rows, 0.0, 0.6, |_| panic!("unneeded critic")).unwrap();
    assert_eq!(immediate, [-3.0, -2.0, -1.0, 0.0]);
}

#[test]
fn rewards_keep_player_coordinates_when_turns_change() {
    let a = Transition {
        observation: 0,
        action: 1,
        info: (),
        next: Step::new(1, GeneralSum([2.0, 1.0, -1.0])),
    };
    let b = Transition {
        observation: 1,
        action: 2,
        info: (),
        next: Step::terminal(2, GeneralSum([0.0, 6.0, 3.0])),
    };
    let targets = lambda_returns(&[a, b], 0.5, 1.0, |_| panic!()).unwrap();
    assert_eq!(targets[0], GeneralSum([2.0, 4.0, 0.5]));
    let single = Transition {
        observation: 0,
        action: 1,
        info: (),
        next: Step::new(1, ZeroSum(0.0)),
    };
    assert_eq!(
        lambda_returns(&[single], 1.0, 0.5, |_| ZeroSum(-1.0)).unwrap(),
        [ZeroSum(-1.0)]
    );
}

#[test]
fn invalid_parameters_and_overflow_leave_no_partial_flush() {
    let mut sample = row(0, End::Continuing);
    assert!(NStep::<(), ()>::new(NonZeroUsize::MIN, -1.0).is_err());
    assert_eq!(
        lambda_returns(&[sample], 1.0, 1.1, |_| 0.0),
        Err(Error::InvalidLambda)
    );
    assert_eq!(
        lambda_returns(&[sample], 1.0, 0.5, |_| f64::NAN),
        Err(Error::NonFinite)
    );
    let mut stream = NStep::new(NonZeroUsize::new(3).unwrap(), 1.0).unwrap();
    sample.next.reward = f64::MAX;
    sample.next.discount = 1.0;
    stream.push(sample).unwrap();
    sample.next.end = End::Terminated;
    assert_eq!(stream.push(sample), Err(Error::NonFinite));
    assert_eq!(stream.pending(), 1);
    sample.next.discount = f64::NAN;
    assert_eq!(stream.push(sample), Err(Error::InvalidDiscount));
    assert_eq!(stream.pending(), 1);
    stream.clear();
    assert_eq!(stream.pending(), 0);
}

#[test]
fn advantages_match_discounted_td_residuals_without_crossing_boundaries() {
    let mut rows: Vec<_> = (0..11).map(|i| row(i, End::Continuing)).collect();
    rows[2].next.end = End::Truncated;
    rows[3].next.end = End::Terminated;
    rows[6].next.discount = 0.0;
    rows[8].next.end = End::Terminated;
    // A cut's value differs from what the next reset will produce.
    rows[2].next.observation = 100;
    for gamma in [0.0, 0.8, 1.0] {
        for lambda in [0.0, 0.5, 1.0] {
            let estimate = |i: &usize| *i as f64 / 3.0;
            let mut calls = Vec::new();
            let results = gae(&rows, gamma, lambda, estimate, |index, obs| {
                calls.push(index);
                *obs as f64
            })
            .unwrap();
            assert_eq!(calls, if gamma == 0.0 { vec![] } else { vec![10, 2] });
            for (i, a) in results.iter().enumerate() {
                let mut expected = 0.0;
                let mut weight = 1.0;
                for (j, t) in rows.iter().enumerate().skip(i) {
                    let next = if t.next.end.done() || j + 1 == rows.len() {
                        t.next.observation as f64
                    } else {
                        estimate(&rows[j + 1].info)
                    };
                    let d = gamma * t.next.continuation();
                    expected += weight * (t.next.reward + d * next - estimate(&t.info));
                    if t.next.end.done() {
                        break;
                    }
                    weight *= d * lambda;
                }
                assert!((a.advantage - expected).abs() < 1e-11);
                assert!((a.target - a.advantage - estimate(&rows[i].info)).abs() < 1e-11);
            }
        }
    }
    assert_eq!(
        gae(&rows, 0.8, 1.0, |_| f64::NAN, |_, _| 0.0),
        Err(Error::NonFinite)
    );
    assert_eq!(
        gae(&rows, 0.8, 1.0, |_| 0.0, |_, _| f64::NAN),
        Err(Error::NonFinite)
    );
}

#[test]
fn streaming_continuations_reach_replay_in_order_even_after_cancellation() {
    let m = 2f64.powi(54);
    for end in [End::Continuing, End::Terminated, End::Truncated] {
        for horizon in [3, 4] {
            let mut output = vec![row(9, End::Terminated)];
            let mut queue = NStep::new(NonZeroUsize::new(horizon).unwrap(), 1.).unwrap();
            for (i, reward) in [-m, m, 1.].into_iter().enumerate() {
                let mut sample = row(i, if i == 2 { end } else { End::Continuing });
                sample.next.reward = reward;
                sample.next.discount = 1.;
                let before = output.len();
                let emitted = queue.push_into(sample, &mut output).unwrap();
                assert_eq!(output.len(), before + emitted);
            }
            let pending = queue.pending();
            assert_eq!(queue.finish_into(&mut output).unwrap(), pending);
            assert_eq!(output[0], row(9, End::Terminated));
            assert_eq!(output.len(), 4);
            for (i, sample) in output[1..].iter().enumerate() {
                assert_eq!(sample.observation, i);
                assert_eq!(sample.next.observation, 3);
                assert_eq!(sample.next.reward, [1., m, 1.][i]);
                assert_eq!(
                    sample.next.discount,
                    if end == End::Terminated { 0. } else { 1. }
                );
            }
        }
    }
}

#[test]
fn overflow_does_not_append_partial_targets_or_consume_pending_rows() {
    let mut queue = NStep::new(NonZeroUsize::new(3).unwrap(), 1.).unwrap();
    let mut out = vec![row(8, End::Continuing)];
    let mut sample = row(1, End::Continuing);
    sample.next.reward = f64::MAX;
    assert_eq!(queue.push_into(sample, &mut out), Ok(0));
    assert_eq!(queue.push_into(sample, &mut out), Ok(0));
    assert_eq!(queue.finish_into(&mut out), Err(Error::NonFinite));
    sample.next.reward = 0.;
    assert_eq!(queue.push_into(sample, &mut out), Err(Error::NonFinite));
    assert_eq!(out, [row(8, End::Continuing)]);
    assert_eq!(queue.pending(), 2);
    sample.next.reward = -f64::MAX;
    assert_eq!(queue.push_into(sample, &mut out), Ok(1));
    assert_eq!(out[1].next.reward, f64::MAX);
}

fn rolling<const N: usize>(
    rewards: [f64; N],
    last_discount: f64,
) -> (NStep<usize, usize, f64, usize>, Vec<Row>) {
    let mut queue = NStep::new(NonZeroUsize::new(N).unwrap(), 1.).unwrap();
    let mut out = Vec::new();
    for (i, reward) in rewards.into_iter().enumerate() {
        let mut sample = row(i, End::Continuing);
        sample.next.reward = reward;
        sample.next.discount = if i + 1 == N { last_discount } else { 1. };
        queue.push_into(sample, &mut out).unwrap();
    }
    (queue, out)
}

#[test]
fn a_rolling_start_can_fit_before_all_its_pending_tails_do() {
    let m = f64::MAX;
    let (mut queue, mut out) = rolling([-m, m, m], 1.);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].next, Step::new(3, m));
    // A cut would request the overflowing two-step suffix. A later
    // transition can still bring every remaining start back into range.
    assert_eq!(queue.finish_into(&mut out), Err(Error::NonFinite));
    assert_eq!((out.len(), queue.pending()), (1, 2));
    let mut last = row(3, End::Terminated);
    last.next.reward = -m;
    assert_eq!(queue.push_into(last, &mut out), Ok(3));
    assert_eq!(
        out.iter().map(|r| r.next.reward).collect::<Vec<_>>(),
        [m, m, 0., -m]
    );
}

#[test]
fn restoring_an_oversized_suffix_preserves_tiny_discounts_and_other_players() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    for (d, gamma) in [(0., 1.), (2f64.powi(-600), 1.), (0.5, 0.5)] {
        let mut queue = NStep::new(NonZeroUsize::new(4).unwrap(), gamma).unwrap();
        let mut out = Vec::new();
        let rewards = [[0., tiny], [0., 0.], [m, 0.], [m, 0.]];
        for (i, reward) in rewards.into_iter().enumerate() {
            let mut next = Step::new(i + 1, GeneralSum(reward));
            next.discount = if i < 2 { d } else { 1. };
            let sample = Transition {
                observation: i,
                action: (),
                info: (),
                next,
            };
            queue.push_into(sample, &mut out).unwrap();
        }
        let step = gamma * d;
        let expected = m * step * ((1. + gamma) * step);
        assert_eq!(out[0].next.reward, GeneralSum([expected, tiny]));
        assert_eq!(out[0].next.discount, step * step * gamma);
    }
}

#[test]
fn a_zero_discount_can_leave_an_irrecoverable_pending_start() {
    let m = f64::MAX;
    let (mut queue, mut out) = rolling([-m, m, m], 0.);
    let saved = queue.pending_rows().copied().collect::<Vec<_>>();
    assert_eq!((out.len(), out[0].next.reward), (1, m));
    // The last discount blocks any cancellation from a later reward.
    for end in [End::Continuing, End::Terminated, End::Truncated] {
        let mut next = row(3, end);
        next.next.reward = -m;
        assert_eq!(queue.push_into(next, &mut out), Err(Error::NonFinite));
        assert!(queue.pending_rows().eq(&saved));
        assert_eq!(out.len(), 1);
    }
    queue.clear();
    assert_eq!(queue.finish_into(&mut out), Ok(0));
}

#[test]
fn a_scaled_rolling_backup_keeps_the_low_word_through_cancellation() {
    let m = f64::MAX;
    let (_, out) = rolling([-m, -m, 1., m, m], 1.);
    assert_eq!(out[0].next, Step::new(5, 1.));

    // After halving the overflowing suffix, restoring the units and
    // applying the incoming half discount should cancel exactly.
    let tiny = f64::from_bits(1);
    let path =
        [(-m, 0.5), (2. * tiny, 1.), (m, 1.)].map(|(reward, discount)| Backup { reward, discount });
    assert_eq!(Continuation::recover_root(m, path.into_iter()), Ok(tiny));
}

#[test]
fn the_last_rounding_before_overflow_requires_exact_prefix_weights() {
    let m = f64::MAX;
    let (_, out) = rolling([-1., 2f64.powi(970), -m, m, m], 1.);
    assert_eq!(out[0].next.reward, m);

    let tiny = f64::from_bits(1);
    let path = [-m, -m, tiny, m].map(|reward| Backup {
        reward,
        discount: 1.,
    });
    assert_eq!(Continuation::recover_root(m, path.into_iter()), Ok(tiny));

    // The prefix d*d would round, changing the residual by a factor of four.
    let d = 0.1;
    let h = d * m;
    let path =
        [(0., d), (-h, d), (-m, 1.), (m, 1.)].map(|(reward, discount)| Backup { reward, discount });
    assert_eq!(
        Continuation::recover_root(m, path.into_iter()),
        Ok(d * m.mul_add(d, -h))
    );
}

#[test]
fn lambda_and_retrace_keep_a_canceling_first_step_at_a_live_cut() {
    let m = 2f64.powi(54);
    let mut first = row(0, End::Continuing);
    first.next.reward = -m;
    first.next.discount = 1.;
    let mut last = row(1, End::Terminated);
    last.next.reward = m;
    let rows = [first, last];
    let trace = Trace::retrace(m, m, 0.5, 0.5);
    for w in [0., 2f64.powi(-54), 0.3, 1.] {
        let lambda = Lambda::new(w).unwrap();
        let step = first.next.backup(1.);
        let branch = trace.edge(step, lambda).unwrap();
        assert_eq!(branch, lambda.edge(step, m));
        assert_eq!(branch.apply(m), 0.);
        for path in [&rows[..1], &rows[..]] {
            let expected = lambda_returns(path, 1., w, |_| m).unwrap();
            let actual = off_policy_returns(path, 1., w, |_| trace, |_, _| m).unwrap();
            assert_eq!(expected[0], branch.apply(m));
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn td_matches_the_unit_ratio_branch_before_discounting_each_coordinate() {
    for discount in [f64::from_bits(1), f64::MIN_POSITIVE, 0.25, 1.] {
        let estimate = GeneralSum([f64::MAX, -f64::MAX]);
        let incoming = Backup {
            reward: GeneralSum([0., 0.]),
            discount,
        };
        for w in [0., 0.5, 1. - f64::EPSILON, 1.] {
            let lambda = Lambda::new(w).unwrap();
            let td = lambda.edge(incoming, estimate);
            let branch = Trace::retrace(estimate, estimate, 0.5, 0.5)
                .edge(incoming, lambda)
                .unwrap();
            assert_eq!(td, branch);
            let residual = (1. - w) * f64::MAX;
            assert_eq!(
                td.reward,
                GeneralSum([discount * residual, -discount * residual])
            );
            assert_eq!(td.discount, discount * w);
        }
    }
}

#[test]
fn invalid_rewards_and_task_discounts_are_rejected_before_bootstrapping() {
    for (reward, discount, expected) in [
        (f64::NAN, 0., Error::NonFinite),
        (f64::NAN, -1., Error::InvalidDiscount),
        (f64::INFINITY, 1., Error::NonFinite),
    ] {
        for end in [End::Continuing, End::Terminated, End::Truncated] {
            let mut bad = row(0, end);
            bad.next.discount = discount;
            bad.next.reward = reward;
            for gamma in [0., 1.] {
                let result = lambda_returns(&[bad], gamma, 0.5, |_| panic!("invalid row"));
                assert_eq!(result, Err(expected));
            }
        }
    }
}
