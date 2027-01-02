//! The packed scan must agree with each independent stream, including cuts inside a batch.

use arbolearn::rl::{
    End, Step, Transition,
    returns::{Trace, off_policy_returns},
};
use arbolearn_device::{Error, TraceBatch, TraceColumns};
type Row = Transition<usize, usize>;

#[path = "returns/scale.rs"]
mod scale;
#[path = "returns/stream.rs"]
mod stream;
use stream::{boot, check_lane, estimate, timeline};

#[test]
fn trace_batch_preserves_each_lane_and_uses_the_actual_last_observation() {
    for (steps, lanes) in [(1, 5), (128, 1), (12, 7), (20, 65), (32, 1024)] {
        let rows = timeline(steps * lanes);
        let batch = TraceBatch::new(&rows, lanes, estimate, boot).unwrap();
        assert_eq!(batch.shape(), (steps, lanes));
        #[cfg(feature = "cuda")]
        let mut gpu = batch.cuda(0);
        for (gamma, lambda) in [(1., 1.), (0., 0.5), (0.95, 0.), (0.97, 0.83)] {
            let out = batch.run(gamma, lambda).unwrap();
            let compensated = batch.run_compensated(gamma, lambda).unwrap();
            for lane in 0..lanes {
                let stream = rows
                    .iter()
                    .skip(lane)
                    .step_by(lanes)
                    .copied()
                    .collect::<Vec<_>>();
                check_lane(
                    &stream,
                    gamma,
                    lambda,
                    estimate,
                    boot,
                    out.iter().skip(lane).step_by(lanes).copied(),
                    compensated.iter().skip(lane).step_by(lanes).copied(),
                );
            }
            #[cfg(feature = "cuda")]
            {
                let actual = gpu.run(gamma, lambda).unwrap();
                let checked = gpu.run_compensated(gamma, lambda).unwrap();
                assert_eq!(checked.len(), compensated.len());
                for (&a, &b) in checked.iter().zip(&compensated) {
                    assert!((a - b).abs() < 1e-14);
                }
                assert_eq!(actual.len(), out.len());
                for (a, b) in actual.iter().zip(out) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn trace_errors_report_flat_indices_and_respect_closed_edges() {
    let mut rows = timeline(6);
    let prepare = |rows: &[Row], lanes| {
        TraceBatch::new(rows, lanes, |_| Trace::retrace(1., 0., 0.5, 0.), |_, _| 0.)
    };
    for n in [0, 4, 7] {
        assert_eq!(prepare(&rows, n).err(), Some(Error::Dimensions));
    }
    assert_eq!(prepare(&[], 1).err(), Some(Error::Dimensions));
    assert_eq!(prepare(&rows, 2).err(), Some(Error::Transition { row: 2 }));
    rows[0].next.discount = 0.;
    assert_eq!(prepare(&rows, 2).err(), Some(Error::Transition { row: 3 }));
    rows[2].next.reward = f64::INFINITY;
    assert_eq!(prepare(&rows, 6).err(), Some(Error::Transition { row: 2 }));
    rows[2].next.reward = f64::MAX;
    assert_eq!(
        TraceBatch::new(&rows, 6, |_| panic!(), |_, _| f64::NAN).err(),
        Some(Error::Transition { row: 1 })
    );
    let batch = TraceBatch::new(&rows, 6, |_| panic!(), |_, _| f64::MAX).unwrap();
    assert_eq!(batch.run(1., 1.), Err(Error::Numerical { row: 2 }));
    for (gamma, lambda) in [(1., -1.), (1.1, 0.), (0.5, f64::NAN)] {
        assert_eq!(batch.run(gamma, lambda), Err(Error::Config));
    }
}

#[test]
fn columns_have_one_fewer_next_action_per_lane_and_keep_time_limits() {
    let r = [1., 2., 3., 4., 5., 6.];
    let d = [1., 1., 0., 1., 0.5, 1.];
    let v = [1., 2., f64::NAN, 4., 5., 6.];
    let q = [2., f64::NAN, f64::NAN, 1.];
    let pi = [0.5, 0., f64::NAN, 0.75];
    let mu = [0.25, 1., f64::NAN, 0.75];
    let batch = |b| TraceBatch::from_columns(2, &r, &d, &v, &q, &pi, b);
    for (behavior, expected) in [
        (None, [2.5, 4., 3., 16.25, 7.5, 12.]),
        (Some(mu.as_slice()), [3., 4., 3., 19., 7.5, 12.]),
    ] {
        let packed = batch(behavior).unwrap();
        assert_eq!(packed.run(1., 1.).unwrap(), expected);
        assert_eq!(packed.run(1., 0.).unwrap(), [2., 4., 3., 8., 7.5, 12.]);
        #[cfg(feature = "cuda")]
        assert_eq!(packed.into_cuda(0).run(1., 1.).unwrap(), expected);
    }
    assert_eq!(batch(Some(&mu[..3])).err(), Some(Error::Dimensions));
    assert_eq!(
        TraceBatch::from_columns(2, &r, &d, &v, &v, &pi, None).err(),
        Some(Error::Dimensions)
    );
    assert_eq!(
        TraceBatch::from_columns(2, &r[..2], &d[..2], &v[..2], &[], &[], None)
            .unwrap()
            .run(1., 1.)
            .unwrap(),
        [2., 4.]
    );
}

#[test]
fn discount_that_rounds_to_zero_cuts_before_the_correction() {
    let batch = TraceBatch::from_columns(
        1,
        &[1., 2.],
        &[f64::from_bits(1), 0.],
        &[f64::MAX, 0.],
        &[-f64::MAX],
        &[1.],
        None,
    )
    .unwrap();
    assert_eq!(batch.run(0.5, 1.).unwrap(), [1., 2.]);
    #[cfg(feature = "cuda")]
    assert_eq!(batch.into_cuda(0).run(0.5, 1.).unwrap(), [1., 2.]);
}

#[test]
fn borrowed_columns_match_streams_and_diagnose_the_first_live_error() {
    for (steps, lanes) in [
        (1, 23),
        (5, 1),
        (9, 2),
        (15, 4),
        (8, 7),
        (127, 8),
        (17, 128),
    ] {
        let n = steps * lanes;
        let m = n - lanes;
        let make = |l: usize, k: usize| {
            (0..l)
                .map(|i| ((i * k) % 17) as f64 / 16.)
                .collect::<Vec<_>>()
        };
        let r = make(n, 13);
        let d = make(n, 7);
        let v = make(n, 3);
        let q = make(m, 5);
        let pi = make(m, 11);
        let mut mu = make(m, 2);
        for p in &mut mu {
            *p = p.max(f64::from_bits(1));
        }
        for q in [q.as_slice(), &v[..m]] {
            for behavior in [None, Some(mu.as_slice())] {
                let columns = TraceColumns {
                    lanes,
                    rewards: &r,
                    discounts: &d,
                    values: &v,
                    q,
                    target: &pi,
                    behavior,
                };
                let packed = columns.prepare().unwrap();
                let (gamma, lambda) = (0.97, 0.85);
                let actual = columns.run(gamma, lambda).unwrap();
                let mut reusable = vec![f64::NAN; n];
                assert_eq!(
                    columns.write_into(gamma, lambda, &mut reusable[..n - 1]),
                    Err(Error::Dimensions)
                );
                assert!(reusable.iter().all(|x| x.is_nan()));
                columns.write_into(gamma, lambda, &mut reusable).unwrap();
                assert_eq!(actual, reusable);
                assert_eq!(packed.run(gamma, lambda).unwrap(), actual);
                let compensated = packed.run_compensated(gamma, lambda).unwrap();
                for b in 0..lanes {
                    let stream = (b..n)
                        .step_by(lanes)
                        .map(|i| Row {
                            observation: i,
                            action: 0,
                            info: (),
                            next: Step {
                                reward: r[i],
                                discount: d[i],
                                observation: i,
                                end: End::Continuing,
                            },
                        })
                        .collect::<Vec<_>>();
                    check_lane(
                        &stream,
                        gamma,
                        lambda,
                        |next| {
                            let i = next.observation - lanes;
                            if let Some(p) = behavior {
                                Trace::retrace(v[i], q[i], pi[i], p[i])
                            } else {
                                Trace::tree_backup(v[i], q[i], pi[i])
                            }
                        },
                        |_, &i| v[i],
                        actual.iter().skip(b).step_by(lanes).copied(),
                        compensated.iter().skip(b).step_by(lanes).copied(),
                    );
                }
            }
        }
    }
    let input = TraceColumns {
        lanes: 1,
        rewards: &[1., 2., 3., 4.],
        discounts: &[0., 1., 1., 1.],
        values: &[f64::NAN, 2., 4., 8.],
        q: &[f64::NAN, f64::INFINITY, 2.],
        target: &[f64::NAN, 0., 1.],
        behavior: Some(&[0., 0.25, 0.5]),
    };
    assert_eq!(input.run(1., 1.).unwrap(), [1., 4., 17., 12.]);
    let bad = TraceColumns {
        behavior: Some(&[0., 0., 0.]),
        ..input
    };
    assert_eq!(bad.run(1., 1.), Err(Error::Transition { row: 1 }));
    assert_eq!(bad.prepare().err(), Some(Error::Transition { row: 1 }));
    let overflow = TraceColumns {
        lanes: 1,
        rewards: &[1., 2.],
        discounts: &[f64::from_bits(1), 0.],
        values: &[f64::MAX, 0.],
        q: &[-f64::MAX],
        target: &[1.],
        behavior: None,
    };
    assert_eq!(overflow.run(0.5, 1.).unwrap(), [1., 2.]);
    // The difference overflows in isolation, but its discounted contribution is eight times the spacing above one.
    let expected = [1. + 8. * f64::EPSILON, 2.];
    assert_eq!(overflow.run(1., 1.).unwrap(), expected);
    let batch = overflow.prepare().unwrap();
    assert_eq!(batch.run(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    assert_eq!(batch.cuda(0).run(1., 1.).unwrap(), expected);
}

#[test]
fn reusable_scan_accepts_unaligned_subslices_and_checks_lengths_before_writes() {
    for lanes in [1, 3, 4, 7, 8, 15, 16, 17, 32, 127, 128, 255] {
        let n = lanes * 7;
        let m = n - lanes;
        let rewards: Vec<_> = (0..n).map(|i| (i % 13) as f64 - 7.).collect();
        let batch = TraceBatch::from_columns(
            lanes,
            &rewards,
            &vec![0.5; n],
            &vec![2.; n],
            &vec![1.; m],
            &vec![0.25; m],
            Some(&vec![0.5; m]),
        )
        .unwrap();
        let mut buffer = vec![-111.; n + 2];
        for size in [0, n - 1, n + 1] {
            assert_eq!(
                batch.write_into(1., 1., &mut buffer[..size]),
                Err(Error::Dimensions)
            );
        }
        assert_eq!(
            batch.write_into(0., f64::NAN, &mut buffer[1..=n]),
            Err(Error::Config)
        );
        assert!(buffer.iter().all(|&x| x == -111.));
        for gamma in [0.75, 0., 1.] {
            let mut expected = rewards.clone();
            for i in (0..n).rev() {
                let next = if i < m {
                    2. + 0.25 * (expected[i + lanes] - 1.)
                } else {
                    2.
                };
                expected[i] += gamma * 0.5 * next;
            }
            batch.write_into(gamma, 0.5, &mut buffer[1..=n]).unwrap();
            assert_eq!(buffer[1..=n], expected);
            assert_eq!((buffer[0], buffer[n + 1]), (-111., -111.));
        }
    }
}

#[test]
fn reusable_scan_reports_numerical_errors_and_can_retry() {
    let rewards = [0., f64::MAX, 1., f64::MAX];
    let batch =
        TraceBatch::from_columns(4, &rewards, &[1.; 4], &[f64::MAX; 4], &[], &[], None).unwrap();
    let mut result = [f64::NAN; 4];
    assert_eq!(
        batch.write_into(1., 0., &mut result),
        Err(Error::Numerical { row: 1 })
    );
    batch.write_into(0., 1., &mut result).unwrap();
    assert_eq!(result, rewards);
}

#[test]
fn each_player_retains_the_same_fraction_of_an_equal_baseline() {
    use arbolearn::utility::GeneralSum;
    let lambda = f64::from_bits(1_f64.to_bits() - 1);
    let rows = [
        Transition {
            observation: 0,
            action: 0,
            info: (),
            next: Step::new(1, GeneralSum([0., 0.])),
        },
        Transition {
            observation: 1,
            action: 1,
            info: (),
            next: Step::terminal(2, GeneralSum([0., 0.])),
        },
    ];
    for q in [0., 1., -1.] {
        let out = off_policy_returns(
            &rows,
            1.,
            lambda,
            |_| Trace::tree_backup(GeneralSum([1e16, 0.]), GeneralSum([1e16, q]), 1.),
            |_, _| panic!(),
        )
        .unwrap();
        assert_eq!(out[0], GeneralSum([(1. - lambda) * 1e16, -lambda * q]));
    }
}

#[test]
fn the_entering_reward_and_discount_can_keep_an_overflowing_correction_finite() {
    let m = f64::MAX;
    let batch = TraceBatch::from_columns(
        3,
        &[0., -m, 0., 0., 0., 0.],
        &[0.25, 1., 0.25, 0., 0., 0.],
        &[m, m, -m, 0., 0., 0.],
        &[-m, -m, m],
        &[0.25, 1., 1.],
        None,
    )
    .unwrap();
    let expected = [0.3125, 1., -0.5, 0., 0., 0.];
    let check = |values: Vec<f64>| {
        for (actual, v) in values.into_iter().zip(expected) {
            assert!((actual / m - v).abs() < 1e-15);
        }
    };
    check(batch.run(1., 1.).unwrap());
    #[cfg(feature = "cuda")]
    check(batch.cuda(0).run(1., 1.).unwrap());
}

#[test]
fn prepare_and_run_decode_cells_directly_even_at_episode_boundaries() {
    use std::cell::Cell;
    let cells = |data: [f32; 6]| data.map(Cell::new);
    let r = cells([0., 1., 2., 3., 4., 5.]);
    let discount = cells([1., 1., 0., 1., 1., 1.]);
    let next = cells([0., 2., 0., 0., 0., 4.]);
    let q = [2., 1., 0., -1.].map(Cell::new);
    let pi = [0.25, 0., 1., 1.].map(Cell::new);
    let mu = [0.5, 0.5, 0.5, 0.5].map(Cell::new);
    let columns = || TraceColumns {
        lanes: 2,
        rewards: &r,
        discounts: &discount,
        values: &next,
        q: &q,
        target: &pi,
        behavior: Some(&mu),
    };
    let read = |x: &Cell<f32>| f64::from(x.get());
    let packed = columns().prepare_with(read).unwrap();
    let expected = vec![0., 3., 2., 13., 4., 9.];
    assert_eq!(columns().run_with(1., 1., read).unwrap(), expected);
    assert_eq!(packed.run(1., 1.).unwrap(), expected);
    next[2].set(f32::NAN);
    mu[2].set(f32::NAN);
    q[1].set(f32::NAN);
    assert_eq!(columns().run_with(1., 1., read).unwrap(), expected);
    pi[1].set(1.);
    assert!(matches!(
        columns().prepare_with(read),
        Err(Error::Transition { row: 1 })
    ));
    assert_eq!(packed.run(1., 1.).unwrap(), expected);
}

#[test]
fn retrace_preserves_small_values_when_a_large_successor_prediction_is_accurate() {
    // At `Q = 2^54`, rounding `V - Q` with `V = 1` loses the unit contribution. A shortcut for equality alone still loses it when the sampled return is `Q + 4`, the next representable value.
    let high = 2_f64.powi(54);
    for lanes in [1, 3, 4, 8, 17, 65] {
        let repeated = |a, b| [vec![a; lanes], vec![b; lanes]].concat();
        let discounts = repeated(1., 0.);
        for (v, q, g, expected) in [
            (1., high, high, 1.),
            (1., high, high + 4., 5.),
            (-1., -high, -high - 4., -5.),
            (high, high, 1., 1.),
        ] {
            let values = repeated(v, 0.);
            let rewards = repeated(0., g);
            let action = vec![q; lanes];
            let weights = vec![0.5; lanes];
            let columns = TraceColumns {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                values: &values,
                q: &action,
                target: &weights,
                behavior: Some(&weights),
            };
            let batch = columns.prepare().unwrap();
            let reference = repeated(expected, g);
            assert_eq!(batch.run_compensated(1., 1.).unwrap(), reference);
            assert_eq!(columns.run(1., 1.).unwrap(), reference);
            assert_eq!(batch.run(1., 1.).unwrap(), reference);
            #[cfg(feature = "cuda")]
            assert_eq!(batch.cuda(0).run(1., 1.).unwrap(), reference);
        }
    }
}

#[test]
fn shared_and_separate_predictions_agree_after_reward_cancellation() {
    let high = 2_f64.powi(54);
    // The uniform path becomes eligible on a large, constant plane.
    for (t, lanes) in [(2, 1), (2, 7), (2, 16), (64, 65)] {
        let n = lanes * t;
        for (v, q, reward, discount, weight, tail, answer) in [
            (high, high, -high, 1., 0.1, high, 0.),
            (high, high, -high, 1., 0.1, high + 4., 0.4),
            // Even if the positive entering discount times the trace weight rounds to zero, the correction must be exactly zero when `G == Q`.
            (0., high, 0., f64::from_bits(1), 0.5, high, 0.),
        ] {
            let mut r = vec![reward; n];
            let mut d = vec![discount; n];
            r[n - lanes..].fill(tail);
            d[n - lanes..].fill(0.);
            let values = vec![v; n];
            let actions = vec![q; n - lanes];
            let target = vec![weight; n - lanes];
            let columns = TraceColumns {
                lanes,
                rewards: &r,
                discounts: &d,
                values: &values,
                q: &actions,
                target: &target,
                behavior: None,
            };
            let batch = columns.prepare().unwrap();
            let penultimate = |ys: Vec<f64>| ys[n - 2 * lanes..n - lanes].to_vec();
            let expected = vec![answer; lanes];
            assert_eq!(
                penultimate(batch.run_compensated(1., 1.).unwrap()),
                expected
            );
            assert_eq!(penultimate(columns.run(1., 1.).unwrap()), expected);
            assert_eq!(penultimate(batch.run(1., 1.).unwrap()), expected);
            if v == q {
                let shared = TraceColumns {
                    q: &values[..n - lanes],
                    ..columns
                };
                assert_eq!(penultimate(shared.run(1., 1.).unwrap()), expected);
            }
            #[cfg(feature = "cuda")]
            assert_eq!(penultimate(batch.cuda(0).run(1., 1.).unwrap()), expected);
        }
    }
}
