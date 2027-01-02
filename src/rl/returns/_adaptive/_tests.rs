use super::*;
mod _extreme;
mod _teacher;
mod _vtrace;
use crate::{
    rl::{
        End, Step,
        returns::{Trace, VTrace, lambda_returns, off_policy_returns, vtrace},
    },
    utility::{GeneralSum, ZeroSum},
};

fn limit(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn plan(depth: usize) -> ReturnPlan {
    ReturnFit::<f64>::new(limit(depth)).freeze()
}

fn leaves<R: Utility>(plan: &ReturnPlan, values: impl IntoIterator<Item = R>) -> Forecast<R> {
    plan.edges(values.into_iter().map(|value| (Backup::identity(), value)))
        .unwrap()
}

fn row(i: usize) -> Transition<usize, (), f64, ()> {
    Transition {
        observation: i,
        action: (),
        info: (),
        next: Step::new(i + 1, i as f64 - 2.),
    }
}

#[test]
fn distinct_live_leaves_only_and_no_reads_after_a_boundary() {
    let plan = plan(7);
    let mut rows: Vec<_> = (0..10).map(row).collect();
    let mut calls = Vec::new();
    let sample = plan
        .forecast(&rows, 0.5, |&o| {
            calls.push(o);
            o as f64
        })
        .unwrap();
    assert_eq!(calls, [1, 2, 4, 7]);
    assert_eq!(sample.target(), -1.5);
    for (n, value) in sample.estimates() {
        let reference = lambda_returns(&rows[..n], 0.5, 1., |&o| o as f64).unwrap();
        assert_eq!(value, reference[0]);
    }
    rows[2].next.end = End::Truncated;
    rows[3].next.reward = f64::NAN;
    calls.clear();
    let sample = plan
        .forecast(&rows, 0.5, |&o| {
            calls.push(o);
            o as f64
        })
        .unwrap();
    assert_eq!(calls, [1, 2, 3]);
    assert_eq!(sample.values, [-1.5, -2., -2.125, -2.125]);
    let at_cut = plan.forecast(&rows[..3], 0.5, |&o| o as f64).unwrap();
    assert_eq!(at_cut.values, sample.values);
    rows[2].next.end = End::Terminated;
    calls.clear();
    let terminal = plan
        .forecast(&rows, 0.5, |&o| {
            calls.push(o);
            o as f64
        })
        .unwrap();
    assert_eq!(calls, [1, 2]);
    assert_eq!(terminal.values, [-1.5, -2., -2.5, -2.5]);
    rows[2].next.end = End::Continuing;
    rows[2].next.discount = 0.;
    assert_eq!(
        terminal.values,
        plan.forecast(&rows, 0.5, |&o| o as f64).unwrap().values
    );
    let closed = plan.forecast(&rows, 0., |_| panic!()).unwrap();
    assert_eq!(closed.target(), -2.);
    assert_eq!(closed.bootstrap(), 0.);
}

#[test]
fn independent_references_prevent_selection_from_chasing_the_sampled_tail() {
    let mut fit = ReturnFit::new(limit(2));
    let before = fit.freeze();
    assert_eq!(fit.count(), 0);
    // The two-step sample and reference are independent fair signs. Using the sample itself as truth would select the noisier long horizon.
    for x in [-1., 1.] {
        for reference in [-1., 1.] {
            fit.observe(leaves(&before, [0., x]), reference).unwrap();
        }
    }
    assert_eq!(fit.count(), 4);
    assert_eq!(fit.freeze(), before);
    let mut other = ReturnFit::new(limit(2));
    let saved = leaves(&before, [0., 1.]);
    other.observe(saved.clone(), 1.).unwrap();
    assert_eq!(saved.target(), 0.);
    assert_eq!(leaves(&before, [0., 1.]).target(), 0.);
    assert_eq!(leaves(&other.freeze(), [0., 1.]).target(), 1.);
}

#[test]
fn covariance_can_prefer_a_pair_over_the_best_single_horizon() {
    let mut fit = ReturnFit::new(limit(3));
    let cold = fit.freeze();
    for x in [2., -2.] {
        fit.observe(leaves(&cold, [x, 1., -x]), 0.).unwrap();
    }
    assert_eq!(fit.scale(), 2.);
    assert_eq!(fit.scaled_bias(), [0., 0.5, 0.]);
    assert_eq!(
        fit.scaled_covariance(),
        [[1., 0., -1.], [0.; 3], [-1., 0., 1.]]
    );
    let plan = fit.freeze();
    assert_eq!(plan.n_step(), limit(2));
    assert!(leaves(&plan, [2., 1., -2.]).target().abs() < 1e-12);
    assert!(leaves(&plan, [-2., 1., 2.]).target().abs() < 1e-12);
}

#[test]
fn invalid_inputs_do_not_change_the_fit() {
    let mut fit = ReturnFit::new(limit(3));
    let plan = fit.freeze();
    fit.observe(leaves(&plan, [1., 2., 3.]), 1.).unwrap();
    let saved = fit.clone();
    let wrong = leaves(&self::plan(4), [1., 2., 3., 4.]);
    assert_eq!(fit.observe(wrong, 1.), Err(Error::HorizonMismatch));
    assert_eq!(
        fit.observe(leaves(&plan, [1.]), f64::NAN),
        Err(Error::NonFinite)
    );
    assert_eq!(fit, saved);
    assert_eq!(plan.edges::<f64>([]).unwrap_err(), Error::EmptyPath);
    let mut first = row(0);
    first.next.end = End::Terminated;
    first.next.discount = -1.;
    assert_eq!(
        plan.forecast(&[first], 0., |_| panic!()).unwrap_err(),
        Error::InvalidDiscount
    );
    assert_eq!(
        plan.forecast(&[row(0)], 1., |_| f64::NAN).unwrap_err(),
        Error::NonFinite
    );
    assert_eq!(
        plan.forecast(&[row(0)], f64::NAN, |_| panic!())
            .unwrap_err(),
        Error::InvalidDiscount
    );
}

#[test]
fn adaptive_mixture_is_a_depth_dependent_lambda_schedule() {
    let mut plan = plan(7);
    plan.weights = vec![0.25, 0., 0.5, 0.25];
    let rows: Vec<_> = (0..9).map(row).collect();
    let gamma = 0.7;
    let estimate = |&i: &usize| i as f64 * 2.5;
    for stop in 1..=7 {
        let path = &rows[..stop];
        let sample = plan.forecast(path, gamma, estimate).unwrap();
        let mut expected = estimate(&path[stop - 1].next.observation);
        for (i, row) in path.iter().enumerate().rev() {
            let edge = row.next.backup(gamma);
            expected = plan
                .lambda(limit(i + 1))
                .edge(edge, estimate(&row.next.observation))
                .apply(expected);
        }
        assert!((sample.target() - expected).abs() < 1e-12);
        let shifted = plan
            .forecast(path, gamma, |obs| estimate(obs) + 1.)
            .unwrap();
        assert!((shifted.target() - expected - sample.bootstrap()).abs() < 1e-12);
    }
    assert_eq!(plan.lambda(limit(1)).weight(), 0.75);
    assert_eq!(plan.lambda(limit(3)).weight(), 1.);
    assert_eq!(plan.lambda(limit(7)).weight(), 0.);
    assert_eq!(plan.lambda(limit(8)).weight(), 0.);
}

#[test]
fn corrected_edges_agree_with_existing_state_and_action_traces() {
    let plan = plan(5);
    let mut rows: Vec<_> = (0..5).map(row).collect();
    rows[4].next = Step::terminal(5, 0.5);
    let gamma = 0.5;
    let value = |&o: &usize| 2. - o as f64;
    let q = |i: usize| 3. * i as f64;
    let full = Lambda::new(1.).unwrap();
    for retrace in [true, false] {
        let trace = |i| {
            if retrace {
                Trace::retrace(value(&i), q(i), 0.25, 0.5)
            } else {
                Trace::tree_backup(value(&i), q(i), 0.25)
            }
        };
        let sample = plan
            .edges(rows.iter().map(|row| {
                let i = row.next.observation;
                (trace(i).edge(row.next.backup(gamma), full).unwrap(), q(i))
            }))
            .unwrap();
        for (n, estimate) in sample.estimates() {
            let expected = off_policy_returns(
                &rows[..n],
                gamma,
                1.,
                |row| trace(row.observation),
                |_, obs| value(obs),
            )
            .unwrap();
            assert_eq!(estimate, expected[0]);
        }
    }
    for target in [0.25, 1.] {
        let trace = |i| VTrace {
            value: value(&i),
            behavior: 0.5,
            target,
        };
        let sample = plan
            .edges(rows.iter().map(|row| {
                let mut edge = trace(row.observation).edge(row.next.backup(1.)).unwrap();
                edge.discount *= gamma;
                (edge, value(&row.next.observation))
            }))
            .unwrap();
        for (n, estimate) in sample.estimates() {
            let expected = vtrace(
                &rows[..n],
                gamma,
                1.,
                |row| trace(row.observation),
                |_, obs| value(obs),
            )
            .unwrap();
            assert_eq!(estimate, expected[0].target);
        }
    }
}

#[test]
fn fixed_player_coordinates_share_weights_and_keep_zero_sum_constraints() {
    let mut fit = ReturnFit::new(limit(2));
    let first = GeneralSum([1., 3.]);
    let second = GeneralSum([-1., -3.]);
    let sample = leaves(&fit.freeze(), [first, second]);
    fit.observe(sample, GeneralSum::zero()).unwrap();
    let learned = fit.freeze();
    assert_eq!(learned.weights, [0.5, 0.5]);
    assert_eq!(
        leaves(&learned, [first, second]).target(),
        GeneralSum::zero()
    );
    let zero_sum = leaves(&learned, [ZeroSum(-1.), ZeroSum(2.)]).target();
    assert_eq!(zero_sum, ZeroSum(0.5));
    assert_eq!(zero_sum.of(1), -0.5);
}

#[test]
fn prefix_preserves_small_rewards_and_compounded_discounts() {
    let plan = plan(3);
    let big = 2f64.powi(54);
    let step = |reward| Backup {
        reward,
        discount: 1.,
    };
    let sample = plan
        .edges([(step(big), 0.), (step(1.), 0.), (step(-big), 0.)])
        .unwrap();
    assert_eq!(sample.values, [big, big, 1.]);
    let step = |reward| Backup {
        reward,
        discount: 0.5,
    };
    let composite = step(1.).then(step(2.));
    let sample = plan.edges([(composite, 4.), (step(3.), 8.)]).unwrap();
    assert_eq!(sample.values, [3., 3.75, 3.75]);
    assert_eq!(sample.bootstrap(), 0.25);
}

#[test]
fn independent_errors_can_assign_mass_to_more_than_two_horizons() {
    let mut fit = ReturnFit::new(limit(5));
    for (depth, size) in [(1, 1.), (2, 2.), (4, 3.), (5, 4.)] {
        for sign in [-1., 1.] {
            let values = (1..=5).map(|i| if i == depth { sign * size } else { 0. });
            fit.observe(leaves(&fit.freeze(), values), 0.).unwrap();
        }
    }
    let plan = fit.freeze();
    for (mass, factor) in plan.weights.iter().zip([1., 4., 9., 16.]) {
        assert!((factor * mass - plan.weights[0]).abs() < 1e-12, "{plan:?}");
    }
}

fn spread(depth: usize) -> ReturnPlan {
    let mut plan = plan(depth);
    let weight = 1. / plan.weights.len() as f64;
    plan.weights.fill(weight);
    plan
}

#[test]
fn long_plans_keep_only_reachable_suffixes_and_preserve_each_forecast_depth() {
    use super::_targets::queued;
    assert_eq!(queued(8, 8, 32), 0);
    assert_eq!(queued(8, 13, 32), 5);
    assert_eq!(queued(8, 13, 5), 0);
    for depth in [13, 1 << 20, (1 << 20) + 5, usize::MAX] {
        let plan = spread(depth);
        for n in [1, 2, 3, 5, 6, 8, 13, 17, 129] {
            let retained = plan
                .weights()
                .filter(|(h, _)| h.is_power_of_two())
                .map(|(h, _)| queued(h, depth, n))
                .sum::<usize>();
            assert!(retained <= 3 * n);
            let mut rows = (0..n).map(row).collect::<Vec<_>>();
            rows[n - 1].next.end = End::Truncated;
            let labels = plan.targets(&rows, 0.5, |_| 1.).unwrap();
            for (i, label) in labels.into_iter().enumerate() {
                let sample = plan.forecast(&rows[i..], 0.5, |_| 1.).unwrap();
                assert!((label - sample.target()).abs() <= 1e-13 * sample.target().abs().max(1.));
            }
        }
    }
}

#[test]
fn shared_blocks_agree_with_separate_prefixes_at_irregular_cuts() {
    let mut rng = crate::rng::Rng::new(42);
    let mut rows: Vec<_> = (0..137).map(row).collect();
    for row in &mut rows {
        row.next.reward = 2. * rng.open01() - 1.;
        row.next.discount = 0.9 + 0.1 * rng.open01();
    }
    rows[3].next.end = End::Terminated;
    rows[4].next.end = End::Truncated;
    rows[17].next.end = End::Truncated;
    rows[24].next.discount = 0.;
    rows[33].next.end = End::Terminated;
    let predict = |i: &usize| (*i as f64).sin();
    for depth in [
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        11,
        13,
        16,
        17,
        32,
        63,
        128,
        143,
        usize::MAX,
    ] {
        let mut plan = spread(depth);
        for single in [false, true] {
            if single {
                plan.weights.fill(0.);
                *plan.weights.last_mut().unwrap() = 1.;
            }
            for gamma in [0., 0.87, 1.] {
                let mut called = vec![false; rows.len() + 1];
                let labels = plan
                    .targets(&rows, gamma, |o| {
                        assert!(!called[*o]);
                        called[*o] = true;
                        predict(o)
                    })
                    .unwrap();
                assert_eq!(labels.len(), rows.len());
                for (i, actual) in labels.into_iter().enumerate() {
                    let expected = plan.forecast(&rows[i..], gamma, predict).unwrap().target();
                    assert!(
                        (actual - expected).abs() < 1e-13,
                        "{depth} {single} {gamma} {i} {actual} {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn inactive_short_horizons_skip_leaf_queries_and_retain_the_low_word() {
    let mut plan = plan(7);
    plan.weights = vec![0., 0., 0.5, 0.5];
    let mut rows: Vec<_> = (0..9).map(row).collect();
    rows[1].next.end = End::Terminated;
    rows[3].next.end = End::Truncated;
    let mut calls = Vec::new();
    let labels = plan
        .targets(&rows, 1., |&i| {
            calls.push(i);
            0.
        })
        .unwrap();
    assert_eq!(labels.len(), rows.len());
    assert_eq!(calls, [4, 8, 9]);
    let m = 2f64.powi(54);
    for (row, reward) in rows.iter_mut().zip([m, 1., -m, 0., 0., 0., 0., 0., 0.]) {
        row.next = Step::new(row.observation + 1, reward);
    }
    let labels = plan.targets(&rows, 1., |_| 0.).unwrap();
    assert_eq!(labels[0], 1.);
    rows[3].next.discount = f64::NAN;
    assert_eq!(
        plan.targets(&rows, 0., |_| panic!()),
        Err(Error::InvalidDiscount)
    );
    assert_eq!(plan.targets(&rows[..0], 1., |_| panic!()).unwrap(), []);
}

#[test]
#[ignore = "release comparison of shared blocks and separate forecasts"]
fn cost_of_adaptive_targets() {
    use std::{hint::black_box, time::Instant};
    for len in [257, 4099] {
        let rows: Vec<_> = (0..len).map(row).collect();
        for depth in [1, 4, 17, 64, 127] {
            let plan = spread(depth);
            let value = |&i: &usize| i as f64;
            let separate = || {
                (0..rows.len())
                    .map(|i| plan.forecast(&rows[i..], 0.97, value).unwrap().target())
                    .collect::<Vec<_>>()
            };
            let shared = || plan.targets(&rows, 0.97, value).unwrap();
            for (x, y) in shared().into_iter().zip(separate()) {
                assert!((x - y).abs() <= 1e-12 * y.abs().max(1.));
            }
            let timing = |f: &dyn Fn() -> Vec<f64>| {
                let mut samples = [0.; 11];
                for sample in &mut samples {
                    let start = Instant::now();
                    black_box(f());
                    *sample = start.elapsed().as_secs_f64() * 1e9 / len as f64;
                }
                samples.sort_by(f64::total_cmp);
                samples[5]
            };
            let a = timing(&separate);
            let b = timing(&shared);
            println!(
                "{len} rows, {depth} steps, {a:.1} vs {b:.1} ns per label, {:.2}x",
                a / b
            );
        }
    }
}

impl ReturnPlan {
    // A unit forecast for each horizon identifies its target mass. Use
    // the public fit path in tests shared by the tree and exact planners.
    pub(in crate::rl) fn fit_for_test(weights: &[(usize, f64)]) -> Self {
        let n = weights.last().unwrap().0;
        let mut fit = ReturnFit::new(limit(n));
        for &(horizon, target) in weights {
            let path = (1..=n).map(|i| (Backup::identity(), f64::from(i == horizon)));
            fit.observe(fit.freeze().edges(path).unwrap(), target)
                .unwrap();
        }
        let plan = fit.freeze();
        assert_eq!(plan.weights().count(), weights.len());
        for ((n, mass), &(depth, expected)) in plan.weights().zip(weights) {
            assert_eq!(n, depth);
            assert!((mass - expected).abs() < 1e-12);
        }
        plan
    }
}
