use super::*;

#[test]
fn a_zero_initial_baseline_can_still_require_centering_the_clipped_branch() {
    use crate::rl::{ActionEstimate, ActionQuery};

    let m = 2f64.powi(100);
    let mut rows = [row(0), row(1)];
    rows[0].next.reward = -0.3 * m;
    rows[0].next.discount = 0.3;
    rows[1].next = Step::terminal(2, m);
    let current = |i| {
        if i == 0 {
            ActionEstimate {
                value: 0.,
                q: f64::NAN,
                probability: 0.1,
            }
        } else {
            ActionEstimate {
                value: m,
                q: f64::NAN,
                probability: 1.,
            }
        }
    };
    let mut teacher = |batch: &[ActionQuery<'_, usize, ()>]| {
        Ok::<Vec<_>, ()>(batch.iter().map(|q| current(*q.observation)).collect())
    };
    let plan = spread(2);
    // Both TD errors vanish. Multiplying the two discounts first
    // introduces a residual larger than 10^12 in absolute coordinates.
    let samples = plan
        .reanalyze_vtrace_forecasts(&rows, &mut teacher, 1., 0, None, |_| 1.)
        .unwrap();
    assert_eq!(samples[0].values, [0., 0.]);
    let labels = plan
        .reanalyze_vtrace(&rows, &mut teacher, 1., 0, None, |_| 1.)
        .unwrap();
    assert_eq!(labels[0].target, 0.);
    assert_eq!(labels[0].advantage, 0.);
    for lambda in [0., 1.] {
        let reference = vtrace(
            &rows,
            1.,
            lambda,
            |r| current(r.observation).vtrace(1.),
            |_, _| panic!("terminal"),
        )
        .unwrap();
        assert_eq!(labels, reference);
    }
}

#[test]
fn state_horizons_keep_a_live_payoff_below_the_discount_range() {
    let mut rows = [row(0), row(1), row(2)];
    for r in &mut rows[..2] {
        r.next.reward = 0.;
        r.next.discount = 1e-200;
    }
    rows[2].next = Step::terminal(3, 0.);
    let mut plan = plan(2);
    plan.weights = vec![0., 1.];
    let labels = plan
        .vtrace(
            &rows,
            1.,
            |r| VTrace::on_policy(if r.observation == 2 { 1e300 } else { 0. }),
            |_, _| panic!("terminal"),
        )
        .unwrap();
    for x in [labels[0].advantage, labels[0].target] {
        assert!((x / 1e-100 - 1.).abs() < 1e-15);
    }
}

#[test]
fn forecasts_and_joined_blocks_keep_live_products_below_the_discount_range() {
    let mut plan = plan(4);
    plan.weights = vec![0., 0.5, 0.5];
    let mut rows = [row(0), row(1), row(2)];
    for r in &mut rows[..2] {
        r.next.reward = 0.;
        r.next.discount = 2f64.powi(-600);
    }
    rows[2].next = Step::terminal(3, 2f64.powi(1000));
    let leaf = |&s: &usize| if s == 2 { 2f64.powi(999) } else { 0. };
    let sample = plan.forecast(&rows, 1., leaf).unwrap();
    assert_eq!(sample.values, [0., 2f64.powi(-201), 2f64.powi(-200)]);
    assert_eq!(sample.target(), 3. * 2f64.powi(-202));
    assert_eq!(sample.bootstrap(), 0.);
    assert_eq!(plan.targets(&rows, 1., leaf).unwrap()[0], sample.target());
}

#[test]
fn retrying_an_overflow_in_one_player_keeps_the_other_players_live_trace() {
    use crate::rl::{ActionEstimate, ActionQuery};

    let mut plan = plan(4);
    plan.weights = vec![0., 0., 1.];
    let small = 2f64.powi(-600);
    let m = f64::MAX;
    // The first block overflows for player zero. The step into state three
    // and the teacher's likelihood each supply a tiny nonzero coefficient.
    let rows = [[m, 0.], [m, 0.], [-m, 0.], [0., 2f64.powi(1000)], [0.; 2]]
        .into_iter()
        .enumerate()
        .map(|(i, r)| Transition {
            observation: i,
            action: (),
            info: (),
            next: Step {
                discount: if i == 2 { small } else { 1. },
                end: if i >= 3 {
                    End::Terminated
                } else {
                    End::Continuing
                },
                ..Step::new(i + 1, GeneralSum(r))
            },
        })
        .collect::<Vec<_>>();
    let mut teacher = |batch: &[ActionQuery<'_, usize, ()>]| {
        Ok::<Vec<_>, ()>(
            batch
                .iter()
                .map(|query| ActionEstimate {
                    value: GeneralSum([0.; 2]),
                    q: GeneralSum([0.; 2]),
                    probability: if *query.observation == 3 { small } else { 1. },
                })
                .collect(),
        )
    };
    let result = plan
        .reanalyze(&rows, &mut teacher, 1., 0, None, |_| None)
        .unwrap();
    assert_eq!(result[0], GeneralSum([m, 2f64.powi(-200)]));
}

#[test]
fn a_vtrace_leaf_uses_the_same_discount_order_as_the_reverse_pass() {
    let mut cut = row(0);
    cut.next = Step {
        end: End::Truncated,
        discount: f64::from_bits(3),
        ..Step::new(1, 0.)
    };
    let trace = VTrace {
        value: 0.,
        target: 0.75,
        behavior: 1.,
    };
    let gamma = 0.5;
    let child = 2f64.powi(1023);
    let task = cut.next.backup(1.);
    let mut edge = trace.edge(task).unwrap();
    edge.discount *= gamma;
    // Three minimum units times 0.75 round to two, then gamma leaves
    // one. Applying gamma first would leave two units after clipping.
    assert_eq!(edge.discount, f64::from_bits(1));
    let target = plan(1).edges([(edge, child)]).unwrap().target();
    let centered = trace.advantage_edge(task, gamma, child).unwrap();
    let labels = vtrace(&[cut], gamma, 1., |_| trace, |_, _| child).unwrap();
    assert_eq!(target, 2f64.powi(-51));
    assert_eq!(centered.discount, edge.discount);
    assert_eq!(centered.reward, target);
    assert_eq!(labels[0].target, target);
    assert_eq!(labels[0].advantage, target);
}

#[test]
fn correlated_players_keep_a_feasible_mixture_on_sparse_errors() {
    // Each entry is a horizon. Two pairs need matching weights while the
    // middle horizon balances both. All five coordinates share one fit.
    let values = [
        GeneralSum([0., -1., 1., 0., -1.]),
        GeneralSum([0., -1., -1., 0., 1.]),
        GeneralSum([0., 1., 0., -1., 0.]),
        GeneralSum([32., 0., 0., 1., 0.]),
        GeneralSum([-32., 0., 0., 1., 0.]),
    ];
    let forecast =
        |plan: &ReturnPlan| leaves(plan, (1..=16usize).map(|n| values[n.ilog2() as usize]));
    let mut fit = ReturnFit::new(limit(16));
    fit.observe(forecast(&fit.freeze()), GeneralSum::zero())
        .unwrap();
    let GeneralSum(errors) = forecast(&fit.freeze()).target();
    // The feasible weights [3, 3, 4, 3, 3] / 16 leave only two errors
    // of magnitude 1/8. The solver should do at least as well here.
    let loss = errors.iter().map(|x| x * x).sum::<f64>();
    assert!(loss <= 1. / 32., "{loss}");
}

#[test]
fn opposite_reference_noise_preserves_the_empirical_minimizer() {
    // For a fixed forecast t the two observations have mean squared error H² + t². The H² term is common to every possible mixture.
    for huge in [2f64.powi(80), 2f64.powi(500), f64::MAX] {
        for references in [[huge, -huge], [-huge, huge]] {
            for (values, weights, best) in [
                ([1., 0.], [0., 1.], 2),
                ([-1., 1.], [0.5, 0.5], 1),
                ([-3., 1.], [0.25, 0.75], 2),
            ] {
                let mut fit = ReturnFit::new(limit(2));
                let before = fit.freeze();
                for reference in references {
                    fit.observe(leaves(&before, values), reference).unwrap();
                }
                let plan = fit.freeze();
                assert_eq!(plan.weights, weights);
                assert_eq!(plan.n_step(), limit(best));
                assert_eq!(leaves(&plan, values).target(), 0.);
                assert_eq!(fit.scaled_bias(), values.map(|v| v / huge));
                assert_eq!(fit.scaled_covariance(), [[1.; 2]; 2]);
                // A second pair passes through a mean with denominator three. It must leave the final bias unchanged.
                for reference in references {
                    fit.observe(leaves(&before, values), reference).unwrap();
                }
                assert_eq!(fit.scaled_bias(), values.map(|v| v / huge));
                assert_eq!(fit.freeze(), plan);
            }
        }
    }
}

#[test]
fn opposing_player_errors_cancel_before_combining_the_loss_terms() {
    let mut fit = ReturnFit::new(limit(2));
    let initial = fit.freeze();
    let huge = 2f64.powi(80);
    let values = [-3., 1.].map(|x| GeneralSum([x, x]));
    fit.observe(leaves(&initial, values), GeneralSum([huge, -huge]))
        .unwrap();
    assert_eq!(fit.freeze().weights, [0.25, 0.75]);
}

#[test]
fn calibration_keeps_ties_and_derivatives_when_the_closest_horizon_changes() {
    for huge in [2f64.powi(52), 2f64.powi(53), 2f64.powi(54), f64::MAX] {
        for (values, weights, best) in [([-3., 1.], [0.25, 0.75], 2), ([1.1, -1.1], [0.5, 0.5], 1)]
        {
            let mut fit = ReturnFit::new(limit(2));
            let before = fit.freeze();
            for reference in [huge, -huge] {
                fit.observe(leaves(&before, values), reference).unwrap();
            }
            let plan = fit.freeze();
            assert_eq!(plan.weights, weights);
            assert_eq!(plan.n_step(), limit(best));
        }
    }
    // Both horizons have equal loss on every observation. Repeating the measurement must not change which single horizon wins the tie.
    let mut fit = ReturnFit::new(limit(2));
    let sample = leaves(&fit.freeze(), [0.01, -0.01]);
    for _ in 0..100 {
        fit.observe(sample.clone(), 0.).unwrap();
    }
    let plan = fit.freeze();
    assert_eq!(plan.n_step(), limit(1));
    assert_eq!(plan.weights, [0.5, 0.5]);
}

#[test]
fn regression_common_residuals_cannot_erase_the_only_informative_start() {
    for huge in [2f64.powi(60), 1e250, f64::MAX] {
        for samples in [[[1., 0.], [huge; 2]], [[huge; 2], [1., 0.]]] {
            let mut fit = ReturnFit::new(limit(2));
            for values in samples {
                fit.observe(leaves(&fit.freeze(), values), 0.).unwrap();
            }
            assert_eq!(fit.freeze().weights, [0., 1.]);
            assert_eq!(fit.freeze().n_step(), limit(2));
        }
    }
}

#[test]
fn a_rounded_pair_cannot_displace_an_exact_horizon() {
    let mut fit = ReturnFit::new(limit(3));
    let cold = fit.freeze();
    // The last two errors cancel at weights 11/12 and 1/12 on the first start. Their computed squared loss can round below zero. Only the first horizon is exact on both starts.
    for values in [[0., 1., -11.], [0., 1e-9, 1e-9]] {
        fit.observe(leaves(&cold, values), 0.).unwrap();
    }
    let plan = fit.freeze();
    assert_eq!(plan, cold);
    assert_eq!(leaves(&plan, [0., 12., 0.]).target(), 0.);

    // A zero diagonal in the shifted loss alone cannot certify a horizon. Here the pair improves on the best single estimate.
    let mut fit = ReturnFit::new(limit(2));
    let values = [1.0_f64, -11.];
    fit.observe(leaves(&fit.freeze(), values), 0.).unwrap();
    assert!(leaves(&fit.freeze(), values).target().abs() < 1e-14);
}

#[test]
fn a_bad_third_horizon_cannot_erase_the_choice_between_the_first_two() {
    for huge in [1e250, f64::MAX] {
        for samples in [
            [[2., 1., huge], [0.; 3]],
            [[2., 1., 0.], [0., 0., huge]],
            [[0., 0., huge], [2., 1., 0.]],
        ] {
            let mut fit = ReturnFit::new(limit(3));
            let cold = fit.freeze();
            for values in samples {
                fit.observe(leaves(&cold, values), 0.).unwrap();
            }
            let plan = fit.freeze();
            assert_eq!(plan.n_step(), limit(2));
            assert_eq!(plan.weights, [0., 1., 0.]);
            assert_eq!(cold.weights, [1., 0., 0.]);
        }
        let mut fit = ReturnFit::new(limit(3));
        let cold = fit.freeze();
        fit.observe(leaves(&cold, [0., 0., huge]), 0.).unwrap();
        fit.observe(leaves(&cold, [-1., 1., 0.]), 0.).unwrap();
        assert_eq!(fit.freeze().weights, [0.5, 0.5, 0.]);
    }
}

#[test]
fn regression_shared_errors_in_one_player_leave_the_other_players_choice_intact() {
    let mut fit = ReturnFit::new(limit(3));
    let before = fit.freeze();
    let values = [-1., 1., 3.].map(|v| GeneralSum([f64::MAX, v]));
    fit.observe(leaves(&before, values), GeneralSum([0., 0.]))
        .unwrap();
    let winner = fit.freeze();
    assert!((leaves(&winner, values).target().0[1]).abs() < 1e-12);
}

fn rows(rewards: impl IntoIterator<Item = f64>) -> Vec<Transition<usize, ()>> {
    rewards
        .into_iter()
        .enumerate()
        .map(|(i, reward)| {
            let mut sample = row(i);
            sample.next.reward = reward;
            sample
        })
        .collect()
}

#[test]
fn regression_inactive_intermediate_overflow_cannot_depend_on_appending_a_zero() {
    let m = f64::MAX;
    let mut plan = plan(4);
    plan.weights = vec![0., 0., 1.];
    let mut path = rows([-m, m, m, -m]);
    assert_eq!(plan.targets(&path, 1., |_| 0.).unwrap(), [0., m, 0., -m]);
    path.push(row(4));
    path[4].next.reward = 0.;
    assert_eq!(
        plan.targets(&path, 1., |_| 0.).unwrap(),
        [0., m, 0., -m, 0.]
    );
    // The separate forecast also promises the two-step return, which exceeds the finite range.
    assert_eq!(
        plan.forecast(&path[1..], 1., |_| 0.).unwrap_err(),
        Error::NonFinite
    );
    // Both forward and reverse partial sums overflow before cancellation.
    let other = rows([-m, -m, m, m, -m]);
    assert_eq!(
        plan.targets(&other, 1., |_| 0.).unwrap(),
        [0., 0., m, 0., -m]
    );
    let impossible = rows([-m, m, m, m, -m]);
    assert_eq!(plan.targets(&impossible, 1., |_| 0.), Err(Error::NonFinite));
}

#[test]
fn an_overflow_between_candidate_depths_keeps_the_true_discount() {
    let m = f64::MAX;
    let mut plan = plan(4);
    plan.weights = vec![0., 0., 1.];
    let mut path = rows([0., 0.9 * m, m, -m, 0.]);
    path[3].next.end = End::Truncated;
    path[4].next.end = End::Terminated;
    for gamma in [0.9_f64, 1.] {
        let sample = plan.forecast(&path, gamma, |_| 0.).unwrap();
        let expected = 0.9 * gamma + gamma.powi(2) - gamma.powi(3);
        assert!((sample.target() / m - expected).abs() < 1e-14);
        assert!((sample.bootstrap() - gamma.powi(4)).abs() < 1e-14);
        let mut calls = 0;
        let labels = plan
            .targets(&path, gamma, |_| {
                calls += 1;
                0.
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert!((labels[0] / m - expected).abs() < 1e-14);
    }
}

#[test]
fn extreme_scales_and_singular_moments_stay_finite() {
    for unit in [f64::from_bits(5), 1., 1e250, f64::MAX] {
        let mut fit = ReturnFit::new(limit(3));
        let cold = fit.freeze();
        fit.observe(leaves(&cold, [0.; 3]), 0.).unwrap();
        fit.observe(leaves(&cold, [unit; 3]), unit).unwrap();
        fit.observe(leaves(&cold, [-unit, -unit, unit]), 0.)
            .unwrap();
        let plan = fit.freeze();
        assert_eq!(plan.weights, [0.5, 0., 0.5]);
        assert_eq!(leaves(&plan, [-unit, -unit, unit]).target(), 0.);
    }
    let mut fit = ReturnFit::new(limit(2));
    let x = f64::MAX;
    fit.observe(leaves(&fit.freeze(), [x, -x]), -x).unwrap();
    assert_eq!(fit.scaled_bias(), [2., 0.]);
    fit.observe(leaves(&fit.freeze(), [-x, x]), x).unwrap();
    assert_eq!(fit.scaled_covariance(), [[4., 0.], [0., 0.]]);
    assert_eq!(fit.freeze().n_step(), limit(2));
    let huge = plan(usize::MAX);
    assert_eq!(huge.weights().count(), usize::BITS as usize + 1);
    assert_eq!(huge.weights().last(), Some((usize::MAX, 0.)));
}

#[test]
fn a_rare_live_cut_can_require_three_correlated_horizons() {
    for depth in [3, 7] {
        let mut fit = ReturnFit::new(limit(depth));
        let cold = fit.freeze();
        let mut path = [0, 1, 2].map(row);
        for step in &mut path {
            step.next.reward = 0.;
        }
        path[2].next.end = End::Terminated;
        let common = cold.forecast(&path, 1., |&i| [0., 1., -1.][i]).unwrap();
        for _ in 0..256 {
            fit.observe(common.clone(), 0.).unwrap();
        }
        path[2].next.end = End::Truncated;
        let rare = cold.forecast(&path, 1., |&i| [0., 0., 1., -1.][i]).unwrap();
        fit.observe(rare, 0.).unwrap();

        // Common starts require w1 = w2. The live cut requires w2 to
        // equal all remaining mass, even when several depths share it.
        let fitted = fit.freeze();
        assert_eq!(fitted.n_step(), limit(depth.min(4)));
        for (_, mass) in fitted.weights().take(2) {
            assert!((mass - 1. / 3.).abs() < 1e-12, "{fitted:?}");
        }
        let same = cold.forecast(&path[..1], 1., |_| 2.).unwrap();
        fit.observe(same, 0.).unwrap();
        assert_eq!(fit.freeze(), fitted);
        assert_eq!(fit.count(), 258);
    }
}

#[test]
fn normalized_moments_rescale_the_entire_history() {
    let mut fit = ReturnFit::new(limit(2));
    for pair in [[1., -2.], [4., 2.], [1., 8.], [-2., -4.]] {
        fit.observe(leaves(&fit.freeze(), pair), 0.).unwrap();
    }
    assert_eq!(fit.scale(), 8.);
    for (&v, expected) in fit.scaled_bias().iter().zip([1., 1.]) {
        assert!((v * fit.scale() - expected).abs() < 1e-12);
    }
    for (row, expected) in fit.scaled_covariance().iter().zip([[4.5, 4.5], [4.5, 21.]]) {
        for (&v, want) in row.iter().zip(expected) {
            assert!((v * fit.scale().powi(2) - want).abs() < 1e-12);
        }
    }
}

#[test]
fn conditional_mass_keeps_forward_rounding_and_skips_inactive_horizons() {
    let mut mixed = plan(7);
    mixed.weights = vec![0.1, 0.3, 0.2, 0.4];
    // Adding 0.4 first changes the conditional probability by one ulp.
    assert_eq!(mixed.lambda(limit(1)).weight(), 0.9);

    let mut huge = plan(usize::MAX);
    let high = 1usize << (usize::BITS - 1);
    let tiny = f64::from_bits(1);
    huge.weights[usize::BITS as usize - 1] = tiny;
    assert_eq!(huge.lambda(limit(1)).weight(), tiny);
    assert_eq!(huge.lambda(limit(high - 1)).weight(), 1.);
    assert_eq!(huge.lambda(limit(high)).weight(), 0.);
    assert_eq!(huge.lambda(limit(high + 1)).weight(), 0.);
    *huge.weights.last_mut().unwrap() = tiny;
    assert_eq!(huge.lambda(limit(high)).weight(), 0.5);
    assert_eq!(huge.lambda(limit(usize::MAX - 1)).weight(), 1.);
    assert_eq!(huge.lambda(limit(usize::MAX)).weight(), 0.);
}
