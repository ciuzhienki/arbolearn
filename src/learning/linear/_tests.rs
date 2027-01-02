use super::*;

#[test]
fn multi_target_solution_satisfies_each_regularized_normal_equation() {
    let samples = [
        ([1.0, 0.0, 2.0], [3.0, -1.0]),
        ([1.0, 1.0, 1.0], [4.0, 2.0]),
        ([1.0, -2.0, 3.0], [-9.0, 5.0]),
        ([1.0, 2.0, -1.0], [8.0, 7.0]),
    ];
    for penalty in [1e-6, 0.25, 100.0] {
        let fitted = Linear::fit(samples, penalty).unwrap();
        assert_eq!(Linear::from_weights(*fitted.weights()).unwrap(), fitted);
        let reversed = Linear::fit(samples.into_iter().rev(), penalty).unwrap();
        for i in 0..3 {
            for j in 0..2 {
                let expected: f64 = samples.iter().map(|(x, y)| x[i] * y[j]).sum();
                let actual: f64 = samples
                    .iter()
                    .map(|(x, _)| x[i] * fitted.predict(*x)[j])
                    .sum();
                let w = fitted.weights()[i][j];
                assert!((expected - actual - penalty * w).abs() < 1e-10);
                assert!((w - reversed.weights()[i][j]).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn handles_duplicate_columns_a_single_example_and_large_scales() {
    let fit = Linear::fit([([1.0, 1.0, 0.0], [3.0])], 1.0).unwrap();
    let [a, b, c] = *fit.weights();
    assert!((a[0] - 1.0).abs() < 1e-14);
    assert!((b[0] - 1.0).abs() < 1e-14);
    assert_eq!(c, [0.0]);
    let fit = Linear::fit([([1e200], [-2e200])], 1.0).unwrap();
    assert_eq!(fit.predict([2.0]), [-4.0]);
}

#[test]
fn invalid_data_never_produces_a_predictor() {
    assert_eq!(Linear::<0, 1>::from_weights([]), Err(Error::Dimensions));
    assert_eq!(
        Linear::from_weights([[1.0, f64::INFINITY]]),
        Err(Error::NonFinite)
    );
    assert_eq!(Linear::fit([([], [1.0])], 1.0), Err(Error::Dimensions));
    assert_eq!(Linear::fit([([0.0], [])], 1.0), Err(Error::Dimensions));
    assert_eq!(Linear::<1, 2>::fit([], 1.0), Err(Error::Empty));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(Linear::fit([([1.0], [1.0])], bad), Err(Error::Penalty));
    }
    for (x, y) in [(1.0, f64::NAN), (f64::INFINITY, 0.0)] {
        assert_eq!(Linear::fit([([x], [y])], 1.0), Err(Error::NonFinite));
    }
    assert_eq!(
        Linear::fit([([f64::MAX], [1.0]); 2], 1.0),
        Err(Error::NonFinite)
    );
    assert_eq!(
        Linear::fit([([1e-8], [f64::MAX])], 1e-16),
        Err(Error::NonFinite)
    );
}

#[test]
fn guard_preserves_unconstrained_solution_when_it_already_works() {
    let data = [
        ([1., 1.], [1., -2.]),
        ([2., 0.], [2., -4.]),
        ([0., 1.], [0., 0.]),
    ];
    let known = Linear::fit(data, 0.1).unwrap();
    for protect in [false, true] {
        let guarded = Linear::fit_guarded(&data.map(|(x, y)| (x, y, protect)), 0.1).unwrap();
        assert_eq!(guarded, known);
    }
}

#[test]
fn guard_limits_only_the_conflicting_direction() {
    for scale in [1e-190, 1., 1e190] {
        // x0 must stay in [0,2], x1 remains free. The unconstrained optima are 3 and 4, so a global shrink would lose information.
        let rows = [
            ([1., 0.], [scale], true),
            ([1., 0.], [8. * scale], false),
            ([0., 1.], [8. * scale], false),
        ];
        let model = Linear::fit_guarded(&rows, 1.).unwrap();
        let [[a], [b]] = *model.weights();
        assert!((2. - 1e-9..=2.).contains(&(a / scale)), "{a} {scale}");
        assert!((b / scale - 4.).abs() < 1e-9);
    }
}

#[test]
fn guard_is_joint_over_outputs_and_rows() {
    // Both features are duplicates. At the constrained minimum, predictions are twice the protected average target [1,-2].
    let rows = [
        ([1., 1.], [3., 1.], true),
        ([1., 1.], [-1., -5.], true),
        ([1., 1.], [20., -40.], false),
    ];
    let model = Linear::fit_guarded(&rows, 0.01).unwrap();
    let [a, b] = model.predict([1., 1.]);
    assert!((a - 2.).abs() < 1e-8 && (b + 4.).abs() < 1e-8);
    let loss = |(a, b): (f64, f64)| {
        rows.iter()
            .filter(|r| r.2)
            .map(|&(_, [x, y], _)| (a - x).powi(2) + (b - y).powi(2))
            .sum::<f64>()
    };
    assert!(loss((a, b)) <= loss((0., 0.)));
}

#[test]
fn guarded_fit_keeps_exact_zero_and_checks_inputs() {
    assert_eq!(
        Linear::fit_guarded(&[([1.], [0.], true), ([1.], [7.], false)], 0.01)
            .unwrap()
            .weights(),
        &[[0.]]
    );
    assert_eq!(Linear::<3, 1>::fit_guarded(&[], 1.), Err(Error::Empty));
    assert_eq!(
        Linear::fit_guarded(&[([1.], [1.], true)], 0.),
        Err(Error::Penalty)
    );
    assert_eq!(
        Linear::fit_guarded(&[([], [1.], false)], 1.),
        Err(Error::Dimensions)
    );
    assert_eq!(
        Linear::fit_guarded(&[([1.], [f64::NAN], true)], 1.),
        Err(Error::NonFinite)
    );
    assert_eq!(
        Linear::fit_guarded(&[([f64::INFINITY], [0.], false)], 1.),
        Err(Error::NonFinite)
    );
}

#[test]
fn zero_error_protection_keeps_orthogonal_improvements() {
    let samples = [
        ([1., 0.], [0.], true),
        ([1., 0.], [7.], false),
        ([0., 1.], [8.], false),
    ];
    let [[a], [b]] = *Linear::fit_guarded(&samples, 1.).unwrap().weights();
    assert_eq!(a, 0.);
    assert!((b - 4.).abs() < 1e-12);

    let duplicate = [
        ([1., 1.], [0.], true),
        ([2., 2.], [0.], true),
        ([1., 1.], [9.], false),
        ([1., -1.], [6.], false),
    ];
    let fit = Linear::fit_guarded(&duplicate, 1.).unwrap();
    assert_eq!(fit.predict([1., 1.]), [0.]);
    assert!((fit.predict([1., -1.])[0] - 4.).abs() < 1e-12);
}

#[test]
fn centered_guard_preserves_a_free_direction_with_a_small_pivot() {
    // The four marked residuals sum to zero. Any change in their predictions
    // increases squared error, while the other coefficient is unconstrained.
    let mut rows = [-2.5, -1.5, 0.5, 3.5]
        .map(|r| ([1., 0.], [r], true))
        .to_vec();
    rows.extend([([1., 0.], [8.], false), ([0., 0.1], [8.], false)]);
    let [[fixed], [free]] = *Linear::fit_guarded(&rows, 0.1).unwrap().weights();
    assert_eq!(fixed, 0.);
    assert!((free - 0.8 / 0.11).abs() < 1e-12);
}

#[test]
fn guard_checks_actual_error_changes_before_rounding() {
    for magnitude in [1e7, 1e9] {
        let samples = [
            ([1.], [magnitude + 1.], true),
            ([1.], [-magnitude + 1.], true),
            ([1.], [20.], false),
        ];
        let [[w]] = *Linear::fit_guarded(&samples, 1.).unwrap().weights();
        assert!((1.999999..=2.).contains(&w), "{magnitude} {w}");
    }
    // The square of any nonzero correction violates the constraint, even one that would disappear in an ordinary floating sum.
    let rows = [([1.], [0.], true), ([1.], [1e-200], false)];
    assert_eq!(Linear::fit_guarded(&rows, 1.).unwrap().weights(), &[[0.]]);
}

#[test]
fn an_absolute_limit_uses_all_marked_outputs_without_changing_the_labels() {
    // Only the first output on each of the first two rows is nonzero.
    // The group RMS is therefore |a| / sqrt(2). The unconstrained coordinate b is orthogonal and must not move.
    let rows = [
        ([1., 0.], [10., 0.], true),
        ([-1., 0.], [-10., 0.], true),
        ([0., 1.], [0., -8.], false),
    ];
    for limit in [0., 0.25, 1., 8.] {
        let [[a, x], [y, b]] = *Linear::fit_rms_limited(&rows, 1., limit).unwrap().weights();
        let want = (limit * 2_f64.sqrt()).min(20. / 3.);
        assert!((a - want).abs() < 1e-10, "{a} {want}");
        assert!(a <= limit * 2_f64.sqrt());
        assert_eq!((x, y), (0., 0.));
        assert!((b + 4.).abs() < 1e-10);
    }
}

#[test]
fn limit_counts_original_rows_and_works_beyond_the_squaring_range() {
    // The QR factor has one row, the protected group has four.
    for scale in [1e-200, 1., 1e200] {
        let samples = [
            ([1.], [0.], true),
            ([1.], [0.], true),
            ([1.], [0.], true),
            ([1.], [0.], true),
            ([1.], [12. * scale], false),
        ];
        let [[w]] = *Linear::fit_rms_limited(&samples, 1., scale)
            .unwrap()
            .weights();
        assert!(w <= scale && w / scale > 1. - 1e-10, "{w} {scale}");
    }
}

#[test]
fn invalid_and_vacuous_rms_constraints() {
    let data = [([1.], [2.], false)];
    for value in [f64::NAN, f64::INFINITY, -0.1] {
        assert_eq!(Linear::fit_rms_limited(&data, 1., value), Err(Error::Limit));
    }
    assert_eq!(
        Linear::fit_rms_limited(&data[..0], 1., 0.),
        Err(Error::Empty)
    );
    assert_eq!(
        Linear::fit_rms_limited(&data, 1., -0.),
        Linear::fit([([1.], [2.])], 1.)
    );
}

#[test]
fn repeated_protected_rows_leave_the_orthogonal_direction_free() {
    for (x, free, want) in [
        ([1., 1.], [1., -1.], [8. / 3., -8. / 3.]),
        ([1., 2.], [2., -1.], [8. / 3., -4. / 3.]),
    ] {
        for count in [1, 2, 3, 4, 8, 17, 31, 32, 64] {
            let mut samples = vec![(x, [0.], true); count];
            samples.push((free, [8.], false));
            for model in [
                Linear::fit_guarded(&samples, 1.).unwrap(),
                Linear::fit_rms_limited(&samples, 1., 0.).unwrap(),
            ] {
                assert_eq!(model.predict(x), [0.]);
                let got = model.weights().map(|[w]| w);
                for (a, b) in got.into_iter().zip(want) {
                    assert!((a - b).abs() < 1e-12, "count={count} x={x:?} got={got:?}");
                }
            }
        }
    }
}

#[test]
fn rms_boundaries_are_invariant_to_marked_feature_scale() {
    for scale in [1., 1e-6, 1e-10, 1e-15, 1e-50, 1e-125, 1e-190, 1e-280] {
        let samples = [([scale], [0.], true), ([1.], [2.], false)];
        let limit = scale / 10.;
        let model = Linear::fit_rms_limited(&samples, 1., limit).unwrap();
        let [[w]] = *model.weights();
        assert!(w * scale <= limit);
        assert!((w - 0.1).abs() < 1e-10, "scale={scale:e} w={w:e}");
    }
}

// The Newton solve holds several feature-by-class matrices at once. A worker should only need stack space for individual rows, even without optimization.
#[test]
fn wide_fits_do_not_copy_weight_matrices_onto_the_worker_stack() {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let mut x = [0.; 64];
            x[0] = 1.;
            let fit = Linear::<64, 256>::fit_classifier([(x, 0), (x, 0), (x, 1)], 1.).unwrap();
            let scores = fit.predict(x);
            let p = fit.probabilities(x).unwrap();
            for (i, (w, prob)) in scores.into_iter().zip(p).enumerate() {
                let count = [2., 1.].get(i).copied().unwrap_or(0.);
                assert!((w + 3. * prob - count).abs() < 1e-5);
            }
            let fit = Linear::fit([(x, [1.; 1024])], 1.).unwrap();
            assert!(fit.predict(x).iter().all(|y| (y - 0.5).abs() < 1e-12));
            let restored = Linear::<64, 1024>::try_from(fit.weights().to_vec()).unwrap();
            assert_eq!(restored, fit);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn restore_weight_rows_checks_shape_and_numerical_validity() {
    assert_eq!(Linear::<2, 1>::try_from(vec![[0.]]), Err(Error::Dimensions));
    assert_eq!(
        Linear::<1, 1>::try_from(vec![[1.], [2.]]),
        Err(Error::Dimensions)
    );
    assert_eq!(Linear::<0, 2>::try_from(vec![]), Err(Error::Dimensions));
    assert_eq!(
        Linear::<2, 0>::try_from(vec![[], []]),
        Err(Error::Dimensions)
    );
    assert_eq!(
        Linear::<1, 2>::try_from(vec![[1., f64::NAN]]),
        Err(Error::NonFinite)
    );
}
