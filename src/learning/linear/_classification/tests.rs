use super::super::{Error, Linear};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        expected.is_finite() && (actual - expected).abs() <= tolerance * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

// Each class gets its own two coefficients in the scalar policy fit.
fn actions([a, b]: [f64; 2]) -> [[f64; 6]; 3] {
    [
        [a, b, 0., 0., 0., 0.],
        [0., 0., a, b, 0., 0.],
        [0., 0., 0., 0., a, b],
    ]
}

fn squared_norm<const N: usize, const K: usize>(model: &Linear<N, K>) -> f64 {
    model.weights().iter().flatten().map(|w| w * w).sum()
}

#[test]
fn soft_targets_match_expanded_policy_loss_and_stationarity() -> Result<(), Error> {
    let rows = [
        ([1., -1.75], [7., 1., 0.]),
        ([1., -1.], [1., 0., 0.]),
        ([1., -0.5], [0., 4., 1.]),
        ([1., 0.25], [2., 0., 3.]),
        ([1., 1.], [0., 2., 9.]),
        ([1., 2.], [0., 0., 1.]),
    ];
    for penalty in [0.05, 0.5, 8.] {
        let policy = Linear::fit_uniform_policy(
            rows.map(|(x, target)| actions(x).into_iter().zip(target)),
            penalty,
        )?;
        let model = Linear::fit_softmax(rows, penalty)?;
        let scaled = Linear::fit_softmax(
            rows.map(|(x, target)| {
                let scale = if x[1] < 0. { 0.125 } else { 256. };
                (x, target.map(|w| w * scale))
            }),
            penalty,
        )?;
        let mut loss = 0.5 * penalty * squared_norm(&model);
        let mut reference = 0.5 * penalty * squared_norm(&policy);
        let mut gradient = model.weights().map(|row| row.map(|w| penalty * w));
        for (x, target) in rows {
            let mut expected = [0.; 3];
            policy.write_policy(&actions(x), &[1.; 3], &mut expected)?;
            let p = model.probabilities(x)?;
            let other = scaled.probabilities(x)?;
            // The logits here are small enough for an independent direct sum.
            let exp = model.predict(x).map(f64::exp);
            let total = exp.iter().sum::<f64>();
            let mass = target.iter().sum::<f64>();
            for (k, count) in target.into_iter().enumerate() {
                let q = count / mass;
                close(p[k], exp[k] / total, 1e-13);
                close(p[k], other[k], 1e-8);
                loss -= q * p[k].ln();
                reference -= q * expected[k].ln();
                for (g, feature) in gradient.iter_mut().zip(x) {
                    g[k] += feature * (p[k] - q);
                }
            }
        }
        close(loss, reference, 1e-8);
        for g in gradient.into_iter().flatten() {
            close(g, 0., 1e-5);
        }
    }
    Ok(())
}

#[test]
fn repeating_categorical_rows_scales_only_the_relative_penalty() -> Result<(), Error> {
    let rows = [
        (2., 1),
        (2., 2),
        (2., 1),
        (0., 1),
        (-2., 2),
        (0., 2),
        (1., 0),
    ]
    .map(|(x, y)| ([1., x], y));
    let reference = Linear::<2, 3>::fit_classifier(rows, 0.001 / 64.)?;
    let repeated = Linear::<2, 3>::fit_classifier((0..64).flat_map(|_| rows), 0.001)?;
    let soft = Linear::<2, 3>::fit_softmax(
        (0..64).flat_map(|_| rows.map(|(x, y)| (x, std::array::from_fn(|i| f64::from(i == y))))),
        0.001,
    )?;
    for (x, _) in rows {
        let expected = reference.probabilities(x)?;
        for fit in [&repeated, &soft] {
            for (p, q) in fit.probabilities(x)?.into_iter().zip(expected) {
                close(p, q, 1e-7);
            }
        }
    }
    Ok(())
}

#[test]
fn opposite_columns_match_a_signed_fit_with_double_penalty() -> Result<(), Error> {
    let rows = [
        ([1., -2.], -1_f64),
        ([1., -0.5], -0.75),
        ([1., 0.], 0.),
        ([1., 0.25], 0.5),
        ([1., 1.], 1.),
    ];
    for penalty in [0.1, 2.] {
        for hard in [true, false] {
            let signed = rows.map(|(x, y)| (x, if hard { y.signum() } else { y }));
            let reference = Linear::fit_win_loss(&signed, 2. * penalty)?;
            let model = if hard {
                Linear::<2, 2>::fit_classifier(
                    signed.map(|(x, y)| (x, usize::from(y < 0.))),
                    penalty,
                )?
            } else {
                Linear::fit_softmax(signed.map(|(x, y)| (x, [1. + y, 1. - y])), penalty)?
            };
            for x in [[1., -1.25], [1., 0.125], [1., 1.5]] {
                let [a, b] = model.predict(x);
                let [z] = reference.predict(x);
                close(a, z, 1e-5);
                close(b, -z, 1e-5);
                let [win, loss] = model.probabilities(x)?;
                close(win - loss, reference.predict_win_loss(x), 1e-5);
            }
        }
    }
    Ok(())
}

#[test]
fn imbalanced_classes_generalize_after_relabeling() -> Result<(), Error> {
    let rows = [
        ([1., -1., -1.], 0),
        ([1., -1.5, -0.5], 0),
        ([1., -1.25, -1.5], 0),
        ([1., -0.75, -1.25], 0),
        ([1., 1.5, -1.], 1),
        ([1., 1., -1.5], 1),
        ([1., 0., 2.], 2),
    ];
    let classes = [2, 0, 1];
    let hard = Linear::<3, 3>::fit_classifier(rows, 0.25)?;
    let soft = Linear::fit_softmax(
        rows.map(|(x, y)| (x, classes.map(|k| f64::from(k == y)))),
        0.25,
    )?;
    for (x, label) in [
        ([1., -1., -0.75], 0),
        ([1., 1.25, -1.25], 1),
        ([1., 0.125, 1.75], 2),
    ] {
        let p = hard.probabilities(x)?;
        assert!(p[label] > 0.5, "{p:?}");
        for (actual, expected) in soft
            .probabilities(x)?
            .into_iter()
            .zip(classes.map(|k| p[k]))
        {
            close(actual, expected, 1e-5);
        }
    }
    Ok(())
}

#[test]
fn an_unobserved_class_still_contributes_to_the_normalizer() -> Result<(), Error> {
    let labels = [0, 0, 1, 0, 0, 0];
    let penalty = 0.5;
    let model = Linear::<1, 3>::fit_classifier(labels.map(|y| ([1.], y)), penalty)?;
    let p = model.probabilities([1.])?;
    assert!(p[0] > p[1] && p[1] > p[2] && p[2] > 0., "{p:?}");
    for (k, count) in [5., 1., 0.].into_iter().enumerate() {
        let predicted = labels.len() as f64 * p[k];
        close(predicted + penalty * model.weights()[0][k], count, 1e-5);
    }
    Ok(())
}

#[test]
fn probability_normalization_handles_large_common_offsets() -> Result<(), Error> {
    let model = Linear::from_weights([[1001., 1000., 999.]])?;
    for x in [-1., 0., 1.] {
        let p = model.probabilities([x])?;
        close(p.iter().sum(), 1., 1e-14);
        close(p[0] / p[1], x.exp(), 1e-14);
        close(p[2] / p[1], (-x).exp(), 1e-14);
    }
    assert_eq!(model.probabilities([f64::NAN]), Err(Error::NonFinite));
    Ok(())
}

#[test]
fn reject_invalid_training_rows_and_penalties() {
    type Model = Linear<1, 3>;
    assert_eq!(Model::fit_classifier([], 1.), Err(Error::Empty));
    assert_eq!(Model::fit_softmax([], 1.), Err(Error::Empty));
    assert_eq!(
        Linear::<0, 2>::fit_classifier([([], 0)], 1.),
        Err(Error::Dimensions)
    );
    assert_eq!(
        Linear::<1, 0>::fit_softmax([([1.], [])], 1.),
        Err(Error::Dimensions)
    );
    let first = ([1.], 0);
    for penalty in [0., -1., f64::INFINITY, f64::NAN] {
        assert_eq!(Model::fit_classifier([first], penalty), Err(Error::Penalty));
        assert_eq!(
            Model::fit_softmax([([1.], [f64::NAN; 3])], penalty),
            Err(Error::Penalty)
        );
    }
    assert_eq!(
        Model::fit_classifier([first, ([1.], 3)], 1.),
        Err(Error::Dimensions)
    );
    assert_eq!(
        Model::fit_classifier([first, ([f64::INFINITY], 1)], 1.),
        Err(Error::NonFinite)
    );
    for (bad, error) in [
        ([0.; 3], Error::Policy),
        ([1., -0.5, 2.], Error::Policy),
        ([1., f64::NAN, 0.], Error::NonFinite),
        ([-1., f64::NAN, 1.], Error::NonFinite),
    ] {
        assert_eq!(
            Model::fit_softmax([([1.], [1.; 3]), ([0.], bad)], 1.),
            Err(error)
        );
    }
}

// A limited-memory nonlinear conjugate gradient fit exhausted 512 steps on these correlated features. Verify the full gradient independently.
#[test]
fn scaled_soft_targets_reach_a_stationary_point() -> Result<(), Error> {
    fn z(i: usize, j: usize) -> f64 {
        (((i + 1) * (j + 1) * (i + 2 * j + 1) % 61) as f64 - 30.) / 16.
    }

    let teacher = Linear::<6, 5>::from_weights(std::array::from_fn(|j| {
        std::array::from_fn(|k| z(32 + k, j))
    }))?;
    let mut rows = Vec::new();
    for i in 0..32 {
        let x = std::array::from_fn(|j| {
            if j == 0 {
                1.
            } else {
                (z(i, j) + z(i, 0)) * (1_usize << j) as f64 / 4.
            }
        });
        rows.push((x, teacher.probabilities(x)?));
    }

    let penalty = 1e-3;
    let model = Linear::fit_softmax(rows.iter().copied(), penalty)?;
    let mut gradient = model.weights().map(|row| row.map(|w| penalty * w));
    let mut loss = 0.5 * penalty * squared_norm(&model);
    for (x, target) in rows {
        let p = model.probabilities(x)?;
        for (column, (q, prob)) in target.into_iter().zip(p).enumerate() {
            loss -= q * prob.ln();
            for (g, feature) in gradient.iter_mut().zip(x) {
                g[column] += feature * (prob - q);
            }
        }
    }
    let norm2 = gradient.iter().flatten().map(|x| x * x).sum::<f64>();
    // Independent dense Newton reference on the expanded class coordinates.
    close(loss, 4.345418933156956, 1e-10);
    assert!(norm2 <= 2. * penalty * 1e-12 * (1. + loss));
    Ok(())
}
