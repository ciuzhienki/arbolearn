use super::*;

#[test]
fn backtrack_past_roundoff_at_the_minimum() -> Result<(), Error> {
    for n in 1..=20 {
        let row = PriorExample {
            scores: &[[0.], [1.]],
            prior: &[1.; 2],
            target: &[1., f64::from(n)],
        };
        let model = Linear::fit_policy(&[row], 1.)?;
        let [w] = model.predict([1.]);
        assert!((w + 1. / (1. + (-w).exp()) - f64::from(n) / f64::from(n + 1)).abs() < 1e-8);
    }
    Ok(())
}

#[test]
fn strongly_opposed_prior_can_take_a_short_first_step() -> Result<(), Error> {
    for (x, penalty) in [(1e7, 1e-6), (1., 1e-20)] {
        let row = PriorExample {
            scores: &[[0.], [x]],
            prior: &[1., 1e-30],
            target: &[0., 1.],
        };
        let model = Linear::fit_policy(&[row], penalty)?;
        let mut p = [0.; 2];
        model.write_policy(row.scores, row.prior, &mut p)?;
        assert!(p[1] > 1. - 1e-10);
    }
    Ok(())
}

#[test]
fn fit_and_play_share_the_root_prior() -> Result<(), Error> {
    let row = PriorExample {
        scores: &[[0.], [1.], [-1.]],
        prior: &[2., 1., 0.],
        target: &[1., 3., 0.],
    };
    let mut policy = [0.; 3];
    for penalty in [0.001, 0.25, 10.] {
        let model = Linear::fit_policy(&[row], penalty)?;
        let [w] = model.predict([1.]);
        model.write_policy(row.scores, row.prior, &mut policy)?;
        assert_eq!(policy[2], 0.);
        let p = w.exp() / (2. + w.exp());
        assert!((policy[1] - p).abs() < 1e-14);
        assert!((p - 0.75 + penalty * w).abs() < 1e-8);
    }
    let scalar = PriorExample {
        scores: &[0., 1., -1.],
        prior: row.prior,
        target: row.target,
    };
    let beta = PriorUpdate::fit_temperature(&[scalar], 5.)
        .unwrap()
        .inverse_temperature;
    let fit = Linear::fit_policy(&[row], 1e-10)?;
    assert!((fit.predict([1.])[0] - beta).abs() < 1e-8);
    Ok(())
}

#[test]
fn solve_every_gradient_on_ragged_roots() -> Result<(), Error> {
    let a = PriorExample {
        scores: &[[0., -1., 5.], [1., -1., 5.], [3., 2., 5.]],
        prior: &[1., 1., 1.],
        target: &[0., 4., 1.],
    };
    let b = PriorExample {
        scores: &[[0., 1., 8.], [2., 7., 8.]],
        prior: &[7., 1.],
        target: &[1., 2.],
    };
    for penalty in [1e-5, 0.25, 30.] {
        let fit = Linear::fit_policy(&[a, b], penalty)?;
        assert_eq!(fit.weights()[2], [0.]);
        let mut g = fit.weights().map(|[v]| v * penalty);
        for row in [a, b] {
            let mut p = vec![0.; row.scores.len()];
            fit.write_policy(row.scores, row.prior, &mut p)?;
            let total: f64 = row.target.iter().sum();
            for ((x, y), prediction) in row.scores.iter().zip(row.target).zip(p) {
                for (g, x) in g.iter_mut().zip(x) {
                    *g += (prediction - y / total) * x;
                }
            }
        }
        assert!(g.iter().all(|v| v.abs() < 1e-7), "{g:?}");
    }
    Ok(())
}

#[test]
fn fixed_features_and_masked_slots_do_not_move_the_fit() -> Result<(), Error> {
    let af = f64::MAX;
    let a = PriorExample {
        scores: &[[0.], [2.]],
        prior: &[1., 3.],
        target: &[1., 0.],
    };
    let b = PriorExample {
        scores: &[[22.], [24.], [-af]],
        prior: &[0.25, 0.75, 0.],
        target: &[af, 0., 0.],
    };
    let c = PriorExample {
        scores: &[[af]],
        prior: &[af],
        target: &[af],
    };
    assert_eq!(
        Linear::fit_policy(&[a], 0.25)?,
        Linear::fit_policy(&[c, b], 0.25)?
    );
    let d = PriorExample {
        prior: &[f64::from_bits(1), af],
        ..a
    };
    let fit = Linear::fit_policy(&[d], 0.001)?;
    let mut p = [0.; 2];
    fit.write_policy(d.scores, d.prior, &mut p)?;
    assert!((p[1] + 0.0005 * fit.predict([1.])[0]).abs() < 1e-7);
    Ok(())
}

#[test]
fn invalid_or_unsupported_teachers_are_rejected() {
    let row = PriorExample {
        scores: &[[1.], [2.]],
        prior: &[2., 0.],
        target: &[1., 0.],
    };
    for (bad, error) in [
        (
            PriorExample {
                target: &[1., 1.],
                ..row
            },
            Error::Policy,
        ),
        (
            PriorExample {
                prior: &[1., -1.],
                ..row
            },
            Error::Policy,
        ),
        (
            PriorExample {
                scores: &[[0.], [f64::NAN]],
                ..row
            },
            Error::NonFinite,
        ),
        (
            PriorExample {
                prior: &[1.],
                ..row
            },
            Error::Dimensions,
        ),
        (
            PriorExample {
                target: &[0., 0.],
                ..row
            },
            Error::Policy,
        ),
    ] {
        assert_eq!(Linear::fit_policy(&[row, bad], 1.), Err(error));
    }
    assert_eq!(Linear::<1, 1>::fit_policy(&[], 1.), Err(Error::Empty));
    assert_eq!(Linear::fit_policy(&[row], 0.), Err(Error::Penalty));
    assert_eq!(Linear::<0, 1>::fit_policy(&[], 1.), Err(Error::Dimensions));
}

#[test]
fn ragged_uniform_fits_match_the_same_explicit_priors() -> Result<(), Error> {
    let scores = [[1., 0.], [0., 1.], [-1., 0.]];
    let target = [1., 0., 3.];
    let full = PriorExample {
        scores: &scores,
        prior: &[1.; 3],
        target: &target,
    };
    let short = PriorExample {
        scores: &scores[..2],
        prior: &[1.; 2],
        target: &target[..2],
    };
    let expected = Linear::fit_policy(&[full, short], 0.4)?;
    let data = [full, short].map(|row| row.scores.iter().copied().zip(row.target.iter().copied()));
    assert_eq!(Linear::fit_uniform_policy(data, 0.4)?, expected);
    assert_eq!(
        Linear::fit_uniform_policy([[([0.], 0.)]], 1.),
        Err(Error::Policy)
    );
    Ok(())
}

#[test]
fn fitted_policy_uses_the_same_updates_as_a_root_with_fixed_scores() -> Result<(), Error> {
    let row = PriorExample {
        scores: &[[1., 0.], [0., 1.], [1., -2.], [7., 1.]],
        prior: &[2., 5., 1., 0.],
        target: &[5., 2., 0., 0.],
    };
    let model = Linear::fit_policy(&[row], 0.25)?;
    let scores: Vec<_> = row.scores.iter().map(|&x| model.predict(x)[0]).collect();
    let mut out = [0.; 4];
    model.write_policy(row.scores, row.prior, &mut out)?;
    let default = out;
    for step in [
        PriorUpdate::new(0.),
        PriorUpdate::new(0.25),
        PriorUpdate::new(1.),
        PriorUpdate::new(4.).with_max_kl(0.02),
        PriorUpdate::reverse_kl(0.5),
        PriorUpdate::reverse_kl(2.).with_max_kl(0.1),
    ] {
        let mut expected = [0.; 4];
        step.write_targets(&scores, row.prior, &mut expected)
            .unwrap();
        model.write_policy_with(row.scores, row.prior, step, &mut out)?;
        assert_eq!(out[3], 0.);
        if step == PriorUpdate::new(1.) {
            assert_eq!(out, default);
        }
        for (a, b) in expected.into_iter().zip(out) {
            assert!(
                (a - b).abs() < 1e-14,
                "{step:?} expected {expected:?} got {out:?}"
            );
        }
    }
    assert_eq!(
        model.write_policy_with(row.scores, row.prior, PriorUpdate::new(-1.), &mut out),
        Err(Error::Policy)
    );
    Ok(())
}
