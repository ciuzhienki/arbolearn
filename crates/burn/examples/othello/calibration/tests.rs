use super::*;

#[test]
fn root_and_interior_use_distinct_mover_coordinates_and_support() -> Result<()> {
    let heads = Heads {
        interior_policy: None,
        policy: Some(Policy::Temperature(PriorUpdate::new(2.))),
        value: ValueMap::Affine([0.5, 0.25]),
        interior: ValueMap::Affine([4., -0.25]),
    };
    let mut state = Othello::from_parts(0, 0, 1, 0);
    let mut row = [Evaluated {
        actions: vec![1, 2, 3],
        priors: vec![0.25, 0., 0.75],
        value: ZeroSum(-0.5),
    }];
    heads.apply(false, &[&state], &mut row)?;
    let [root] = &row;
    assert_eq!(root.value.of(1), 0.5);
    assert_eq!(root.priors, [0.1, 0., 0.9]);
    state = Othello::from_parts(0, 0, 0, 0);
    heads.apply(true, &[&state], &mut row)?;
    let [child] = &row;
    assert_eq!(child.value.of(0), -1.);
    assert_eq!(child.priors, [0.1, 0., 0.9]);
    assert!(heads.apply(false, &[], &mut row).is_err());
    Ok(())
}

#[test]
fn validate_the_baseline_and_keep_following_flags() -> Result<()> {
    let args = ["--guard-draws", "0.95", "--value-errors"].map(String::from);
    assert_eq!(
        Fit::parse(&args)?,
        (Some(Fit::GuardDraws(0.95)), &args[2..])
    );
    let args = ["--guard-draws", "--readouts"].map(String::from);
    assert_eq!(Fit::parse(&args)?, (Some(Fit::GuardDraws(1.)), &args[1..]));
    for (flag, moves) in [("--fit-board", false), ("--fit-moves", true)] {
        let args = [flag, "--readouts"].map(String::from);
        assert_eq!(
            Fit::parse(&args)?,
            (Some(Fit::Board { ratio: None, moves }), &args[1..])
        );
        let args = [flag, "0", "--readouts"].map(String::from);
        assert_eq!(
            Fit::parse(&args)?,
            (
                Some(Fit::Board {
                    ratio: Some(0.),
                    moves
                }),
                &args[2..]
            )
        );
    }
    let args = ["--fit-win-loss", "0.85", "--readouts"].map(String::from);
    assert_eq!(
        Fit::parse(&args)?,
        (
            Some(Fit::WinLoss(Some(DrawLimit::Relative(0.85)))),
            &args[2..]
        )
    );
    let args = ["--fit-win-loss", "--value-errors"].map(String::from);
    assert_eq!(Fit::parse(&args)?, (Some(Fit::WinLoss(None)), &args[1..]));
    let args = ["--fit-replies", "0.85", "--readouts"].map(String::from);
    assert_eq!(
        Fit::parse(&args)?,
        (
            Some(Fit::Replies(Some(DrawLimit::Relative(0.85)))),
            &args[2..]
        )
    );
    for flag in [
        "--fit-replies",
        "--guard-draws",
        "--fit-board",
        "--fit-moves",
        "--fit-win-loss",
    ] {
        for s in ["-1", "NaN", "inf", "1.01", "invalid"] {
            assert!(Fit::parse(&[flag, s].map(String::from)).is_err());
        }
    }
    Ok(())
}

#[test]
fn preserve_draws_while_fitting_context() -> Result<()> {
    let prior = [0.25, 0.75];
    let example = |fit: Fit| -> Result<f64> {
        let state = Othello::new();
        let mut rows = fit.values(65);
        for _ in 0..64 {
            rows.record(&state, 0.2, &prior, 1.)?;
        }
        rows.record(&state, 0.2, &prior, 0.)?;
        rows.fit("root")?.predict(&state, 0.2, &prior)
    };
    assert!(example(Fit::Context)? > 0.9);
    assert!(example(Fit::GuardDraws(1.))?.abs() <= 0.2);
    assert!(example(Fit::WinLoss(None))? > 0.9);
    assert!(example(Fit::Replies(None))? > 0.9);
    for r in [0., 0.5, 0.9] {
        for signed in [Fit::Replies, Fit::WinLoss] {
            let v = example(signed(Some(DrawLimit::Rms(r))))?;
            assert!(v <= r && v >= r - 1e-8, "{r} {v}");
        }
        assert!(example(Fit::Replies(Some(DrawLimit::Relative(r))))?.abs() <= r * 0.2 + 1e-14);
        assert!(example(Fit::WinLoss(Some(DrawLimit::Relative(r))))?.abs() <= r * 0.2 + 1e-14);
        assert!(example(Fit::GuardDraws(r))?.abs() <= r * 0.2 + 1e-14);
    }
    assert!(
        example(Fit::Board {
            ratio: None,
            moves: true
        })? > 0.9
    );
    assert!(
        example(Fit::Board {
            ratio: Some(0.9),
            moves: false
        })?
        .abs()
            <= 0.18 + 1e-14
    );
    Ok(())
}

#[test]
fn concentration_is_scale_invariant_and_measured_before_temperature() -> Result<()> {
    assert!(features(0., &[0., 0.]).is_err());
    assert!(features(0., &[1., -0.5]).is_err());
    assert!(features(f64::NAN, &[1.]).is_err());
    let [_, _, _, concentration, ..] = features(1., &[0.5, 0.5])?;
    assert_eq!(concentration, 0.);
    assert_eq!(features(1., &[1., 3.])?, features(1., &[0.25, 0.75])?);
    let heads = Heads {
        interior_policy: None,
        policy: Some(Policy::Temperature(PriorUpdate::new(2.))),
        value: ValueMap::Context(1., [0., 0., 0., 1., 0., 0.]),
        interior: ValueMap::Affine([1., 0.]),
    };
    let state = Othello::from_parts(0, 0, 1, 0);
    let mut rows = [Evaluated {
        actions: vec![1, 2],
        priors: vec![0.25, 0.75],
        value: ZeroSum(0.),
    }];
    heads.apply(false, &[&state], &mut rows)?;
    let [row] = rows;
    assert_eq!(row.priors, [0.1, 0.9]);
    assert!((row.value.of(1) - 0.2).abs() < 1e-14);
    Ok(())
}

#[test]
fn calibrate_after_averaging_views_and_reuse_at_search() -> Result<()> {
    let cases = dataset(10, 78241)?;
    let (train, test) = cases.split_at(6);
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 478)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    let network = decisions::frozen(&agent)?;
    let (views, _) = Views::parse(&["--root-views".into(), "2".into()])?;
    let baseline = Heads::fit(&network, train, views, Fit::Affine)?;
    assert_eq!(baseline.value.weights().len(), 2);
    let heads = Heads::fit(&network, train, views, Fit::Context)?;
    assert_eq!(heads.value.weights().len(), 6);
    let calibrated = views.calibrated(&heads);
    assert_eq!(calibrated.count(), 2);
    assert_eq!(calibrated.below_root().count(), 1);
    let args = ["--readouts", "--value-errors", "--budgets", "1,4"].map(str::to_string);
    decisions::sweep(&agent, test, &args, None, calibrated)
}

#[test]
fn calibrated_moves_preserve_support_scale_and_orientation() -> Result<()> {
    use crate::symmetry::Symmetry;
    let board = Othello::new();
    let mut actions = Vec::new();
    board.legal_moves(&mut actions);
    let initial = Evaluated {
        actions,
        priors: vec![0.25, 0.5, 0., 0.25],
        value: ZeroSum(-0.25),
    };
    let mut examples = Vec::new();
    for _ in 0..16 {
        let mut row = board::Row::default();
        row.record(&board, &initial)?;
        examples.push((row, vec![1., 0., 0., 1.]));
    }
    let heads = Heads {
        interior_policy: None,
        value: ValueMap::Affine([1., 0.]),
        interior: ValueMap::Affine([0., 0.5]),
        policy: Some(Policy::Moves(board::train(&examples)?)),
    };
    let mut rows = [initial.clone()];
    heads.apply(false, &[&board], &mut rows)?;
    let [reference] = &rows;
    let [a, b, c, d] = reference.priors[..] else {
        return Err("missing moves".into());
    };
    assert!(a > b && a == d && c == 0.);
    assert!((a + b + c + d - 1.).abs() < 1e-6);
    for index in 0..8 {
        let symmetry = Symmetry::at(index, 0);
        let variant = symmetry.apply(board);
        let mut input = initial.clone();
        input.actions = input
            .actions
            .iter()
            .rev()
            .map(|&x| symmetry.action(x))
            .collect();
        input.priors = input.priors.iter().rev().map(|&p| p * 4.).collect();
        let mut batch = [input.clone()];
        heads.apply(false, &[&variant], &mut batch)?;
        let [mut result] = batch;
        result.priors.reverse();
        assert_eq!(result.priors, reference.priors);
        let mut interior = [input.clone()];
        heads.apply(true, &[&variant], &mut interior)?;
        let [result] = interior;
        assert_eq!(result.priors, input.priors);
        assert_eq!(result.value.of(variant.to_move()), 0.5);
    }
    Ok(())
}

#[test]
fn root_only_views_keep_the_interior_model_at_every_depth() -> Result<()> {
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 451)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, 0.001)?;
    let network = decisions::frozen(&agent)?;
    let cases = dataset(14, 771242)?;
    let (train, test) = cases.split_at(10);
    let (views, _) = Views::parse(&["--root-views".into(), "4".into()])?;
    let heads = Heads::fit(
        &network,
        train,
        views,
        Fit::Board {
            ratio: Some(0.9),
            moves: true,
        },
    )?;
    assert!(matches!(heads.policy, Some(Policy::Moves(_))));
    assert_eq!(heads.value.weights().len(), board::WIDTH);
    assert_eq!(heads.interior.weights().len(), board::WIDTH);
    let responses = Heads::fit(
        &network,
        train,
        views,
        Fit::Replies(Some(DrawLimit::Relative(0.9))),
    )?;
    assert!(matches!(responses.policy, Some(Policy::Replies(_))));
    assert_eq!(responses.value.weights().len(), replies::WIDTH * 2 + 4);
    assert_eq!(responses.interior.weights().len(), replies::WIDTH * 2 + 4);
    for heads in [heads, responses] {
        let calibrated = views.calibrated(&heads);
        let states = test.iter().map(|case| &case.root.state).collect::<Vec<_>>();
        let mut expected = views.predict(&network, &states)?;
        heads.apply(false, &states, &mut expected)?;
        assert_eq!(calibrated.predict(&network, &states)?, expected);
        let mut expected = network.predict(&states)?;
        heads.apply(true, &states, &mut expected)?;
        let mut interior = calibrated;
        for _ in 0..3 {
            interior = interior.below_root();
            assert_eq!(interior.count(), 1);
            assert_eq!(interior.predict(&network, &states)?, expected);
        }
    }
    Ok(())
}

#[test]
fn interior_prior_needs_a_fit_and_a_fraction() -> Result<()> {
    let args = ["--fit-heads", "--interior-prior", "0.75", "--readouts"].map(String::from);
    let (settings, rest) = Settings::parse(&args)?;
    assert_eq!(
        settings,
        Some(Settings {
            fit: Fit::Affine,
            interior_prior: 0.75
        })
    );
    assert_eq!(rest, &args[3..]);
    assert!(Settings::parse(&args[1..]).is_err());
    assert!(Settings::parse(&args[..2]).is_err());
    for bad in ["NaN", "-0.1", "1.01", "inf"] {
        assert!(
            Settings::parse(&["--fit-replies", "--interior-prior", bad].map(String::from)).is_err()
        );
    }
    Ok(())
}

#[test]
fn interior_prior_preserves_mask_and_uses_original_prior_for_value() -> Result<()> {
    let mut heads = Heads {
        policy: None,
        interior_policy: Some((Policy::Temperature(PriorUpdate::new(3.)), 0.5)),
        value: ValueMap::Affine([1., 0.]),
        interior: ValueMap::Context(1., [0., 0., 0., 1., 0., 0.]),
    };
    let state = Othello::new();
    let original = Evaluated {
        actions: vec![1, 2, 3],
        priors: vec![0.25, 0., 0.75],
        value: ZeroSum(0.),
    };
    let mut row = [original.clone()];
    heads.apply(false, &[&state], &mut row)?;
    assert_eq!(row[0], original);
    heads.apply(true, &[&state], &mut row)?;
    assert_eq!(row[0].priors, [0.1, 0., 0.9]);
    heads.interior_policy = None;
    let mut raw = [original];
    heads.apply(true, &[&state], &mut raw)?;
    assert_eq!(row[0].value, raw[0].value);
    Ok(())
}

#[test]
fn interior_prior_fits_labelled_decisions_with_the_interior_view_count() -> Result<()> {
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 1305)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, 0.001)?;
    let network = decisions::frozen(&agent)?;
    let cases = dataset(15, 427115)?;
    let (train, test) = cases.split_at(11);
    let fit = Fit::Replies(None);
    let settings = Settings {
        fit,
        interior_prior: 1.,
    };
    let (multiple, _) = Views::parse(&["--root-views".into(), "4".into()])?;
    for views in [Views::default(), multiple] {
        let base = Heads::fit(&network, train, views, fit)?;
        let same = Heads::fit(&network, train, views.below_root(), fit)?;
        let calibrated = Heads::fit(&network, train, views, settings)?;
        let states = test.iter().map(|case| &case.root.state).collect::<Vec<_>>();
        let root = views.calibrated(&calibrated).predict(&network, &states)?;
        assert_eq!(root, views.calibrated(&base).predict(&network, &states)?);
        let actual = views
            .below_root()
            .calibrated(&calibrated)
            .predict(&network, &states)?;
        let raw = views
            .below_root()
            .calibrated(&base)
            .predict(&network, &states)?;
        let mut reference = views.below_root().predict(&network, &states)?;
        same.apply(false, &states, &mut reference)?;
        assert!(actual.iter().zip(&raw).any(|(a, b)| a.priors != b.priors));
        for ((a, b), c) in actual.iter().zip(&raw).zip(&reference) {
            assert_eq!(a.priors, c.priors);
            assert_eq!(a.value, b.value);
        }
    }
    Ok(())
}

#[test]
fn absolute_draw_limit_is_unambiguous_and_bounded() -> Result<()> {
    for (flag, fit) in [
        ("--fit-win-loss", Fit::WinLoss as fn(_) -> _),
        ("--fit-replies", Fit::Replies),
    ] {
        let args = [flag, "--draw-rms", "0.45", "--value-errors"].map(String::from);
        assert_eq!(
            Fit::parse(&args)?,
            (Some(fit(Some(DrawLimit::Rms(0.45)))), &args[3..])
        );
        for invalid in ["NaN", "-1", "1.01", "inf", "--value-errors"] {
            assert!(Fit::parse(&[flag, "--draw-rms", invalid].map(String::from)).is_err());
        }
        assert!(Fit::parse(&[flag, "--draw-rms"].map(String::from)).is_err());
    }
    assert!(Fit::parse(&["--fit-moves", "--draw-rms", "0.3"].map(String::from)).is_err());
    Ok(())
}
