//! Test learned coefficients, exact controls, and numerical failures in simulated transitions.

use arbolearn::rl::linear::Linear;
use arbolearn_device::{Config, Error, Prediction, Recurrent, Root, nn::Affine};

#[test]
fn ridge_predictions_and_tree_backup_use_the_same_parameter_layout() {
    let prices = [-2., -1., 0., 1., 2., 4.];
    let wait = Linear::fit(prices.map(|x| ([x, 1.], [x + 1., 0.])), 1e-9).unwrap();
    let sell = Linear::fit(prices.map(|x| ([x, 1.], [0., x])), 1e-9).unwrap();
    let head = Linear::fit(prices.map(|x| ([x, 1.], [0., 0., x])), 1e-9).unwrap();
    let weights = [wait.weights().as_flattened(), sell.weights().as_flattened()].concat();
    let states = [[1.], [8.]];
    let model = Recurrent::from_affine(
        &states,
        &weights,
        &[0.75, 0.],
        head.weights().as_flattened(),
    )
    .unwrap();
    let roots = [Root::new(0), Root::new(1)];
    let config = Config {
        budget: 2,
        max_depth: Some(1),
        ..Config::default()
    };
    let actual = model.search(&roots, config).unwrap();
    assert_eq!((actual[0].action, actual[1].action), (Some(0), Some(1)));
    for ([x], out) in states.into_iter().zip(&actual) {
        let [y, r] = wait.predict([x, 1.]);
        let [_, _, v] = head.predict([y, 1.]);
        let [_, price] = sell.predict([x, 1.]);
        assert_eq!(out.visits, [1, 1]);
        assert_eq!(out.qvalues, [vec![r + 0.75 * v], vec![price]]);
    }
    #[cfg(feature = "cuda")]
    for (a, b) in actual
        .iter()
        .zip(model.cuda(0).search(&roots, config).unwrap())
    {
        assert_eq!((a.action, &a.visits), (b.action, &b.visits));
        for (x, y) in a.qvalues.iter().flatten().zip(b.qvalues.iter().flatten()) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}

#[test]
fn malformed_shapes_and_nonfinite_coefficients_fail_before_search() {
    let build = |inputs: &[&[f64]], weights: &[f64], discounts: &[f64], head: &[f64]| {
        Recurrent::from_affine(inputs, weights, discounts, head).err()
    };
    let zero = [0.; 4];
    let w = &zero;
    let input: &[&[f64]] = &[&[1.]];
    for states in [&[][..], &[&[][..]][..]] {
        assert_eq!(build(states, w, &[1.], w), Some(Error::Dimensions));
    }
    for discounts in [&[][..], &[0.5, 0.5][..]] {
        assert_eq!(build(input, w, discounts, w), Some(Error::Dimensions));
    }
    for bad in [&[][..], &[1.; 3][..], &[1.; 5][..]] {
        assert_eq!(build(input, bad, &[0.5], w), Some(Error::Dimensions));
        assert_eq!(build(input, w, &[0.5], bad), Some(Error::Dimensions));
    }
    for d in [f64::NAN, f64::INFINITY, -0.1, 1.01] {
        assert_eq!(build(input, w, &[d], w), Some(Error::Config));
    }
    assert_eq!(build(input, &[f64::NAN; 4], &[0.], w), Some(Error::Config));
    assert_eq!(
        build(input, w, &[1.], &[f64::INFINITY; 4]),
        Some(Error::Config)
    );
    assert_eq!(
        build(&[&[1.], &[1., 2.]], w, &[1.], w),
        Some(Error::Model { state: 1 })
    );
    assert_eq!(
        build(&[&[f64::MAX]], w, &[1.], &[2.; 4]),
        Some(Error::Model { state: 0 })
    );
}

#[test]
fn a_terminal_edge_only_requires_a_representable_reward() {
    let roots = [Root::new(0), Root::new(1)];
    let config = Config {
        budget: 1,
        search_single_action: true,
        ..Config::default()
    };
    for (weights, head, discount, bad) in [
        ([2., 0., 0., 7.], [0.; 4], 0., false),
        ([2., 0., 0., 7.], [0.; 4], 1., true),
        // The successor itself is finite, but its logit is not.
        ([1.5, 0., 0., 7.], [1.5, 0., 0., 0.], 1., true),
        ([0., 2., 0., 7.], [0.; 4], 0., true),
        ([1., 0., 1e308, 0.], [1., 0., 1e307, 0.], 1., true),
    ] {
        let model = Recurrent::from_affine(&[[0.], [1e308]], &weights, &[discount], &head).unwrap();
        let cpu = model.search(&roots, config);
        if bad {
            assert_eq!(cpu, Err(Error::Transition { row: 1 }));
        } else {
            assert_eq!(cpu.as_ref().unwrap()[1].qvalues, [vec![7.]]);
        }
        #[cfg(feature = "cuda")]
        for device in [model.cuda(0), model.cuda(0).with_warp_dynamics()] {
            assert_eq!(cpu, device.search(&roots, config));
        }
    }
}

#[test]
fn raw_constructor_cannot_bypass_kernel_shape_checks() {
    let initial = [Prediction {
        state: vec![1.],
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![Some(1.); 2],
    }];
    for n in (0..=21).filter(|&n| n != 16) {
        let model = Recurrent::<Affine>::new(&initial, vec![0.; n]).unwrap();
        let config = Config {
            budget: 1,
            ..Config::default()
        };
        let roots = [Root::new(0)];
        let error = Err(Error::Transition { row: 0 });
        assert_eq!(model.search(&roots, config), error);
        #[cfg(feature = "cuda")]
        for device in [model.cuda(0), model.cuda(0).with_warp_dynamics()] {
            assert_eq!(device.search(&roots, config), error);
        }
    }
}

#[test]
fn nonfinite_outputs_in_later_stripes_report_the_original_row() {
    let roots = [Root::new(0), Root::new(1), Root::new(0)];
    let config = Config {
        budget: 1,
        max_depth: Some(1),
        ..Config::default()
    };
    // Keep the initial head finite. Only the second state and its first
    // transition activate the nonzero coefficient in the last hidden row.
    let actions = 5;
    for d in [33, 129] {
        let n = d + 1;
        let mut states = [vec![0.; d], vec![0.; d]];
        states[1][0] = 2.;
        for overflow in ["child", "reward", "logit", "value"] {
            let mut step = vec![0.; n * n];
            let mut head = vec![0.; n * (actions + 1)];
            let last = (d - 1) * (actions + 1);
            step[d - 1] = 1.;
            match overflow {
                "child" => step[d - 1] = f64::MAX,
                "reward" => step[d] = f64::MAX,
                "logit" => head[last + actions - 1] = f64::MAX,
                _ => head[last + actions] = f64::MAX,
            }
            for discount in [1., 0.] {
                let model = Recurrent::from_affine(
                    &states,
                    &step.repeat(actions),
                    &vec![discount; actions],
                    &head,
                )
                .unwrap();
                let cpu = model.search(&roots, config);
                if discount == 0. && overflow != "reward" {
                    assert!(cpu.is_ok(), "{overflow} at width {d}");
                } else {
                    assert_eq!(
                        cpu,
                        Err(Error::Transition { row: 1 }),
                        "{overflow} at width {d}"
                    );
                }
                #[cfg(feature = "cuda")]
                for device in [model.cuda(0), model.cuda(0).with_warp_dynamics()] {
                    assert_eq!(
                        device.search(&roots, config),
                        cpu,
                        "{overflow} at width {d}"
                    );
                }
            }
        }
    }
}

#[test]
fn off_diagonal_dynamics_overturn_the_first_visit() {
    let step = [1., 2., 0.5, -2., 0.5, -0.5, 1., -1., 0.5];
    let stop = [0., 0., -1.5, 0., 0., 1., 0., 0., 0.5];
    let head = [-0.25, 0.25, 2., 0.5, 0.25, 1., 0.5, 0.25, 0.5];
    let model = Recurrent::from_affine(
        &[[2., 1.], [1., 3.]],
        &[step, stop].concat(),
        &[0.5, 0.],
        &head,
    )
    .unwrap();
    let roots = [Root::new(0), Root::new(1)];
    let cfg = Config {
        budget: 1,
        max_depth: Some(1),
        ..Config::default()
    };
    let first = model.search(&roots, cfg).unwrap();
    assert_eq!(first[0].visits, [0, 1]);
    assert_eq!(first[1].visits, [1, 0]);
    // Live successors are (1, 3.5) and (-4, 2.5), with values 6 and -5.
    let check = |out: &[arbolearn_device::Outcome]| {
        assert_eq!(out[0].qvalues, [vec![4.], vec![-1.5]]);
        assert_eq!(out[1].qvalues, [vec![-3.], vec![2.]]);
        assert_eq!((out[0].action, out[1].action), (Some(0), Some(1)));
    };
    let full = Config { budget: 16, ..cfg };
    check(&model.search(&roots, full).unwrap());
    #[cfg(feature = "cuda")]
    check(&model.cuda(0).search(&roots, full).unwrap());
}

#[test]
fn revalue_an_affine_chain_without_its_network_or_latent_states() {
    use arbolearn::root::Rule;
    let input = [[1.], [2.]];
    let model =
        Recurrent::from_affine(&input, &[1., 1., 0., 0.], &[0.5], &[0., 10., 0., 0.]).unwrap();
    let roots: Vec<_> = (0..67).map(|i| Root::new(i % 2)).collect();
    let cfg = Config {
        budget: 32,
        max_depth: Some(4),
        search_single_action: true,
        ..Config::default()
    };
    let report = model.search_columns(&roots, cfg, 2).unwrap();
    let mut forest = model.search_forest(&roots, cfg, 1).unwrap();
    #[cfg(feature = "cuda")]
    let mut device = model.cuda(0).search_forest(&roots, cfg).unwrap();
    drop(model);
    let expected: Vec<f64> = (0..67).map(|row| 2.5 * input[row % 2][0]).collect();
    assert_ne!(report.qvalues, expected);
    assert_eq!(forest.columns(), &report);
    for rule in [Rule::GREEDY, Rule::Visits] {
        let scores = forest.revalue_parallel(0, rule, 3).unwrap();
        assert_eq!(scores.scores, expected);
        #[cfg(feature = "cuda")]
        assert_eq!(
            device
                .revalue(0, rule)
                .unwrap()
                .values(Rule::Visits)
                .unwrap(),
            expected
        );
    }
}

#[path = "affine/host.rs"]
mod host;
