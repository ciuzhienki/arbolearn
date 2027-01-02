//! Check the residuals of shared and independent value predictions.
use arbolearn::utility::Backup;
use arbolearn_device::{Error, TraceColumns, VTraceColumns};

#[test]
fn shared_predictions_keep_the_same_residual_in_and_between_tiles() -> Result<(), Error> {
    let v = 0.3_f64;
    let lambda = 0.1_f64;
    let expected = Backup::from_target(v, v, lambda).reward;
    assert_eq!(expected, 0.27);
    assert_ne!(expected, (-lambda).mul_add(v, v));
    // Each live edge leads to a zero payoff. An odd length leaves a
    // scalar step before the eight-step CUDA tiles. The largest case
    // can also upload the three-plane layout with a shared baseline.
    for lanes in [1, 3, 4, 8, 16] {
        let n = lanes * 257;
        let r = vec![0.; n];
        let d = (0..n)
            .map(|i| f64::from(i + lanes < n && (i / lanes).is_multiple_of(2)))
            .collect::<Vec<_>>();
        let values = vec![v; n];
        let columns = VTraceColumns {
            lanes,
            rewards: &r,
            discounts: &d,
            values: &values,
            next_values: &values,
            target: None,
            behavior: None,
            cuts: None,
        };
        let reference = d.iter().map(|&x| x * expected).collect::<Vec<_>>();
        let frozen = columns.prepare()?;
        assert_eq!(columns.run(1., lambda)?, reference);
        assert_eq!(frozen.run(1., lambda)?, reference);
        #[cfg(feature = "cuda")]
        if lanes == 16 {
            let pool = arbolearn_device::cuda::RootStaging::new(0, 4 << 20);
            let mut compact = pool.upload_state_traces(&columns, |x| *x, |x| *x)?;
            assert_eq!(compact.input_bytes(), 3 * n * size_of::<f64>());
            assert_eq!(compact.run(1., lambda)?, reference);
            assert_eq!(frozen.cuda(0).run(1., lambda)?, reference);
        }
    }
    Ok(())
}

#[test]
fn independent_action_estimates_and_final_bootstraps_keep_small_residuals() -> Result<(), Error> {
    let eps = f64::EPSILON;
    let last = -(eps * eps);
    let correction = (-0.9_f64).mul_add(0.3, 0.27);
    assert!(correction > 0.);
    assert_eq!(0.27 - 0.9 * 0.3, 0.);
    for lanes in [1, 3, 4, 8, 17] {
        let pair = |x, y| [vec![x; lanes], vec![y; lanes]].concat();
        let columns = TraceColumns {
            lanes,
            rewards: &pair(0., -1.),
            discounts: &pair(1., 1. - eps),
            values: &pair(0.27, 1. + eps),
            q: &vec![0.3; lanes],
            target: &vec![0.9; lanes],
            behavior: None,
        };
        let expected = pair(0.9_f64.mul_add(last, correction), last);
        assert_eq!(columns.run(1., 1.)?, expected);
        let frozen = columns.prepare()?;
        assert_eq!(frozen.run(1., 1.)?, expected);
        #[cfg(feature = "cuda")]
        if lanes == 17 {
            assert_eq!(frozen.cuda(0).run(1., 1.)?, expected);
        }
    }
    Ok(())
}

#[test]
fn cancelling_rewards_and_exact_successor_predictions_share_a_vector() -> Result<(), Error> {
    // The first and third lanes need the correction's low word. The
    // second is additive. The fourth cancels G - Q before scaling.
    let cases = [
        (-0.25, 0.84875, 1., 1., 0.),
        (0.25, 1., 0.3, 0.3, 0.),
        (1.5, 0.97, -2., 2., 0.),
        (-0.25, 0.84875, 1., 1., 1.),
    ];
    let lambda = 0.415;
    let reference = cases.map(|(reward, discount, v, q, g)| {
        let step = Backup { reward, discount };
        if g == q {
            step.apply(v)
        } else {
            step.then_target(v, q, lambda).apply(g)
        }
    });
    let [first, _, third, _] = reference;
    assert_eq!(first, 0.24651875);
    assert_ne!(first, 0.84875_f64.mul_add(1. - lambda, -0.25));
    assert_ne!(third, 0.97_f64.mul_add((-lambda).mul_add(2., -2.), 1.5));
    for lanes in [1, 3, 4, 8, 17, 64] {
        let row = |x: [f64; 4]| x.into_iter().cycle().take(lanes).collect::<Vec<_>>();
        let last = row(cases.map(|x| x.4));
        let expected = [row(reference), last.clone()].concat();
        let columns = VTraceColumns {
            lanes,
            rewards: &[row(cases.map(|x| x.0)), last].concat(),
            discounts: &[row(cases.map(|x| x.1)), vec![0.; lanes]].concat(),
            values: &[vec![0.; lanes], row(cases.map(|x| x.3))].concat(),
            next_values: &[row(cases.map(|x| x.2)), vec![0.; lanes]].concat(),
            target: None,
            behavior: None,
            cuts: None,
        };
        let frozen = columns.prepare()?;
        assert_eq!(columns.run(1., lambda)?, expected);
        assert_eq!(frozen.run(1., lambda)?, expected);
        #[cfg(feature = "cuda")]
        if lanes == 64 {
            assert_eq!(frozen.cuda(0).run(1., lambda)?, expected);
        }
    }
    Ok(())
}
