use super::*;

#[test]
fn a_compact_path_reuses_the_predictions_across_decisions() {
    let r = [1., 2., 4., 5.];
    let d = [1., 0., 0., 1.];
    let path = [3., 2., 6., 7., f64::NAN, -8.];
    let data = VTraceColumns::from_path(2, &r, &d, &path).unwrap();
    assert_eq!(data.values.as_ptr(), path.as_ptr());
    assert_eq!(data.next_values.as_ptr(), path[2..].as_ptr());
    let values = vec![3., 2., 4., 1.];
    let deltas = vec![0., 0., -2., -6.];
    assert_eq!(data.run(0.5, 1.).unwrap(), values);
    assert_eq!(data.advantages(0.5, 1.).unwrap(), deltas);
    assert_eq!(data.prepare().unwrap().run(0.5, 1.).unwrap(), values);
    let off = VTraceColumns {
        target: Some(&[0.25; 4]),
        behavior: Some(&[0.5; 4]),
        cuts: Some(&[true, false, false, false]),
        ..data
    };
    assert_eq!(off.run(0.5, 1.).unwrap(), [3.5, 2., 5., 4.]);
    assert_eq!(off.advantages(0.5, 1.).unwrap(), [0.5, 0., -1., -3.]);
    let invalid = VTraceColumns::from_path(2, &r, &[1.; 4], &path).unwrap();
    assert!(matches!(
        invalid.run(0.5, 1.),
        Err(Error::Transition { row: 2 })
    ));
}

#[test]
fn a_compact_path_requires_exactly_one_extra_row() {
    let r = [1_f32, 2., 3., 4.];
    let path = [1_f32; 6];
    for input in [
        VTraceColumns::from_path(2, &r, &r, &path[..5]),
        VTraceColumns::from_path(1, &r, &r, &path),
        VTraceColumns::from_path(2, &r, &r[..3], &path),
        VTraceColumns::from_path(2, &r[..3], &r[..3], &path[..5]),
        VTraceColumns::from_path(0, &r, &r, &r),
        VTraceColumns::from_path(2, &[], &[], &path[..2]),
    ] {
        assert!(matches!(input, Err(Error::Dimensions)));
    }
}

#[test]
fn on_policy_and_unit_ratios_keep_identical_returns_across_lane_widths() {
    for lanes in [8, 16, 24, 32, 128] {
        compare_ratios(lanes);
    }
}

fn compare_ratios(lanes: usize) {
    let n = lanes * 257;
    let rewards: Vec<_> = (0..n).map(|i| [1., -0., -3., 0.125][i % 4]).collect();
    let values: Vec<_> = (0..n)
        .map(|i| [1e18, 0., -0., 11. / 7., -1., 1.][i % 6])
        .collect();
    let mut next = values.clone();
    next.rotate_left(lanes);
    let mut cuts = vec![false; n];
    cuts[n - lanes..].fill(true);
    let probs = vec![0.75; n];
    let compare = |d: &[f64], c: &[f64], gamma: f64, lambda: f64, cuts: Option<&[bool]>| {
        let input = VTraceColumns {
            lanes,
            rewards: &rewards,
            values: &values,
            next_values: c,
            discounts: d,
            cuts,
            target: None,
            behavior: None,
        };
        let unit = VTraceColumns {
            target: Some(&probs),
            behavior: Some(&probs),
            ..input
        };
        let bits = |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        assert_eq!(
            input.run(gamma, lambda).map(bits),
            unit.run(gamma, lambda).map(bits)
        );
        let expected = unit.advantages(gamma, lambda).map(bits);
        assert_eq!(input.advantages(gamma, lambda).map(bits), expected);
    };
    let check = |d: &[f64], c: &[f64], gamma, lambda| compare(d, c, gamma, lambda, Some(&cuts));
    let mut interrupted = cuts.clone();
    let mut live = vec![0.9; n];
    let mut before_reset = next.clone();
    for i in (0..n).step_by(41) {
        live[i] = 0.;
        before_reset[i] = f64::NAN;
    }
    for i in (3..n).step_by(37) {
        interrupted[i] = true;
        before_reset[i] = -13.;
    }
    for (gamma, lambda) in [(1., 1.), (0.97, 0.85), (0.5, 0.), (1., -0.)] {
        compare(&live, &before_reset, gamma, lambda, Some(&interrupted));
    }
    before_reset[5] = 7.;
    compare(&live, &before_reset, 0.97, 0.85, Some(&interrupted));
    compare(
        &live,
        &before_reset,
        0.5,
        f64::from_bits(1),
        Some(&interrupted),
    );
    live[41] = -0.;
    compare(&live, &before_reset, 0.97, 0.85, Some(&interrupted));
    for d in [1., 0.9, f64::MIN_POSITIVE, 0.] {
        for (gamma, lambda) in [(1., 1.), (0.97, 0.85), (0., 1.), (0.5, -0.)] {
            let fixed = vec![d; n];
            check(&fixed, &next, gamma, lambda);
            compare(&fixed, &next, gamma, lambda, None);
        }
    }
    let mut d = vec![1.; n];
    d[n - 3] = 0.875;
    check(&d, &next, 1., 0.5);
    d[n - 3] = 1.;
    next[n - 3] = f64::NAN;
    check(&d, &next, 1., 0.);
    d[n - 3] = 0.;
    check(&d, &next, 1., 0.);
    d[n - 3] = f64::NAN;
    check(&d, &next, 1., 0.);
}
