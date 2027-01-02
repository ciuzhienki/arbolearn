use super::*;

const fn row(p: f64, penalty: f64, reward: [f64; 2], next: [f64; 2]) -> Row {
    Row {
        p,
        penalty,
        reward,
        next,
    }
}

const ZERO: Row = row(0.5, 1., [0.; 2], [0.; 2]);
const FOLLOW: Row = row(0.5, 1., [0.; 2], [0., 1.]);

fn solve<const H: usize>(
    pairs: [[Row; 2]; H],
    terminal: [f64; 2],
) -> (Arithmetic, [[Decision; 2]; H]) {
    let mut dst = [[Decision::default(); 2]; H];
    let route = Chain::new(&pairs)
        .unwrap()
        .solve(terminal, &mut dst)
        .unwrap();
    (route, dst)
}

#[test]
fn opposite_policy_and_q_modes() {
    let a = row(0.2, 1., [0., 5. / 6.], [0.; 2]);
    let b = row(0.8, 1., [0., -5. / 6.], [0.; 2]);
    let (route, [[x, y]]) = solve([[a, b]], [0.; 2]);
    assert_eq!(route, Arithmetic::Prepared);
    assert_eq!((x.greedy, y.greedy), (1, 0));
    for (d, p, v) in [(x, 0.4, 1. / 3.), (y, 0.6, -0.5)] {
        assert!((d.probability - p).abs() < 1e-15);
        assert!((d.value - v).abs() < 1e-15);
    }
}

#[test]
fn exact_tie_from_different_transitions() {
    for p in [f64::from_bits(1), 0.77, 1. - f64::EPSILON] {
        let a = row(p, 1., [0., -0.5], [0.25, 0.75]);
        let (_, [[x, _]]) = solve([[a; 2]], [7., 8.]);
        assert_eq!((x.probability, x.value, x.gap, x.greedy), (p, 7.25, 0., 0));
    }
}

#[test]
fn strict_gap_survives_rounding_and_translation() {
    let tiny = 2.0_f64.powi(-65);
    let b = row(0.5, 1., [0., tiny], [0.; 2]);
    let model = [[FOLLOW; 2], [ZERO, b]];
    for (offset, expected) in [
        (0., Arithmetic::RepeatedScaled),
        (2.0_f64.powi(58), Arithmetic::Scaled),
    ] {
        let (route, [[x, _], [y, z]]) = solve(model, [offset; 2]);
        assert_eq!(route, expected);
        assert_eq!((z.probability, z.greedy), (0.5, 1));
        assert_eq!((x.gap, x.greedy), (tiny / 2., 1));
        if offset != 0. {
            assert_eq!(y.value, z.value);
        }
    }
    let a = row(0.5, 1., [1., tiny], [0., 1.]);
    let (route, [[x, _]]) = solve([[a; 2]], [0., 1.]);
    assert_eq!(route, Arithmetic::RepeatedScaled);
    assert_eq!((x.gap, x.greedy), (tiny, 1));
}

#[test]
fn saturated_policy_still_contributes_to_value() {
    let a = row(0.5, 1e-300, [0., -1e300], [0.; 2]);
    let b = row(0.5, 1e-300, [-1e300, 0.], [0.; 2]);
    let (_, [[x, y]]) = solve([[a, b]], [0.; 2]);
    assert_eq!((x.probability, y.probability), (0., 1.));
    for d in [x, y] {
        assert!((d.value / -5e-301 - 1.).abs() < 1e-14);
    }
}

#[test]
fn cancellation_in_rewards_and_transitions() {
    let large = 2.0_f64.powi(60);
    let debit = row(0.5, 1., [-large; 2], [0.; 2]);
    let credit = row(0.5, 1., [1.; 2], [0.; 2]);
    let mixed = row(0.5, 1., [1.; 2], [0.5; 2]);
    let (_, [first, _]) = solve([[debit; 2], [credit; 2]], [large; 2]);
    let (_, [second]) = solve([[mixed; 2]], [-1e300, 1e300]);
    for pair in [first, second] {
        assert_eq!(pair.map(|d| d.value), [1.; 2]);
    }
}

#[test]
fn reject_invalid_inputs_and_unrepresentable_differences() {
    assert!(matches!(Chain::new(&[]), Err(Error::Shape)));
    for bad in [
        row(0., 1., [0.; 2], [0.; 2]),
        row(1., 1., [0.; 2], [0.; 2]),
        row(0.5, 0., [0.; 2], [0.; 2]),
        row(0.5, f64::NAN, [0.; 2], [0.; 2]),
        row(0.5, 1., [0., f64::INFINITY], [0.; 2]),
        row(0.5, 1., [0.; 2], [1.01, 0.]),
    ] {
        assert!(matches!(Chain::new(&[[ZERO, bad]]), Err(Error::Domain)));
    }
    let mut dst = [[Decision::default(); 2]];
    let model = Chain::new(&[[ZERO; 2]]).unwrap();
    assert_eq!(model.solve([0.; 2], &mut []), Err(Error::Shape));
    assert_eq!(model.solve([0., f64::NAN], &mut dst), Err(Error::Domain));
    let big = [f64::MAX, -f64::MAX];
    assert_eq!(model.solve(big, &mut dst), Err(Error::Range));
    let bad = [[row(0.5, 1., big, [0.; 2]); 2]];
    let model = Chain::new(&bad).unwrap();
    assert_eq!(model.solve([0.; 2], &mut dst), Err(Error::Range));
}
