//! Finite means of visit sums that would overflow in the original units.

use super::*;

type Pair = GeneralSum<2>;

fn value(sign: f64) -> Pair {
    GeneralSum([sign * f64::MAX, -sign * 0.75])
}

fn prediction(handle: u32, chance: bool) -> Prediction<u32, u8, Pair> {
    if chance {
        Prediction::Chance {
            handle,
            value: value(1.),
            outcomes: vec![(0, 1.), (1, 1.)],
        }
    } else {
        Prediction::Decision {
            handle,
            value: value(1.),
            player: 0,
            actions: vec![0, 1],
            priors: vec![1., 1.],
        }
    }
}

struct Constant;

impl Evaluator<u32, u8, Pair> for Constant {
    fn evaluate(&mut self, batch: &[&Input<u32, u8>], out: &mut Vec<Transition<u32, u8, Pair>>) {
        for row in batch {
            let handle = row.parent + 1;
            out.push(Transition {
                child: prediction(handle, handle % 2 == 1),
                reward: Pair::zero(),
                discount: 1.,
            });
        }
    }
}

fn check(actual: Pair, sign: f64) {
    assert!((actual.0[0] / f64::MAX - sign).abs() < 1e-13, "{actual:?}");
    assert!((actual.0[1] + sign * 0.75).abs() < 1e-13, "{actual:?}");
}

#[test]
fn decisions_and_afterstates_preserve_a_constant_through_reuse() {
    for handle in [0, 1] {
        let mut tree =
            ModelSearch::new(&prediction(handle, handle == 1), Config::default()).unwrap();
        for statistics in [
            Statistics::Reset,
            Statistics::Keep,
            Statistics::Extend,
            Statistics::Reset,
        ] {
            tree.begin(Spec {
                statistics,
                ..deterministic(128)
            })
            .unwrap();
            single_until(&mut tree, &mut Constant, 4, |out| {
                check(out.value(), 1.);
                for edge in out.root_node().edges() {
                    if let Some(q) = edge.value() {
                        check(q, 1.);
                    }
                }
                false
            })
            .unwrap();
            let end = tree.outcome();
            check(end.value(), 1.);
            check(end.policy_value().unwrap(), 1.);
            assert!(end.actions().iter().all(|a| a.improved.is_finite()));
            tree.advance(0).unwrap();
        }
    }
}

#[test]
fn one_overflowing_coordinate_cannot_corrupt_the_others() {
    let mut tree = ModelSearch::new(&prediction(0, false), Config::default()).unwrap();
    tree.begin(deterministic(2)).unwrap();
    for i in 0..2 {
        let mut requests = vec![];
        tree.step(1, &mut requests);
        let sign = if i == 0 { 1. } else { -1. };
        tree.resolve(
            requests[0].token,
            &Transition {
                child: Prediction::Terminal(value(sign)),
                reward: Pair::zero(),
                discount: 1.,
            },
        )
        .unwrap();
        check(tree.outcome().value(), if i == 0 { 1. } else { 1. / 3. });
    }
}

#[test]
fn policy_values_stay_finite_across_uniform_widths() {
    for chance in [false, true] {
        for width in 2..=32_u8 {
            let root = if chance {
                Prediction::Chance {
                    handle: 1,
                    value: value(1.),
                    outcomes: (0..width).map(|a| (a, 1.)).collect(),
                }
            } else {
                Prediction::Decision {
                    handle: 0,
                    player: 0,
                    value: value(1.),
                    actions: (0..width).collect(),
                    priors: vec![1.; usize::from(width)],
                }
            };
            let mut tree = ModelSearch::new(&root, Config::default()).unwrap();
            tree.begin(deterministic(u32::from(width))).unwrap();
            single_until(&mut tree, &mut Constant, 8, |_| false).unwrap();
            let targets = tree.outcome().training_targets();
            check(targets.value.unwrap(), 1.);
            assert_eq!(targets.value, tree.outcome().policy_value());
        }
    }
}

#[test]
fn a_constant_backup_cannot_break_a_tie_at_the_first_cut() {
    let decision = |handle: u8, value: f64, width: u8| Prediction::Decision {
        handle,
        value,
        player: 0,
        actions: (0..width).collect(),
        priors: vec![1.; usize::from(width)],
    };
    for c in [0.25, 0.3] {
        let mut tree = ModelSearch::new(&decision(0, c + 0.125, 4), Config::default()).unwrap();
        tree.begin(deterministic(24)).unwrap();
        let mut requests = Vec::new();
        while !matches!(tree.step(1, &mut requests).status, Status::Finished(_)) {
            for request in requests.drain(..) {
                // After three visits the first action has three copies of c. Its last child can only be reached if the action survives the cut.
                let child = match (request.state.parent, request.state.action) {
                    (0, 0) => decision(1, c, 3),
                    (0, 3) => Prediction::Terminal(c - 0.125),
                    (1, 2) => Prediction::Terminal(c + 0.125),
                    _ => Prediction::Terminal(c),
                };
                tree.resolve(
                    request.token,
                    &Transition {
                        reward: 0.,
                        discount: 1.,
                        child,
                    },
                )
                .unwrap();
            }
        }
        assert_eq!(tree.outcome().played_action(), Some(0));
    }
}

#[test]
fn only_visited_returns_matter_to_a_constant_coordinate() {
    let x = GeneralSum([f64::MAX, 0.3, -f64::MAX]);
    let root = Prediction::Decision {
        handle: (),
        value: x,
        player: 0,
        actions: vec![0, 1, 2],
        priors: vec![1.; 3],
    };
    let mut tree = ModelSearch::new(&root, Config::default()).unwrap();
    for visits in [3, 2] {
        tree.begin(Spec {
            statistics: Statistics::Reset,
            ..deterministic(visits)
        })
        .unwrap();
        let mut requests = Vec::new();
        while !matches!(tree.step(1, &mut requests).status, Status::Finished(_)) {
            for request in requests.drain(..) {
                let reward = match request.state.action {
                    0 => x,
                    1 => GeneralSum([-f64::MAX, 0.3, -f64::MAX]),
                    _ => GeneralSum([0.; 3]),
                };
                tree.resolve(
                    request.token,
                    &Transition {
                        reward,
                        discount: 0.5,
                        child: Prediction::Terminal(GeneralSum([0.; 3])),
                    },
                )
                .unwrap();
            }
        }
    }
    let out = tree.outcome();
    assert_eq!(
        out.visit_counts().map(|(_, n, _)| n).collect::<Vec<_>>(),
        [1, 1, 0]
    );
    let GeneralSum([mixed, ordinary, large]) = out.value();
    assert!((mixed / f64::MAX - 1. / 3.).abs() < 1e-13);
    assert_eq!(ordinary, 0.3);
    assert_eq!(large, -f64::MAX);
}
