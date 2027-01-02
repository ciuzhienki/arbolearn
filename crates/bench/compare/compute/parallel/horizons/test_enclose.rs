//! Hand-built chains only. No planner, generator, or forecast is called.

pub mod enclose;
#[path = "../chains/serial.rs"]
pub mod serial;

#[cfg(test)]
mod checks {
    use crate::enclose::{Certificate, certify};
    use crate::serial::{Decision, Row};

    const TIE: Row = Row {
        p: 0.5,
        penalty: 1.,
        reward: [0., 0.],
        next: [0.5, 0.5],
    };
    // With gap +1, lambda = 1/2 and prior 3/8, action one has mass 3/4.
    const LEFT: Row = Row {
        p: 0.375,
        penalty: 0.5,
        reward: [0., 1.],
        ..TIE
    };
    const RIGHT: Row = Row {
        p: 0.625,
        reward: [1., 0.],
        ..LEFT
    };

    fn choice(probability: f64, value: f64, gap: f64) -> Decision {
        Decision {
            probability,
            value,
            gap,
            greedy: u8::from(gap > 0.),
        }
    }

    fn failed(c: Certificate) {
        assert_eq!([c.value, c.execution, c.gap], [f64::INFINITY; 3]);
        assert!(!c.probability && c.uncertain > 0);
    }

    #[test]
    fn reflection_and_common_offset() {
        for shift in [0., 8., -8.] {
            let decisions = [
                choice(0.75, 0.75 + shift, 1.),
                choice(0.25, 0.75 + shift, -1.),
            ];
            let c = certify(&[[LEFT, RIGHT]], [0.; 2], &[decisions]);
            assert!(c.value >= shift.abs() && c.value <= shift.abs() + 1e-13);
            assert!(c.execution < 1e-13 && c.gap < 1e-13);
            assert!(c.probability && c.uncertain == 0);
        }
    }

    #[test]
    fn a_common_future_error_cancels_from_both_gaps() {
        let model = [
            [
                Row {
                    reward: [0.; 2],
                    next: [0.75, 0.25],
                    ..LEFT
                },
                Row {
                    reward: [0.; 2],
                    next: [0.25, 0.75],
                    ..RIGHT
                },
            ],
            [
                TIE,
                Row {
                    reward: [-2.; 2],
                    ..TIE
                },
            ],
        ];
        // Exact later values (2, 0) and earlier values (5/4, 5/4). Add eight to every stored value. The state difference remains accurate in both directions.
        let out = [
            [choice(0.75, 9.25, 1.), choice(0.25, 9.25, -1.)],
            [choice(0.5, 10., 0.), choice(0.5, 8., 0.)],
        ];
        let c = certify(&model, [3., 1.], &out);
        assert!((8.0..8.001).contains(&c.value));
        assert!(c.probability && c.uncertain == 0);
        assert!(c.execution < 1e-12 && c.gap < 1e-12);
    }

    #[test]
    fn deployment_changes_the_return() {
        // At x = 1/2, U = J = 1/2 but V = 3/4. The recovered errors are +3/8 and -3/8.
        let c = certify(&[[LEFT; 2]], [0.; 2], &[[choice(0.5, 0.5, 1.); 2]]);
        assert!((0.375..0.376).contains(&c.value));
        assert!((0.75..0.751).contains(&c.execution));
        assert!(!c.probability && c.uncertain == 0);
    }

    #[test]
    fn threshold_both_sides_and_clipped_endpoints() {
        for sign in [-1., 1.] {
            for (dx, yes) in [(9.999e-6, true), (1.0001e-5, false)] {
                let x = 0.75 + sign * dx;
                let c = certify(&[[LEFT; 2]], [0.; 2], &[[choice(x, 0.75, 1.); 2]]);
                assert_eq!(c.probability, yes);
            }
        }
        for p in [2.0_f64.powi(-30), 1. - 2.0_f64.powi(-30)] {
            let c = certify(&[[Row { p, ..TIE }; 2]], [0.; 2], &[[choice(p, 0., 0.); 2]]);
            assert!(c.probability && c.uncertain == 0);
        }
    }

    #[test]
    fn ties_and_stored_signs() {
        let d = choice(0.5, 1.5, -0.);
        let exact = Row {
            reward: [0.5, 0.5],
            ..TIE
        };
        let cancellation = Row {
            reward: [1., 0.],
            next: [0.25, 0.75],
            ..TIE
        };
        let c = certify(&[[exact, cancellation]], [0., 2.], &[[d; 2]]);
        assert!(c.probability && c.uncertain == 1);
        let wrong = Decision { greedy: 1, ..d };
        let c = certify(&[[exact; 2]], [0., 2.], &[[wrong, d]]);
        assert!(c.probability && c.uncertain == 1);
        let outputs = [
            choice(0.75, 0.75, -1.),
            Decision {
                greedy: 0,
                ..choice(0.75, 0.75, 1.)
            },
        ];
        let c = certify(&[[LEFT; 2]], [0.; 2], &[outputs]);
        assert!(c.probability && c.uncertain == 2);
        assert!((2.0..2.001).contains(&c.gap));
    }

    #[test]
    fn cross_action_differences_can_reverse_an_earlier_decision() {
        // The final layer has V = (0, 2) but U = (1, 1). At the middle layer both rows send each action to the same corresponding state. Pairing equal actions alone would incorrectly propagate zero uncertainty.
        let middle = Row {
            p: 0.375,
            penalty: 4.,
            next: [0., 1.],
            ..TIE
        };
        let start = Row {
            reward: [0., -0.25],
            penalty: 0.125,
            ..middle
        };
        let model = [
            [start; 2],
            [
                middle,
                Row {
                    p: 0.65625,
                    ..middle
                },
            ],
            [
                TIE,
                Row {
                    reward: [2., 2.],
                    ..TIE
                },
            ],
        ];
        let out = [
            [choice(0.5, 0.875, -0.25); 2],
            [choice(0.375, 1., 0.), choice(0.65625, 1., 0.)],
            [choice(0.5, 1., 0.); 2],
        ];
        // Exact middle probabilities (1/2, 3/4) give V = (1, 3/2), making the true first gap +1/4. The first V is 19/16 and J is 29/32.
        let c = certify(&model, [0.; 2], &out);
        assert_eq!(c.uncertain, 4);
        assert!(!c.probability);
        assert!((1.0..2.).contains(&c.value) && (0.28125..4.).contains(&c.execution));
        assert!((2.0..2.001).contains(&c.gap));
    }

    #[test]
    fn invalid_and_out_of_range() {
        let d = choice(0.75, 0.75, 1.);
        failed(certify(&[], [0.; 2], &[]));
        failed(certify(&[[LEFT; 2]], [0.; 2], &[]));
        failed(certify(&[[LEFT; 2]], [f64::NAN, 0.], &[[d; 2]]));
        for bad in [
            Row { p: 0., ..LEFT },
            Row {
                penalty: f64::INFINITY,
                ..LEFT
            },
            Row {
                reward: [0., f64::NAN],
                ..LEFT
            },
            Row {
                next: [1., -0.1],
                ..LEFT
            },
        ] {
            failed(certify(&[[LEFT, bad]], [0.; 2], &[[d; 2]]));
        }
        for bad in [
            choice(0., 0., 0.),
            choice(1., 0., 0.),
            choice(f64::NAN, 0., 0.),
            choice(0.5, f64::INFINITY, 0.),
            choice(0.5, 0., f64::NAN),
            choice(f64::from_bits(1), 0., 0.),
            Decision { greedy: 2, ..d },
        ] {
            failed(certify(&[[LEFT; 2]], [0.; 2], &[[d, bad]]));
        }
    }
}
