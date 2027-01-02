//! Hand checks only. Run the tests matching checks::.

pub mod scan;
#[path = "../chains/serial.rs"]
pub mod serial;

#[cfg(test)]
mod checks {
    use super::{
        scan::{Error, Interval, audit},
        serial::{Decision, Row},
    };

    const TIE: Row = Row {
        p: 0.5,
        penalty: 1.,
        reward: [0.; 2],
        next: [0.; 2],
    };
    const NORMAL: Row = Row {
        p: 0.375,
        penalty: 0.5,
        reward: [0., 1.],
        ..TIE
    };
    fn choice(probability: f64, value: f64, gap: f64) -> Decision {
        Decision {
            probability,
            value,
            gap,
            greedy: u8::from(gap > 0.),
        }
    }
    fn contains(b: Interval, v: f64) {
        assert!(b.lo <= v && v <= b.hi, "{v} outside {b:?}");
    }

    #[test]
    fn exact_execution_is_distinct_from_optimality() {
        let initial = Row {
            p: 0.4375,
            penalty: 0.125,
            next: [0., 1.],
            ..TIE
        };
        let rows = [
            [initial; 2],
            [
                Row {
                    reward: [0.875; 2],
                    ..TIE
                },
                NORMAL,
            ],
        ];
        let ds = [
            [choice(0.25, 27. / 32., -0.125); 2],
            [choice(0.5, 0.875, 0.), choice(0.75, 0.75, 1.)],
        ];
        let cert = audit(&rows, [0.; 2], &ds, 1).unwrap();
        assert!(cert.value < 1e-12 && cert.execution < 1e-12 && cert.gap < 1e-12);
        assert!(cert.uncertain == 0 && cert.probability);
        let s = cert.states[0][0];
        for b in [s.j, s.z, s.v] {
            contains(b, 27. / 32.);
        }
        contains(s.w, 1.);
        contains(s.signed, 0.);
        contains(s.regret, 5. / 32.);
        assert!(s.gap.hi < 0. && s.regret.lo > 0.);
    }

    #[test]
    fn signed_slopes() {
        let pair = [
            Row {
                next: [0.75; 2],
                ..TIE
            },
            Row {
                next: [0.25; 2],
                ..TIE
            },
        ];
        // Width eight gives nine blocks, including a one-step tail.
        for width in [1, 2, 3, 5, 8, 65] {
            let cert = audit(
                &[pair; 65],
                [-1., 1.],
                &[[choice(0.5, 0., 0.); 2]; 65],
                width,
            )
            .unwrap();
            assert!(cert.probability && cert.uncertain == 0);
            for (i, state) in cert.states.iter().enumerate() {
                let v = (-0.5_f64).powi(65 - i as i32);
                for (s, target) in state.iter().zip([-v, v]) {
                    for b in [s.j, s.z, s.v, s.w] {
                        contains(b, target);
                        assert!(b.hi - b.lo < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn large_common_offsets() {
        // The exact terminal plus 3/4 is invisible after adding it to 2^60 in binary64.
        for u in [2.0_f64.powi(60), -2.0_f64.powi(60)] {
            let cert = audit(&[[NORMAL; 2]; 4], [u; 2], &[[choice(0.75, u, 1.); 2]; 4], 3).unwrap();
            assert!((3.0..3.001).contains(&cert.value));
            assert!(cert.execution < 1e-12 && cert.gap < 1e-12 && cert.probability);
            let s = cert.states[0][0];
            assert!(s.v.hi - s.v.lo >= 128.);
            contains(s.regret, 1.);
        }
        // The terminal difference overflows, but the equal transition probabilities remove it from the gap.
        let huge = 0.75 * f64::MAX;
        let r = Row {
            next: [0.5; 2],
            ..NORMAL
        };
        let c = audit(&[[r; 2]], [huge, -huge], &[[choice(0.75, 0., 1.); 2]], 1).unwrap();
        assert!(c.probability && c.uncertain == 0 && c.gap < 1e-13);
    }

    #[test]
    fn saturation_and_rescaling() {
        for x in [0., 1.] {
            let row = Row {
                reward: [0., 1.5],
                ..TIE
            };
            let d = choice(x, 1.5 * x, 1.5);
            let c = audit(&[[row; 2]], [0.; 2], &[[d; 2]], 1).unwrap();
            let s = c.states[0][0];
            contains(s.v, (0.5 + 3.25_f64.sqrt()) * 0.5);
            assert!(!s.probability && s.greedy);
            if x == 0. {
                assert!(s.signed.lo > 1.);
            } else {
                assert!(s.signed.hi < 0.);
            }
        }
        let large = Row {
            reward: [0., 1e200],
            ..TIE
        };
        let c = audit(&[[large; 2]], [0.; 2], &[[choice(1., 1e200, 1e200); 2]], 1).unwrap();
        assert!(c.probability && c.uncertain == 0);
        contains(c.states[0][0].w, 1e200);
    }

    #[test]
    fn grouping_changes_width() {
        let pay = Row {
            reward: [0., 1.],
            ..TIE
        };
        let rows = [
            [TIE; 2],
            [TIE; 2],
            [Row {
                next: [0., 1.],
                ..TIE
            }; 2],
            [
                Row {
                    next: [1.; 2],
                    ..TIE
                },
                pay,
            ],
            [TIE, pay],
        ];
        let out = [[choice(0., 0., 0.); 2]; 5];
        let tight = audit(&rows, [0.; 2], &out, 5).unwrap().states[0][0].regret;
        let wide = audit(&rows, [0.; 2], &out, 2).unwrap().states[0][0].regret;
        contains(tight, 1.);
        contains(wide, 1.);
        assert!(tight.hi - tight.lo < 1e-12 && wide.hi - wide.lo >= 2.);
    }

    #[test]
    fn complementary_weights() {
        let mut rows = [[Row {
            next: [0.25, 0.75],
            ..TIE
        }; 2]; 9];
        rows[8] = [TIE; 2];
        let mut out = [[choice(0.5, 0., 0.); 2]; 9];
        out[8] = [choice(0., 0., 0.); 2];
        for w in [1, 3, 4] {
            let c = audit(&rows, [0.; 2], &out, w).unwrap();
            assert!(c.execution < 1e-12 && c.value < 1e-12);
            // The first eight rows have exact ties but different transitions.
            assert!(!c.probability && c.uncertain == 16);
        }
    }

    #[test]
    fn poor_centers_can_widen_a_true_zero() {
        let row = Row {
            next: [0.5; 2],
            ..TIE
        };
        let model = [[row; 2], [TIE; 2]];
        let mut delivered = [[choice(0.5, 0., 0.); 2]; 2];
        let good = audit(&model, [0.; 2], &delivered, 1).unwrap();
        assert_eq!(good.execution, 0.);
        delivered[1][0].value = 1e120;
        delivered[1][1].value = -1e120;
        let poor = audit(&model, [0.; 2], &delivered, 1).unwrap();
        contains(poor.states[0][0].signed, 0.);
        assert!(poor.execution > 1e100);
    }

    #[test]
    fn probability_and_greedy_are_independent() {
        let outside = [(0.75_f64 - 1e-5).next_down(), (0.75_f64 + 1e-5).next_up()];
        for x in outside {
            let c = audit(&[[NORMAL; 2]], [0.; 2], &[[choice(x, 0.75, 1.); 2]], 1).unwrap();
            assert!(!c.probability && c.uncertain == 0);
        }
        for x in [0.75 - 9.99e-6, 0.75 + 9.99e-6] {
            let c = audit(&[[NORMAL; 2]], [0.; 2], &[[choice(x, 0.75, -1.); 2]], 1).unwrap();
            assert!(c.probability && c.uncertain == 2);
            assert!(c.gap >= 2.);
        }
    }

    #[test]
    fn precise_centers_can_still_give_wide_bounds() {
        // True J and V are zero everywhere. The final deployed probability misses its tiny prior by less than 1/100000.
        let watch = Row {
            next: [0., 1.],
            ..TIE
        };
        let rows = [[watch; 2], [watch; 2], [TIE, Row { p: 1e-12, ..TIE }]];
        let mut d = [[choice(0.5, 0., 0.); 2]; 3];
        d[2][1].probability = 9e-6;
        for w in [1, 2, 3] {
            let cert = audit(&rows, [0.; 2], &d, w).unwrap();
            let middle = cert.states[1][0].v;
            assert!(middle.lo < -0.28 && middle.hi > 0.68);
            assert!(cert.states[2][1].probability && !cert.states[0][0].probability);
        }
    }

    #[test]
    fn transition_range_ignores_a_dominant_action() {
        // Taking ten now beats routing to a state worth at most one later. W and J both equal ten.
        let top = Row {
            next: [0., 1.],
            reward: [10., 0.],
            ..TIE
        };
        let model = [
            [top; 2],
            [
                TIE,
                Row {
                    reward: [0., 1.],
                    ..TIE
                },
            ],
        ];
        let out = [
            [choice(0., 10., -10.); 2],
            [choice(0., 0., 0.), choice(0., 0., 1.)],
        ];
        for w in [1, 2] {
            let r = audit(&model, [0.; 2], &out, w).unwrap().states[0][0];
            contains(r.j, 10.);
            contains(r.w, 10.);
            contains(r.regret, 0.);
            contains(r.regret, 1.);
        }
    }

    #[test]
    fn near_the_tolerance_and_the_unit_endpoints() {
        for x in [f64::from_bits(1), 1.0_f64.next_down(), -0.] {
            let a = if x < 0.5 { 1e-7 } else { 1. - 1e-7 };
            let row = Row { p: a, ..TIE };
            let c = audit(&[[row; 2]], [0.; 2], &[[choice(x, -0., -0.); 2]], 1).unwrap();
            assert!(c.probability && c.uncertain == 0);
        }
        for sign in [-1., 1.] {
            let mut x = 0.75 + sign * 1e-5;
            let proof = |x| {
                audit(&[[NORMAL; 2]], [0.; 2], &[[choice(x, 0.75, 1.); 2]], 1)
                    .unwrap()
                    .probability
            };
            // Both rounded starting points are just inside the exact tolerance.
            assert!((x - 0.75_f64).abs() < 1e-5 && !proof(x));
            for _ in 0..5 {
                x = if sign < 0. {
                    x.next_up()
                } else {
                    x.next_down()
                };
            }
            assert!(proof(x));
        }
    }

    #[test]
    fn no_false_success() {
        let d = choice(0.75, 0.75, 1.);
        for bad in [
            Row { p: 1., ..NORMAL },
            Row {
                next: [-0.1, 1.],
                ..NORMAL
            },
            Row {
                penalty: f64::NAN,
                ..NORMAL
            },
        ] {
            assert_eq!(
                audit(&[[bad; 2]], [0.; 2], &[[d; 2]], 1).unwrap_err(),
                Error::Domain
            );
        }
        for bad in [
            choice(-0.1, 0., 0.),
            choice(0.5, f64::NAN, 1.),
            choice(0.5, 0., f64::INFINITY),
            Decision { greedy: 2, ..d },
        ] {
            assert_eq!(
                audit(&[[NORMAL; 2]], [0.; 2], &[[bad; 2]], 1).unwrap_err(),
                Error::Domain
            );
        }
        assert_eq!(
            audit(&[[NORMAL; 2]], [0.; 2], &[[d; 2]], 0).unwrap_err(),
            Error::Shape
        );
        let tiny = f64::from_bits(1);
        let lost = Row { p: tiny, ..TIE };
        assert_eq!(
            audit(&[[lost; 2]], [0.; 2], &[[choice(tiny, 0., 0.); 2]], 1).unwrap_err(),
            Error::Range
        );
        let high = 0.75 * f64::MAX;
        let excess = Row {
            reward: [high; 2],
            ..TIE
        };
        assert_eq!(
            audit(&[[excess; 2]], [high; 2], &[[choice(0.5, high, 0.); 2]], 1).unwrap_err(),
            Error::Range
        );
        let huge = Row {
            reward: [f64::MAX, -f64::MAX],
            ..TIE
        };
        assert_eq!(
            audit(&[[huge; 2]], [0.; 2], &[[d; 2]], 1).unwrap_err(),
            Error::Range
        );
    }
}
