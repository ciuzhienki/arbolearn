//! Independent scorecards for hand-built chains. No forecast or planner is used.

pub mod enclose;
pub mod metrics;
#[path = "../chains/serial.rs"]
pub mod serial;

#[cfg(test)]
mod checks {
    use crate::metrics::{Reference, execute, ranges, verify};
    use crate::serial::{Decision, Row};

    const TIED: Row = Row {
        p: 0.5,
        penalty: 1.,
        reward: [0.; 2],
        next: [0.5; 2],
    };

    const CHAIN: [[Row; 2]; 2] = [
        [
            Row {
                p: 0.25,
                penalty: 7. / 8.,
                reward: [1., 0.],
                next: [0., 15. / 16.],
            },
            Row {
                p: 11. / 16.,
                penalty: 15. / 8.,
                reward: [0., 5. / 8.],
                next: [0.75, 3. / 16.],
            },
        ],
        [
            Row {
                p: 3. / 8.,
                penalty: 0.5,
                reward: [0., 1.],
                next: [0.25; 2],
            },
            Row {
                p: 5. / 8.,
                reward: [1.75; 2],
                next: [0.75; 2],
                ..TIED
            },
        ],
    ];

    fn decision(probability: f64, value: f64, gap: f64) -> Decision {
        Decision {
            probability,
            value,
            gap,
            greedy: u8::from(gap > 0.),
        }
    }

    fn near(x: f64, expected: f64) {
        assert!((x - expected).abs() < 1e-13, "{x} vs {expected}");
    }

    #[test]
    fn controls_pay_their_own_continuations() {
        // Last values (9/4,17/4) give first gaps (7/8,-1/2), reversing both winners.
        let exact = [
            [
                decision(0.5, 59. / 16., 7. / 8.),
                decision(5. / 8., 55. / 16., -0.5),
            ],
            [decision(0.75, 9. / 4., 1.), decision(5. / 8., 17. / 4., 0.)],
        ];
        let myopic = [[0.125, 0.75], [0.75, 0.625]];
        for (t, pair) in CHAIN.iter().enumerate() {
            for (s, row) in pair.iter().enumerate() {
                // Check the first-order equation without using the quadratic solver.
                for (p, g) in [
                    (myopic[t][s], row.reward[1] - row.reward[0]),
                    (exact[t][s].probability, exact[t][s].gap),
                ] {
                    assert_eq!(g * p * (1. - p), row.penalty * (p - row.p));
                }
            }
        }

        // Conditional roots from expanding all two-action paths, then their 3:1 mixture.
        let controls = [
            (
                0.,
                [1629. / 512., 7. / 2., 215. / 64., 59. / 16., 265. / 64.],
            ),
            (
                1.,
                [6487. / 2048., 221. / 64., 27. / 8., 55. / 16., 61. / 16.],
            ),
            (
                0.25,
                [
                    26035. / 8192.,
                    893. / 256.,
                    861. / 256.,
                    29. / 8.,
                    1039. / 256.,
                ],
            ),
        ];
        for (initial, expected) in controls {
            let serial = Reference::new(&CHAIN, [1., 3.], initial);
            assert_eq!(serial.decisions, exact);
            assert_eq!((serial.changes, serial.ties), (2, 1));
            assert!(serial.serial_strict && serial.serial_return);
            for (payoff, answer) in serial.payoff.into_iter().zip(expected) {
                near(payoff, answer);
            }
        }
    }

    #[test]
    fn exact_policy_can_have_distinct_greedy_and_mode_returns() {
        let reference = Reference::new(&CHAIN, [1., 3.], 0.25);
        let table = &reference.decisions;
        let e = execute(&CHAIN, [1., 3.], 0.25, &reference, table);
        assert_eq!((e.root, e.loss, e.gain, e.changed), (0., 0., 0., 0));
        // Action one has a negative score gap but mass 5/8 in the second root state.
        assert_eq!(e.greedy_root, 111. / 256.);
        assert_eq!(e.mode_root, -35. / 256.);
        let proof = verify(&CHAIN, [1., 3.], table, &e);
        assert!(proof.strict && proof.policy);
    }

    #[test]
    fn root_gain_can_hide_a_conditional_loss() {
        let reference = Reference::new(&CHAIN, [1., 3.], 0.25);
        let output = [
            [decision(0.75, 4., 1.), decision(0.75, 27. / 8., 5. / 8.)],
            [decision(0.5, 17. / 8., 0.25), reference.decisions[1][1]],
        ];
        let e = execute(&CHAIN, [1., 3.], 0.25, &reference, &output);
        // Executed last values are (2,17/4), giving conditional roots (981,821)/256.
        assert_eq!(e.root, 13. / 256.);
        assert_eq!(e.regret, 49. / 128.);
        assert_eq!((e.gain, e.loss, e.remaining), (37. / 256., 0.25, 0.25));
        assert_eq!((e.loss_time, e.loss_state), (1, 0));
        assert_eq!((e.value, e.probability, e.gap), (5. / 16., 0.25, 9. / 8.));
        assert_eq!((e.changed, e.near, e.ties, e.reversed), (1, 0, 1, 0.5));
        // At a probability tie the first action wins. Each control uses itself thereafter.
        assert_eq!((e.greedy_root, e.mode_root), (11. / 32., 3. / 32.));
        let q = verify(&CHAIN, [1., 3.], &output, &e);
        assert!(!q.strict && !q.policy && !q.proven_probability);
        assert!(q.uncertain > 0 && q.value_bound >= e.value && q.execution_bound >= e.loss);
    }

    #[test]
    fn accurate_execution_with_inconclusive_certificates() {
        let rows = [[TIED; 2]; 2];
        let reference = Reference::new(&rows, [0.; 2], 0.);
        // Opposite value shifts imply span 2d per layer, even with exact policies.
        for (scale, strict, policy) in [
            (0.99, true, true),
            (1.01, false, true),
            (1.99, false, true),
            (2.01, false, false),
        ] {
            let d = scale / 40000.;
            let output = [[decision(0.5, d, 0.), decision(0.5, -d, 0.)]; 2];
            let e = execute(&rows, [0.; 2], 0., &reference, &output);
            assert_eq!(
                (e.value, e.gain, e.loss, e.probability, e.changed),
                (d, 0., 0., 0., 0)
            );
            let q = verify(&rows, [0.; 2], &output, &e);
            near(q.value_bound, 2. * d);
            near(q.execution_bound, 4. * d);
            assert!(q.proven_probability && q.uncertain == 0);
            assert_eq!((q.strict, q.policy), (strict, policy));
        }
    }

    #[test]
    fn strict_probability_boundary_is_conservative() {
        let rows = [[TIED; 2]];
        let reference = Reference::new(&rows, [0.; 2], 0.);
        let edge = 0.50001_f64;
        for (x, proved) in [
            (edge.next_down(), true),
            (edge, false),
            (edge.next_up(), false),
        ] {
            let table = [[decision(x, 0., 0.); 2]];
            let e = execute(&rows, [0.; 2], 0., &reference, &table);
            assert_eq!(e.probability <= 1e-5, x <= edge);
            let q = verify(&rows, [0.; 2], &table, &e);
            assert!(q.policy && q.uncertain == 0 && q.execution_bound < 1e-4);
            assert_eq!((q.proven_probability, q.strict), (proved, proved));
        }
    }

    #[test]
    fn accidental_ties_and_near_misses_are_separate() {
        let cancellation = Row {
            reward: [0.5, 0.],
            next: [0., 0.5],
            ..TIED
        };
        let rows = [[TIED, cancellation]];
        let reference = Reference::new(&rows, [0., 1.], 0.);
        assert_eq!(reference.ties, 2);
        assert!(!reference.serial_strict && reference.serial_return);
        let e = execute(&rows, [0., 1.], 0., &reference, &reference.decisions);
        let q = verify(&rows, [0., 1.], &reference.decisions, &e);
        assert_eq!((q.uncertain, e.changed, e.ties), (1, 0, 2));
        assert!(!q.strict && q.policy);

        let edge = 1e-8_f64;
        let rows = [[edge, edge.next_up()].map(|g| Row {
            reward: [0., g],
            ..TIED
        })];
        let reference = Reference::new(&rows, [0.; 2], 0.);
        let table = [reference.decisions[0].map(|d| decision(d.probability, d.value, 0.))];
        let e = execute(&rows, [0.; 2], 0., &reference, &table);
        assert_eq!(
            (e.changed, e.near, e.ties, e.reversed),
            (2, 1, 2, edge.next_up())
        );
        let q = verify(&rows, [0.; 2], &table, &e);
        assert_eq!(q.uncertain, 2);
        assert!(q.proven_probability && q.policy && !q.strict);
    }

    #[test]
    fn unreachable_loss_counts_even_at_the_last_step() {
        let fixed = Row {
            next: [0.; 2],
            ..TIED
        };
        for t in [0, 15] {
            let mut rows = [[fixed; 2]; 16];
            rows[t][1].reward = [0., 0.75];
            // Every path from the initial law stays in state zero.
            let reference = Reference::new(&rows, [0.; 2], 0.);
            let mut table = reference.decisions.clone();
            near(table[t][1].probability, 2. / 3.);
            for (drop, qualifies) in [(1. / 6000., true), (1. / 100., false)] {
                table[t][1].probability = 2. / 3. - drop;
                let e = execute(&rows, [0.; 2], 0., &reference, &table);
                assert_eq!((e.root, e.gain, e.loss_time, e.loss_state), (0., 0., t, 1));
                near(e.loss, 0.75 * drop);
                near(e.remaining, 0.75 * drop / (16 - t) as f64);
                // The return gate uses 16/10000 everywhere, even when just one decision remains.
                assert!(e.loss > 0.0001);
                let q = verify(&rows, [0.; 2], &table, &e);
                assert!(!q.strict && !q.proven_probability);
                assert_eq!(q.policy, qualifies);
            }
        }
    }

    #[test]
    #[should_panic]
    fn a_measured_error_in_conflict_with_the_proof_stops_the_audit() {
        let rows = [[TIED; 2]];
        let reference = Reference::new(&rows, [0.; 2], 0.);
        let output = &reference.decisions;
        let mut error = execute(&rows, [0.; 2], 0., &reference, output);
        error.loss = 1e-7;
        verify(&rows, [0.; 2], output, &error);
    }

    #[test]
    fn saturation_invalidates_a_zero_payoff_error() {
        let rows = [[TIED; 2]];
        let reference = Reference::new(&rows, [0.; 2], 0.);
        let output = [[decision(0., 0., 0.), decision(1., 0., 0.)]];
        let e = execute(&rows, [0.; 2], 0., &reference, &output);
        assert_eq!((e.root, e.loss, e.gain), (0., 0., 0.));
        let proof = verify(&rows, [0.; 2], &output, &e);
        assert!(!proof.strict && !proof.policy && !proof.proven_probability);
        assert_eq!(proof.execution_bound, f64::INFINITY);
    }

    #[test]
    fn negative_propagation_cancels_only_for_one_sign() {
        let row = |next| Row { next, ..TIED };
        let rows = [
            [row([3. / 8., 1. / 8.]), row([5. / 8., 7. / 8.])],
            [row([5. / 8., 7. / 8.]), row([1. / 4., 1. / 8.])],
            [TIED; 2],
        ];
        for (r, want) in [(2., 0.5), (-2., 1.)] {
            let b = ranges(&rows, &[0., 1., r]);
            assert_eq!(
                (b.readout, b.plain, b.weighted, b.signed),
                (21. / 8., 9. / 4., 1., want)
            );
            // Enumerate all downstream deterministic decisions for each start state.
            for start in rows[0] {
                let mut low = f64::INFINITY;
                let mut high = f64::NEG_INFINITY;
                for q in start.next {
                    for p in rows[1][0].next {
                        for z in rows[1][1].next {
                            let expected = q + r * ((1. - q) * p + q * z);
                            low = low.min(expected);
                            high = high.max(expected);
                        }
                    }
                }
                assert!(high - low <= b.signed);
                if r == 2. && start.next[0] < 0.5 {
                    assert_eq!(high - low, 15. / 32.);
                }
            }
        }
    }
}
