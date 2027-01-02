#[path = "../chains/serial.rs"]
pub mod serial;
pub mod shooting;

use crate::serial::{Chain, Decision, Row};
use crate::shooting::{Rule::*, Start::*, Work, solve};

const ZERO: Row = Row {
    p: 0.5,
    penalty: 1.,
    reward: [0.; 2],
    next: [0.; 2],
};
const ONE: Row = Row {
    reward: [1.; 2],
    ..ZERO
};
const SWITCH: Row = Row {
    p: 0.2,
    reward: [0., 5. / 6.],
    next: [0., 1.],
    ..ZERO
};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-12, "{a:.17e} vs {b:.17e}");
}

fn model(h: usize) -> Vec<[Row; 2]> {
    (0..h)
        .map(|t| {
            std::array::from_fn(|s| {
                let v = 11 * t + 17 * s;
                Row {
                    p: ((v * 5 + 1) % 15 + 1) as f64 / 16.,
                    penalty: 2.0_f64.powi((v % 5) as i32 - 3),
                    reward: [
                        ((v * 7) % 19) as f64 / 16. - 0.5,
                        ((v * 11) % 29) as f64 / 32. - 0.375,
                    ],
                    next: [
                        ((v * 3 + 7) % 17) as f64 / 16.,
                        ((v * 13) % 33) as f64 / 32.,
                    ],
                }
            })
        })
        .collect()
}

fn exact(rows: &[[Row; 2]], terminal: [f64; 2]) -> Vec<[Decision; 2]> {
    let mut dst = vec![[Decision::default(); 2]; rows.len()];
    let solver = Chain::new(rows).unwrap();
    solver.solve_scaled(terminal, &mut dst).unwrap();
    let mut normal = dst.clone();
    solver.solve(terminal, &mut normal).unwrap();
    compare(&normal, &dst);
    dst
}

fn compare(got: &[[Decision; 2]], target: &[[Decision; 2]]) {
    assert_eq!(got.len(), target.len());
    for (a, b) in got.iter().flatten().zip(target.iter().flatten()) {
        near(a.value, b.value);
        near(a.probability, b.probability);
        near(a.gap, b.gap);
        assert_eq!(a.greedy, b.greedy);
    }
}

#[test]
fn posterior_and_derivative_give_different_updates() {
    let rows = [[ZERO, SWITCH], [ZERO, SWITCH], [ZERO, ONE]];
    for (rule, slope) in [
        (Newton, 0.64),
        (Posterior, 0.4),
        (Midpoint, 0.5),
        (Jacobi, 0.),
    ] {
        let out = solve(&rows, [0., 1.], 1, 1, rule, Zero);
        near(out.input[0], 1. / 3. + slope);
        assert_eq!(out.input[1..], [1., 1.]);
        let initial = solve(&rows, [0., 1.], 1, 0, rule, Zero);
        near(initial.decisions[1][1].probability, 0.4);
        near(initial.decisions[1][1].value, 1. / 3.);
        assert_eq!(initial.decisions[1][1].greedy, 1);
    }
}

#[test]
fn two_step_tangent_includes_negative_factor() {
    let third = Row {
        reward: [1. / 3.; 2],
        ..ZERO
    };
    let rows = [
        [ZERO, ZERO],
        [ZERO, ZERO],
        [ZERO, SWITCH],
        [SWITCH, third],
        [ZERO, ONE],
        [ZERO, ZERO],
    ];
    for (rule, b) in [
        (Newton, -0.64 * 0.64),
        (Posterior, -0.4 * 0.4),
        (Midpoint, -0.25),
        (Jacobi, 0.),
    ] {
        let out = solve(&rows, [0., 0.], 2, 1, rule, Zero);
        near(out.input[0], 1. / 3. + b);
        near(out.input[1], 1.);
        assert_eq!(out.input[2], 0.);
    }
}

#[test]
fn one_block_and_converged_suffixes_match_induction() {
    let terminal = [-0.25, 1.5];
    for h in [1, 2, 3, 7, 13, 16, 21] {
        let rows = model(h);
        let target = exact(&rows, terminal);
        for stride in 1..=h {
            let m = h.div_ceil(stride);
            for start in [Zero, Terminal, Prior] {
                for rule in [Newton, Posterior, Midpoint, Jacobi] {
                    let out = solve(&rows, terminal, stride, m - 1, rule, start);
                    assert_eq!(out.input.len(), m);
                    assert_eq!(out.input[m - 1], terminal[1] - terminal[0]);
                    compare(&out.decisions, &target);
                    assert!(out.residual.iter().all(|v| v.abs() < 2e-12));
                }
            }
        }
    }
}

#[test]
fn delayed_prize_can_defeat_a_short_newton_schedule() {
    let wait = Row {
        penalty: 2.0_f64.powi(-26),
        reward: [0., -0.01],
        next: [0., 1.],
        ..ZERO
    };
    let rows = [[ZERO, wait]; 9];
    let target = exact(&rows, [0., 1.]);
    assert_eq!(target[0][1].greedy, 1);
    let out = solve(&rows, [0., 1.], 2, 1, Newton, Zero);
    for k in 0..4 {
        assert_eq!(
            solve(&rows, [0., 1.], 2, k, Newton, Zero).decisions[0][1].greedy,
            0
        );
    }
    assert!(out.residual.iter().any(|v| v.abs() > 0.5));
    compare(
        &solve(&rows, [0., 1.], 2, 4, Newton, Zero).decisions,
        &target,
    );
    compare(
        &solve(&rows, [0., 1.], 2, 1, Newton, Terminal).decisions,
        &target,
    );
}

#[test]
fn jacobi_transfers_one_exact_boundary_per_round() {
    let rows = [[
        ZERO,
        Row {
            next: [1.; 2],
            ..ZERO
        },
    ]; 13];
    for k in 0..5 {
        let out = solve(&rows, [0., 1.], 3, k, Jacobi, Zero);
        for (i, &x) in out.input.iter().enumerate() {
            assert_eq!(x, if i + k >= 4 { 1. } else { 0. });
        }
    }
}

#[test]
fn prior_uses_the_prescribed_policy_across_all_times() {
    let rows = model(23);
    let terminal = [0.75, -0.5];
    for l in 1..=rows.len() {
        let out = solve(&rows, terminal, l, 0, Newton, Prior);
        let mut values = terminal;
        for (t, pair) in rows.iter().enumerate().rev() {
            if t == rows.len() - 1 || (t + 1) % l == 0 {
                near(out.input[t / l], values[1] - values[0]);
            }
            values = pair.map(|r| {
                let q =
                    |a: usize| r.reward[a] + (1. - r.next[a]) * values[0] + r.next[a] * values[1];
                (1. - r.p) * q(0) + r.p * q(1)
            });
        }
    }
}

#[test]
fn signed_junctions_explain_the_executed_return_and_bound_value_errors() {
    let rows = model(17);
    let terminal = [0.25, -0.5];
    let truth = exact(&rows, terminal);
    let mut sign = [false; 2];
    for l in [1, 2, 4, 8, 16, 17] {
        for rule in [Newton, Posterior, Midpoint, Jacobi] {
            for start in [Zero, Terminal, Prior] {
                for k in 0..=2 {
                    let out = solve(&rows, terminal, l, k, rule, start);
                    let mut bound = 0.;
                    let mut gap_bound = 0.;
                    for t in (0..rows.len()).rev() {
                        let pair = rows[t];
                        let rho = if t > 0 && t % l == 0 {
                            out.input[t / l - 1] - out.difference[t]
                        } else {
                            0.
                        };
                        assert_eq!(out.residual[t], rho);
                        if rho != 0. {
                            sign[usize::from(rho > 0.)] = true;
                        }
                        let pmax = pair.into_iter().flat_map(|r| r.next).fold(0., f64::max);
                        let kappa = pair[0]
                            .next
                            .into_iter()
                            .flat_map(|a| pair[1].next.map(|b| (a - b).abs()))
                            .fold(0., f64::max);
                        bound += pmax * out.residual.get(t + 1).copied().unwrap_or(0.).abs();
                        for (s, r) in pair.into_iter().enumerate() {
                            let a = out.decisions[t][s];
                            let b = truth[t][s];
                            let w = (r.next[1] - r.next[0]).abs() * gap_bound;
                            assert!((a.gap - b.gap).abs() <= w + 1e-12);
                            assert!((a.value - b.value).abs() <= bound + 1e-12);
                            let d = (a.gap + r.penalty * (2. * r.p - 1.))
                                .hypot(2. * r.penalty * (r.p * (1. - r.p)).sqrt());
                            let mut err = (w / r.penalty).min(1.);
                            if w < d {
                                err = err.min(w * a.probability * (1. - a.probability) / (d - w));
                            }
                            assert!((a.probability - b.probability).abs() <= err + 1e-12);
                        }
                        gap_bound = rho.abs() + kappa * gap_bound;
                    }
                    for execute in 0..3 {
                        let mut z = 0.375;
                        let mut actual = 0.;
                        let mut correction = 0.;
                        let first = out.decisions[0];
                        let readout = (1. - z) * first[0].value + z * first[1].value;
                        for (t, pair) in rows.iter().enumerate() {
                            correction += z * out.residual[t];
                            let mut next = 0.;
                            for (s, r) in pair.iter().enumerate() {
                                let mass = if s == 0 { 1. - z } else { z };
                                let a = out.decisions[t][s];
                                let sigma = match execute {
                                    0 => a.probability,
                                    1 => f64::from(a.greedy),
                                    _ => r.p,
                                };
                                correction += mass * (a.probability - sigma) * a.gap;
                                let expectation = |v: [f64; 2]| (1. - sigma) * v[0] + sigma * v[1];
                                actual += mass * expectation(r.reward);
                                next += mass * expectation(r.next);
                            }
                            z = next;
                        }
                        actual += (1. - z) * terminal[0] + z * terminal[1];
                        near(readout - actual, correction);
                    }
                }
            }
        }
    }
    assert_eq!(sign, [true, true]);
}

#[test]
fn extreme_offsets_do_not_set_the_previous_gap() {
    let tiny = 2.0_f64.powi(-60);
    let switch = Row {
        next: [0., 1.],
        ..ZERO
    };
    let last = Row {
        reward: [1., tiny],
        next: [0., 1.],
        ..ZERO
    };
    let out = solve(&[[switch; 2], [ZERO, last]], [0., 1.], 2, 0, Jacobi, Zero);
    assert_eq!(out.decisions[1][1].gap, tiny);
    assert_eq!(out.decisions[1][1].greedy, 1);
    let huge = 2.0_f64.powi(60);
    let debit = Row {
        reward: [-huge; 2],
        ..ZERO
    };
    let a = solve(&[[debit; 2], [ONE; 2]], [huge; 2], 1, 0, Jacobi, Zero);
    assert_eq!(a.decisions[0][0].value, 1.);
    let mixed = Row {
        next: [0.5; 2],
        ..ONE
    };
    let b = solve(&[[mixed; 2]], [-1e300, 1e300], 1, 0, Newton, Zero);
    assert_eq!(b.decisions[0][0].value, 1.);
}

#[test]
fn count_full_work_for_uneven_and_single_blocks() {
    let rows = model(13);
    let a = solve(&rows, [0., 1.], 3, 2, Newton, Prior);
    assert_eq!(
        a.work,
        Work {
            pairs: 39,
            slope_rows: 52,
            derivatives: 52,
            products: 16,
            tangents: 10,
            corrections: 8,
            shifts: 0,
            prior_rows: 26,
            prior_compositions: 8,
            compositions: 9,
            applications: 12,
            offset_compositions: 3,
            offset_applications: 4,
            offset_additions: 26
        }
    );
    let b = solve(&rows, [0., 1.], 13, 0, Posterior, Terminal);
    assert_eq!(
        b.work,
        Work {
            pairs: 13,
            offset_additions: 26,
            ..Work::default()
        }
    );
    let c = solve(&rows, [0., 1.], 3, 2, Jacobi, Zero);
    assert_eq!(
        c.work,
        Work {
            pairs: 39,
            shifts: 8,
            offset_compositions: 3,
            offset_applications: 4,
            offset_additions: 26,
            ..Work::default()
        }
    );
}

#[test]
fn increments_recover_a_rounded_away_intercept() {
    let tiny = 2.0_f64.powi(-60);
    let follow = Row {
        next: [0., 1.],
        ..ZERO
    };
    let add = Row {
        next: [1.; 2],
        reward: [tiny; 2],
        ..ZERO
    };
    let rows = [[follow; 2], [ONE, add], [ZERO, ONE]];
    let exact = exact(&rows, [0., 1.]);
    assert_eq!((exact[0][0].gap, exact[0][0].greedy), (tiny, 1));
    for rule in [Newton, Posterior, Midpoint] {
        for k in [1, 2, 3, 4] {
            let out = solve(&rows, [0., 1.], 1, k, rule, Terminal);
            let actual = (out.input[0], out.residual[1], out.decisions[0][0].greedy);
            if k == 1 {
                assert_eq!(actual, (0., -tiny, 0));
            } else {
                assert_eq!(actual, (tiny, 0., 1));
            }
        }
    }
    compare(
        &solve(&rows, [0., 1.], 1, 1, Jacobi, Terminal).decisions,
        &exact,
    );
}

#[test]
fn invalid_inputs_and_work_overflow_are_rejected() {
    let bad = |r: Row, terminal, stride, rounds| {
        let run = || solve(&[[ZERO, r]], terminal, stride, rounds, Newton, Zero);
        assert!(std::panic::catch_unwind(run).is_err());
    };
    for p in [0., 1., f64::NAN] {
        bad(Row { p, ..ZERO }, [0., 1.], 1, 0);
    }
    bad(
        Row {
            penalty: 0.,
            ..ZERO
        },
        [0., 1.],
        1,
        0,
    );
    bad(
        Row {
            next: [0., 1.1],
            ..ZERO
        },
        [0., 1.],
        1,
        0,
    );
    bad(
        Row {
            reward: [0., f64::INFINITY],
            ..ZERO
        },
        [0., 1.],
        1,
        0,
    );
    bad(ZERO, [-f64::MAX, f64::MAX], 1, 0);
    bad(ZERO, [0., 1.], 0, 0);
    bad(ZERO, [0., 1.], 2, 0);
    bad(ZERO, [0., 1.], 1, usize::MAX);
}
