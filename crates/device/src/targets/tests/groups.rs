//! Row grouping, tail lanes and cancellation recovery.

use super::*;

#[test]
fn exploration_keeps_order_across_four_rows_and_partial_groups() {
    for n in [33, 39, 40, 43, 48, 50, 56, 59, 64] {
        for batch in 1..=11 {
            let mut values = Vec::new();
            let mut scores = Vec::new();
            let mut eligible = Vec::new();
            let rule = Rule::EpsilonGreedy(0.23);
            for row in 0..batch {
                let first = scores.len();
                for i in 0..n {
                    let on = (i + row) % 7 != 0;
                    eligible.push(on);
                    scores.push(if !on {
                        f64::NAN
                    } else if row == 2 {
                        if i == 0 { -0. } else { 0. }
                    } else {
                        ((i * 17 + row * 3) % 19) as f64 - row as f64 * 0.91
                    });
                }
                let mut policy = vec![0.; n];
                values.push(
                    rule.write_targets(
                        &scores[first..],
                        None,
                        Some(&eligible[first..]),
                        &mut policy,
                    )
                    .unwrap(),
                );
            }
            let read = |s: &[f64]| TargetColumns::values(n, s, None, Some(&eligible), rule, 1);
            let result = read(&scores).unwrap();
            assert_eq!(result.len(), batch);
            for (i, (x, y)) in result.iter().zip(values).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "n={n} batch={batch} row={i}");
            }
            let bad = batch - 1;
            let i = usize::from(bad % 7 == 0);
            scores[bad * n + i] = f64::INFINITY;
            assert_eq!(read(&scores), Err(Error::Numerical { row: bad }));
        }
    }
}

#[test]
fn visit_tails_keep_scalar_order_and_the_first_invalid_row() {
    for width in 8..=16 {
        let n = 11 * width;
        let scores: Vec<_> = (0..n)
            .map(|i| ((i * 31 + i / 9) % 109) as f64 / 43. - 1.)
            .collect();
        let mut critic = scores.iter().rev().copied().collect::<Vec<_>>();
        let eligible: Vec<_> = (0..n).map(|i| i % 5 != 2 || (i + 1) % width == 0).collect();
        let counts: Vec<_> = (0..n).map(|i| (i * 3767 % 741) as u32).collect();
        let last = width - 1;
        critic[last] = 0.125;
        for second in [None, Some(critic.as_slice())] {
            let view = RootReadout {
                actions: width,
                scores: &scores,
                critic: second,
                visits: Some(&counts),
                eligible: Some(&eligible),
                workers: 1,
                rule: Rule::Visits,
            };
            let result = view.targets().unwrap();
            assert_eq!(view.values().unwrap(), result.value);
            for (i, (dst, pi)) in result
                .value
                .iter()
                .zip(result.policy.chunks_exact(width))
                .enumerate()
            {
                let range = i * width..(i + 1) * width;
                let mut reference = vec![0.; width];
                let x = VisitRow {
                    scores: &scores[range.clone()],
                    visits: &counts[range.clone()],
                    critic: second.map(|q| &q[range.clone()]),
                    eligible: Some(&eligible[range]),
                }
                .read_by(|&v| v, |&n| n, |&b| b, Some(&mut reference))
                .unwrap();
                assert_eq!(x.to_bits(), dst.to_bits());
                assert_eq!(pi, reference);
            }
        }
        for row in [3, 8] {
            critic[row * width + last] = f64::INFINITY;
        }
        let bad = RootReadout {
            actions: width,
            scores: &scores,
            critic: Some(&critic),
            visits: Some(&counts),
            eligible: Some(&eligible),
            workers: 4,
            rule: Rule::Visits,
        };
        assert_eq!(bad.values(), Err(Error::Numerical { row: 3 }));
    }
}

#[test]
fn a_single_cancelled_dot_retries_with_the_same_mask_and_payoff() {
    for n in 8..=16 {
        let mut q = vec![0.375; 4 * n];
        let mut mask = vec![true; 4 * n];
        let counts = vec![3; 4 * n];
        q[n..2 * n].fill(0.);
        q[n] = 1.;
        q[n + 1] = f64::NAN;
        mask[n + 1] = false;
        q[2 * n - 1] = -1.;
        let x = vec![12.; 4 * n];
        for (selector, critic) in [(&q, None), (&x, Some(q.as_slice()))] {
            let view = RootReadout {
                actions: n,
                scores: selector,
                critic,
                visits: Some(&counts),
                eligible: Some(&mask),
                workers: 1,
                rule: Rule::Visits,
            };
            let targets = view.targets().unwrap();
            assert_eq!(targets.value, [0.375, 0., 0.375, 0.375]);
            assert_eq!(view.values().unwrap(), targets.value);
            assert_eq!(targets.policy[n + 1], 0.);
            assert_eq!(targets.policy[n], 1. / (n - 1) as f64);
            assert_eq!(targets.policy[3 * n], 1. / n as f64);
        }
    }
}
