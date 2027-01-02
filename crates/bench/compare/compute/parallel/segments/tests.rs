use super::*;

fn game(width: usize) -> Table {
    let mut t = Table::new(7, width);
    for s in 0..7 {
        let choices: Vec<_> = (0..width)
            .map(|a| {
                let w = if s == 4 && a == 0 {
                    32767
                } else {
                    (a + 2 * s) % 9 + 1
                };
                let reward = ((s + 2 * a) % 17) as f64 / 32. - 0.25;
                (w as u32, ((s + 3 * a + 2) % 7) as u32, reward)
            })
            .collect();
        t.row(s, (s % 2) as u32, 0.125 * (s as f64 - 4.), &choices);
    }
    t
}

#[test]
fn end_is_exclusive_even_on_a_grid_point() {
    for odd in [1, 3, 65535, 131071] {
        assert_eq!(kernel::boundary(1, odd, 131072, odd), 0);
        assert_eq!(kernel::boundary(1, odd + 1, 131072, odd), 1);
        assert_eq!(kernel::boundary(4096, 0, 8388352, odd), 0);
        assert_eq!(kernel::boundary(4096, 8388352, 8388352, odd), 4096);
    }
}

#[test]
fn reverse_kl_with_a_known_solution() {
    let mut t = Table::new(2, 2);
    t.row(0, 0, -1., &[(2, 1, 0.), (2, 1, 1.)]);
    t.row(1, 1, 0., &[(1, 1, 0.), (1, 1, 0.)]);
    let mut out = Buffer::new(2, 2, &[(0, 0)]);
    out.cpu(&t, 2_f64.sqrt());
    let a = out.output(&t, 0);
    let p = 1. / 2_f64.sqrt();
    assert_eq!(a.action, 1);
    assert_eq!(a.counts, [1, 1]);
    assert!((a.policy[1] - p).abs() < 1e-13);
    assert!((out.policies[2] - p).abs() < 1e-13);
    assert!((a.value - (2. * p - 1.) / 3.).abs() < 1e-13);
    t.row(0, 1, -1., &[(2, 1, 0.), (2, 1, 1.)]);
    out.cpu(&t, 2_f64.sqrt());
    let b = out.output(&t, 0);
    assert!((b.policy[0] - p).abs() < 1e-13);
    assert_eq!(b.action, 0);
    assert!((b.value - (1. - 2. * p) / 3.).abs() < 1e-13);
}

#[test]
fn depth_waves_match_topological_order_and_leave_no_unused_credits() {
    let roots = [(2, 1), (0, u32::MAX), (5, 1055), (4, 892), (2, 1)];
    let lanes = roots.len();
    for width in [2, 6, 24, 256] {
        let t = game(width);
        for budget in [1, 5, 17, 70, 390] {
            let mut serial = Buffer::new(width, budget, &roots);
            serial.cpu(&t, 0.25);
            let mut waves = Buffer::new(width, budget, &roots);
            let n = lanes * (budget + 1);
            waves.tree.fill(u32::MAX);
            waves.policies.fill(f64::NAN);
            for id in 0..n {
                kernel::initialize(id, lanes, n, &mut waves.tree, &waves.roots);
            }
            let depth = (0..lanes)
                .map(|j| serial.output(&t, j).depth)
                .max()
                .unwrap();
            for level in 0..depth {
                for id in (0..n).rev() {
                    kernel::expand(
                        id,
                        level,
                        lanes,
                        width,
                        t.edges,
                        &t.table,
                        &waves.roots,
                        &mut waves.tree,
                    );
                }
            }
            for level in (0..=depth).rev() {
                for id in 0..n {
                    kernel::propagate(
                        id,
                        level,
                        lanes,
                        width,
                        t.edges,
                        0.25,
                        &t.table,
                        &t.data,
                        &waves.tree,
                        &mut waves.values,
                        &mut waves.policies,
                    );
                }
            }
            assert_eq!(waves.tree, serial.tree);
            assert_eq!(waves.values, serial.values);
            assert_eq!(waves.policies, serial.policies);
            assert_eq!(waves.output(&t, 0).policy, waves.output(&t, 4).policy);
            for (j, &root) in roots.iter().enumerate() {
                let mut one = Buffer::new(width, budget, &[root]);
                one.cpu(&t, 0.25);
                assert_eq!(one.output(&t, 0).counts, waves.output(&t, j).counts);
                assert_eq!(one.output(&t, 0).policy, waves.output(&t, j).policy);
            }
        }
    }
}

#[test]
fn controls_obey_the_same_transition_limit() {
    let t = game(6);
    for tag in [
        "T16", "T4", "W16", "M4", "U16", "V16", "P16", "Q16", "R4", "K0.25",
    ] {
        for budget in [70, 390] {
            let (result, padded) = search(&t, tag, budget, 3);
            assert!(result.value.is_finite() && result.depth > 0 && padded <= budget);
            assert_eq!(result.counts.iter().sum::<u32>() as usize, budget);
            assert!(result.counts[result.action] > 0);
            assert!((result.policy.iter().sum::<f64>() - 1.).abs() < 1e-10);
        }
    }
}
