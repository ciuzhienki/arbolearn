//! A fixed control law is a root followed by one chance node per move.

use super::{Branch, Error, Mdp};

fn terminal(rows: Vec<Vec<Branch>>) -> Mdp {
    let width = rows.len();
    Mdp::new(0, vec![rows, vec![vec![]; width]]).unwrap()
}

#[test]
fn keep_small_rewards_across_the_policy_chance_boundary() {
    let big = 2_f64.powi(54);
    let pos = vec![Branch::new(0.5, 1, 2. * big), Branch::new(0.5, 1, 2.)];
    let neg = vec![Branch::new(1., 1, -big)];
    let zero = vec![Branch::new(1., 1, 0.)];
    let mix = [[0.5, 0.5, 0.], [0.; 3]];
    let base = [[0., 0., 1.], [0.; 3]];
    for rows in [
        vec![pos.clone(), neg.clone(), zero.clone()],
        vec![neg, pos.into_iter().rev().collect(), zero],
    ] {
        let model = terminal(rows);
        let values = model.evaluate_mixture(&mix, 1., 1).unwrap();
        assert_eq!(values, [0.5, 0.]);
        let tree = model.policy_model(&mix).unwrap();
        assert_eq!(
            tree.evaluate_policy(&[Some(0), None], 1., 1).unwrap(),
            values
        );
        let report = model.compare_mixtures(&base, &mix, 1., 1).unwrap();
        assert_eq!(report.change(), 0.5);
        assert_eq!(report.states.first().unwrap().contribution, 0.5);
        assert_eq!(report.residual(), 0.);
    }
}

#[test]
fn keep_a_rare_joint_outcome_until_its_payoff_is_known() {
    let probability = 1e-200;
    let model = terminal(vec![
        vec![Branch::new(1., 1, 0.)],
        vec![Branch::new(1., 1, 0.), Branch::new(probability, 1, 1e300)],
    ]);
    let mix = [[1., probability], [0.; 2]];
    let base = [[1., 0.], [0.; 2]];
    let v = model.evaluate_mixture(&mix, 1., 1).unwrap();
    assert_eq!(v, [1e-100, 0.]);
    assert_eq!(model.backup_mixture(&mix, 1., &[0., f64::NAN]).unwrap(), v);
    let report = model.compare_mixtures(&base, &mix, 1., 1).unwrap();
    assert_eq!(report.change(), 1e-100);
    assert_eq!(report.residual(), 0.);
}

#[test]
fn a_nonfinite_action_cannot_vanish_in_an_outer_cancellation() {
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 1, f64::MAX)],
                vec![Branch::new(1., 1, -f64::MAX)],
            ],
            vec![vec![Branch::new(1., 1, f64::MAX)], vec![]],
        ],
    )
    .unwrap();
    assert_eq!(
        model.evaluate_mixture(&[[0.5, 0.5], [1., 0.]], 1., 2),
        Err(Error::NonFinite)
    );
}

#[test]
fn small_dyadic_laws_match_integer_enumeration_under_reordering() {
    let mut seed = 0x589cbb21_u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 48) as i64) - 32768
    };
    for order in 0..64 {
        let mut total = 0_i64;
        let mut probabilities = vec![1., 2., 0., 5.];
        let mut actions = Vec::new();
        for &p in &probabilities {
            let mut outcomes = vec![];
            for q in [1, 1, 2, 4] {
                let r = draw();
                total += p as i64 * q * r;
                outcomes.push(Branch::new(q as f64 / 8., 1, r as f64));
            }
            outcomes.rotate_left(order % 4);
            if p == 0. {
                outcomes.clear();
            }
            actions.push(outcomes);
        }
        actions.rotate_left((order / 4) % 4);
        probabilities.rotate_left((order / 4) % 4);
        for p in &mut probabilities {
            *p /= 8.;
        }
        let model = terminal(actions);
        let policy = [probabilities, vec![0.; 4]];
        assert_eq!(
            model.evaluate_mixture(&policy, 0.875, 2).unwrap(),
            [total as f64 / 64., 0.]
        );
    }
}

#[test]
fn reuse_a_common_successor_only_after_proving_the_reduction() {
    let big = 2_f64.powi(54);
    let model = Mdp::new(
        0,
        vec![vec![
            vec![Branch::new(0.5, 0, 2. * big), Branch::new(0.5, 0, 2.)],
            vec![Branch::new(1., 0, -big)],
        ]],
    )
    .unwrap();
    let law = super::Plan::mixture(&model, &[[0.5, 0.5]]).unwrap();
    assert_eq!(law.common.len(), 1);
    let want = (0..48).fold(0., |x, _| 0.97_f64.mul_add(x, 0.5));
    assert_eq!(law.evaluate(0.97, 48).unwrap(), [want]);
    let lost = terminal(vec![
        vec![Branch::new(1., 1, big)],
        vec![Branch::new(1., 1, 1.)],
    ]);
    assert!(
        super::Plan::mixture(&lost, &[[0.5, 0.5], [0.; 2]])
            .unwrap()
            .common
            .is_empty()
    );
    let mass = terminal(vec![
        vec![Branch::new(1., 1, 1.)],
        vec![Branch::new(1., 1, 1.)],
    ]);
    // The shared reward and transition have exactly the action mass.
    // Dividing by that mass is now part of the cache proof.
    let plan = super::Plan::mixture(&mass, &[[1., 1e-200], [0.; 2]]).unwrap();
    assert_eq!(plan.common.len(), 1);
    assert_eq!(plan.evaluate(1., 1).unwrap(), [1., 0.]);

    // Extra mass *inside* a chance node cannot cancel the action
    // denominator. Even an increment invisible to f64 must block reuse.
    let chance = terminal(vec![
        vec![Branch::new(1., 1, 0.), Branch::new(1e-200, 1, 0.)],
        vec![Branch::new(1., 1, 0.)],
    ]);
    let plan = super::Plan::mixture(&chance, &[[0.5, 0.5], [0.; 2]]).unwrap();
    assert!(plan.common.is_empty());
}

#[test]
fn splitting_an_identical_edge_preserves_the_single_action_backup() {
    let tiny = f64::from_bits(1);
    let eps = f64::EPSILON;
    for (reward, gamma, next, expected) in [
        (-1., 1. - eps, 1. + eps, -(eps * eps)),
        (tiny, 0.5, tiny, 2. * tiny),
        (-tiny, 0.5, -tiny, -2. * tiny),
    ] {
        // One rounding keeps -eps². On either side of zero, 1.5 units
        // of the smallest subnormal round to the even neighbor.
        assert_ne!(gamma * next + reward, expected);
        let model = Mdp::new(
            0,
            vec![
                vec![
                    vec![Branch::new(1., 1, reward)],
                    vec![Branch::new(0.25, 1, reward), Branch::new(0.75, 1, reward)],
                ],
                vec![vec![Branch::new(1., 2, next)], vec![]],
                vec![vec![], vec![]],
            ],
        )
        .unwrap();
        let want = [expected, next, 0.];
        for action in [0, 1] {
            let policy = [Some(action), Some(0), None];
            assert_eq!(model.evaluate_policy(&policy, gamma, 2).unwrap(), want);
            assert_eq!(
                model.action_value(0, action, gamma, &want).unwrap(),
                expected
            );
        }
        for p in [0.125, 0.5, 0.875, eps / 2.] {
            let policy = [[p, 1. - p], [1., 0.], [0.; 2]];
            let law = super::Plan::mixture(&model, &policy).unwrap();
            assert_eq!(law.common.len(), 1);
            assert_eq!(law.evaluate(gamma, 2).unwrap(), want);
        }
        let result = model
            .iterate(gamma, 0., 2, crate::root::Rule::Visits)
            .unwrap();
        assert_eq!(result.policy.source.continuation(), want);
    }
}

#[test]
fn accepted_mass_cannot_overflow_a_convex_policy_value() {
    let mut actions = vec![vec![Branch::new(1., 1, f64::MAX)]; 10];
    actions.push(vec![Branch::new(1., 1, f64::MAX.next_down())]);
    let mdp = terminal(actions);
    let value = mdp
        .evaluate_mixture(&[[1. / 11.; 11], [0.; 11]], 1., 1)
        .unwrap();
    assert!(value.first().unwrap().is_finite());

    let mut actions = vec![vec![Branch::new(1., 1, f64::MAX)]; 9];
    actions.push(vec![Branch::new(1., 1, f64::MAX.next_down())]);
    let mdp = terminal(actions);
    let value = mdp.evaluate_mixture(&[[0.1; 10], [0.; 10]], 1., 1).unwrap();
    assert!(*value.first().unwrap() >= f64::MAX.next_down());
}

#[test]
fn mixed_backup_has_one_rounding_boundary_for_policy_and_chance() {
    let big = 2_f64.powi(54);
    let model = terminal(vec![
        vec![Branch::new(0.5, 1, 2. * big), Branch::new(0.5, 1, 2.)],
        vec![Branch::new(1., 1, -big)],
    ]);
    let values = model
        .evaluate_mixture(&[[0.5, 0.5], [0.; 2]], 1., 1)
        .unwrap();
    assert_eq!(values, [0.5, 0.]);
    let result = model.iterate(1., 0., 1, crate::root::Rule::Visits).unwrap();
    assert_eq!(result.policy.source.continuation(), values);
}

#[test]
fn chance_backup_keeps_reward_separate_from_a_large_continuation() {
    let big = 2_f64.powi(54);
    let mut outcomes = vec![Branch::new(0.5, 1, 1.), Branch::new(0.5, 2, -big)];
    for _ in 0..2 {
        let model = Mdp::new(
            0,
            vec![
                vec![outcomes.clone()],
                vec![vec![Branch::new(1., 2, big)]],
                vec![vec![]],
            ],
        )
        .unwrap();
        let expected = [0.5, big, 0.];
        assert_eq!(
            model
                .evaluate_policy(&[Some(0), Some(0), None], 1., 2)
                .unwrap(),
            expected
        );
        assert_eq!(model.value_iteration(1., 0., 2).unwrap().values, expected);
        #[cfg(feature = "search")]
        {
            use crate::rl::planning::FiniteModel;
            let mut tree = FiniteModel::new(&model, 1., Some(&expected)).unwrap();
            assert_eq!(tree.nodes()[3].value, 0.5);
            tree.update_values(&[0.; 3]).unwrap();
            tree.update_values(&expected).unwrap();
            assert_eq!(tree.nodes()[3].value, 0.5);
        }
        outcomes.reverse();
    }
}

#[test]
fn a_single_rounding_decides_between_two_small_losses() {
    let eps = f64::EPSILON;
    let gamma = 1. - eps;
    let outside = -0.5 * eps * eps;
    // The first action yields -1 + (1-eps)(1+eps) = -eps².
    // Rounding the product first makes it look better than the second.
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 1, -1.)],
                vec![Branch::new(1., 2, outside)],
            ],
            vec![vec![Branch::new(1., 2, 1. + eps)], vec![]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let exact = model.value_iteration(gamma, 0., 3).unwrap();
    assert_eq!(exact.actions, [Some(1), Some(0), None]);
    assert_eq!(exact.values, [outside, 1. + eps, 0.]);
    assert_eq!(
        model.action_value(0, 0, gamma, &exact.values),
        Ok(-(eps * eps))
    );
}

#[test]
fn common_successor_checks_each_extreme_before_averaging_rewards() {
    // Write M = 2^1024 and u = 2^971. The last finite value is M-u.
    // The exact upper branches are M-3u/4 and M-3u/8. Rounding the
    // product separately gets both decisions at M-u/2 wrong.
    let next = f64::MAX.next_down().next_down();
    for (gamma, power, offset, finite) in [(0.75_f64, 1022, 1_u64, true), (0.875, 1021, 7, false)] {
        let base = 2f64.powi(power).to_bits() + offset;
        let reward = |n| f64::from_bits(base + n);
        let (lo, mean, hi) = (reward(0), reward(1), reward(2));
        assert_eq!(gamma.mul_add(next, mean), f64::MAX);
        assert_eq!(gamma.mul_add(next, hi).is_finite(), finite);
        assert_ne!((gamma * next + hi).is_finite(), finite);
        for [a, b] in [[lo, hi], [hi, lo]] {
            let model = Mdp::new(
                0,
                vec![
                    vec![vec![Branch::new(1., 1, a)], vec![Branch::new(1., 1, b)]],
                    vec![vec![Branch::new(1., 2, next)], vec![]],
                    vec![vec![], vec![]],
                ],
            )
            .unwrap();
            let policy = [[0.5; 2], [1., 0.], [0.; 2]];
            let plan = super::Plan::mixture(&model, &policy).unwrap();
            assert_eq!(plan.common.len(), 1);
            if finite {
                assert_eq!(plan.evaluate(gamma, 2).unwrap(), [f64::MAX, next, 0.]);
            } else {
                assert_eq!(plan.evaluate(gamma, 2).unwrap_err(), Error::NonFinite);
            }
        }
    }
}

#[test]
fn policy_mass_survives_the_joint_backup_and_the_common_successor_cache() {
    let b = 2_f64.powi(54);
    let e = f64::EPSILON;
    let base = [[0., 0., 1.], [0.; 3]];
    let mixed = [[0.625, 0.125, 0.25 + e], [0.; 3]];
    let model = terminal(vec![
        vec![Branch::new(0.5, 1, -2. * b), Branch::new(0.5, 1, 1.)],
        vec![Branch::new(1., 1, 5. * b)],
        vec![Branch::new(1., 1, 0.)],
    ]);
    let expected = 0.3125 / (1. + e);
    assert_eq!(
        model.evaluate_mixture(&mixed, 1., 1).unwrap(),
        [expected, 0.]
    );
    let report = model.compare_mixtures(&base, &mixed, 1., 1).unwrap();
    assert_eq!(report.change(), expected);
    assert_eq!(report.states.first().unwrap().contribution, expected);
    assert_eq!(report.residual(), 0.);

    // Rounding the numerator alone before dividing makes this zero.
    let unit = f64::from_bits(1);
    let tiny = terminal(vec![
        vec![Branch::new(1., 1, unit)],
        vec![Branch::new(1., 1, 0.)],
    ]);
    let policy = [[0.5, 0.5 - e], [0., 0.]];
    assert_eq!(tiny.evaluate_mixture(&policy, 1., 1).unwrap(), [unit, 0.]);
}

#[test]
fn distinct_raw_policies_can_have_the_same_rounded_probabilities() {
    let b = 2_f64.powi(54);
    let e = f64::EPSILON;
    let returns = [-b, 5. * b, 0.];
    let model = terminal(returns.map(|q| vec![Branch::new(1., 1, q)]).into());
    let old = [[0.625, 0.125, 0.25], [0.; 3]];
    let new = [[0.625 - e / 2., 0.125 - e / 8., 0.25 - e / 4.], [0.; 3]];
    let mass = crate::root::decision_mass(new[0].into_iter()).unwrap();
    assert_eq!(new[0].map(|p| p / mass), old[0]);
    let expected = crate::root::evaluate_policy(&new[0], &returns).unwrap();
    assert_eq!(expected, (-0.5_f64).next_down());
    let report = model.compare_mixtures(&old, &new, 1., 1).unwrap();
    assert_eq!(report.change(), expected);
    assert_eq!(report.states.first().unwrap().contribution, expected);
    assert_eq!(report.residual(), 0.);
}

#[test]
fn tiny_policy_change_keeps_its_sign_before_a_large_shared_future() {
    let b = 2_f64.powi(54);
    let e = f64::EPSILON;
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 1, -0.5)],
                vec![Branch::new(1., 1, 0.)],
                vec![Branch::new(1., 1, 0.)],
            ],
            vec![vec![Branch::new(1., 2, b)], vec![], vec![]],
            vec![vec![]; 3],
        ],
    )
    .unwrap();
    let old = [[0.5, 0., 0.5 - e], [1., 0., 0.], [0.; 3]];
    let new = [[0.625, 0.125, 0.25 + e], old[1], old[2]];
    let report = model.compare_mixtures(&old, &new, 1., 2).unwrap();
    assert_eq!(report.change(), 0.);
    let expected = -0.3125 / (1. + e) + 0.25 / (1. - e);
    assert!((report.states.first().unwrap().contribution - expected).abs() < 1e-16);
    let reversed = model.compare_mixtures(&new, &old, 1., 2).unwrap();
    assert_eq!(
        reversed.states.first().unwrap().contribution,
        -report.states.first().unwrap().contribution
    );
}

#[test]
fn measured_unit_mass_obeys_the_same_rounding_at_both_levels() {
    // The exact sum is just below 1 but the measured mass is one.
    // All three dot products have the same halfway tie to even.
    let p = [0.5, 0.5_f64.next_down()];
    let q = [f64::from_bits(1), 0.];
    let root = crate::root::evaluate_policy(&p, &q).unwrap();
    assert_eq!(root, 0.);
    let action = terminal(q.map(|r| vec![Branch::new(1., 1, r)]).into());
    let chance = terminal(vec![vec![
        Branch::new(p[0], 1, q[0]),
        Branch::new(p[1], 1, q[1]),
    ]]);
    assert_eq!(
        action.evaluate_mixture(&[p, [0.; 2]], 1., 1).unwrap(),
        [root, 0.]
    );
    assert_eq!(
        chance.evaluate_policy(&[Some(0), None], 1., 1).unwrap(),
        [root, 0.]
    );
}

#[test]
fn a_rounded_chance_law_does_not_charge_for_a_shared_future() {
    // Three stored copies of 1/3 lose 2^-54 in their exact sum.
    // Multiplying only this action's future by that mass would
    // change a +0.5 improvement to a -0.5 loss.
    let b = 2_f64.powi(54);
    for sign in [1., -1.] {
        let model = Mdp::new(
            0,
            vec![
                vec![
                    vec![Branch::new(1., 1, 0.)],
                    [0., 0.5, 1.]
                        .map(|r| Branch::new(1. / 3., 1, r * sign))
                        .into(),
                ],
                vec![vec![Branch::new(1., 2, b * sign)], vec![]],
                vec![vec![]; 2],
            ],
        )
        .unwrap();
        let base = [Some(0), Some(0), None];
        let target = [Some(1), Some(0), None];
        let fixed = model.compare_policies(&base, &target, 1., 2).unwrap();
        let old = [[1., 0.], [1., 0.], [0.; 2]];
        let new = [[0.5, 0.5], old[1], old[2]];
        let mixed = model.compare_mixtures(&old, &new, 1., 2).unwrap();
        let reverse = model.compare_mixtures(&new, &old, 1., 2).unwrap();
        assert_eq!(fixed.states.first().unwrap().contribution, 0.5 * sign);
        assert_eq!(mixed.states.first().unwrap().contribution, 0.25 * sign);
        assert_eq!(reverse.states.first().unwrap().contribution, -0.25 * sign);
    }
}

#[test]
fn chance_rewards_and_futures_must_use_the_same_weight() {
    let w = [0.75, 0.25 - 2_f64.powi(-54)];
    for sign in [1., -1.] {
        let a = sign * 2_f64.powi(55);
        let b = a - sign * 4.;
        let expected = crate::root::evaluate_policy(&w, &[0., b - a]).unwrap();
        let model = Mdp::new(
            0,
            vec![
                vec![
                    vec![Branch::new(w[0], 0, -b), Branch::new(w[1], 0, -a)],
                    vec![Branch::new(w[0], 0, b), Branch::new(w[1], 1, b)],
                ],
                vec![vec![Branch::new(1., 1, 0.)], vec![]],
            ],
        )
        .unwrap();
        // Both actions have branch returns [0, b-a]. Collapsing
        // only the constant component can even flip the sign.
        assert_eq!(model.action_value(0, 0, 1., &[b, 0.]), Ok(expected));
        assert_eq!(model.action_value(0, 1, 1., &[-b, -a]), Ok(expected));
    }
}
