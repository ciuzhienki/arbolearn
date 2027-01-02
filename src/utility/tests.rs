use super::*;

#[test]
fn a_branch_keeps_the_residual_when_the_incoming_reward_cancels_its_target() {
    let m = 2f64.powi(54);
    let step = Backup {
        reward: GeneralSum([-m, m, 3., 0.]),
        discount: 0.5,
    };
    let v = GeneralSum([2. * m, -2. * m, 4., 1.]);
    let q = GeneralSum([2. * m, -2., 2., 1.5]);
    for weight in [0., 2f64.powi(-54), 0.3, 1.] {
        let edge = step.then_target(v, q, weight);
        assert_eq!(edge.discount, 0.5 * weight);
        assert_eq!(edge.reward.0[0], -weight * m);
        assert_eq!(edge.reward.0[1], weight);
        assert_eq!(edge.reward.0[2], 3. + 0.5 * (4. - weight * 2.));
        let backed = edge.apply(q);
        assert_eq!(backed.0[0], 0.);
        assert_eq!(backed.0[1], 0.);
    }
    // Multiplying before subtracting would give 1 - 1 here.
    let edge = step.then_target(v, q, 2. / 3.);
    assert_eq!(edge.reward.0[3], 2f64.powi(-55));
}

#[test]
fn shaping_preserves_small_residuals_on_either_side_of_the_sum() {
    let edge = Backup {
        reward: GeneralSum([1., 1e16, -1e16, f64::MAX]),
        discount: 1.,
    };
    let current = GeneralSum([1e16, 1., -1e16, -f64::MAX]);
    let next = GeneralSum([1e16, -1e16, 1., -f64::MAX]);
    let expected = GeneralSum([1., -1., 1., f64::MAX]);
    assert_eq!(edge.td_error(current, next), expected);
    assert_eq!(edge.shaped(current, next).reward, expected);
    let closed = Backup {
        reward: 1.,
        discount: 0.,
    };
    assert_eq!(closed.td_error(3., f64::NAN), -2.);
    let d = f64::from_bits(1f64.to_bits() - 1);
    let residual = Backup {
        reward: 1.,
        discount: d,
    }
    .shaped(1e16, 1e16)
    .reward;
    assert_eq!(residual, 1. - (1. - d) * 1e16);
}

#[test]
fn continuation_keeps_independent_rounding_errors_until_the_next_cut() {
    let m = 2f64.powi(54);
    let edge = |v, discount| Backup {
        reward: GeneralSum(v),
        discount,
    };
    let middle = Continuation::new(GeneralSum([2., -2.])).prepend(edge([m, -m], 0.5));
    assert_eq!(middle.value(), GeneralSum([m, -m]));
    assert_eq!(
        middle.prepend(edge([-m, m], 1.)).value(),
        GeneralSum([1., -1.])
    );
    assert_eq!(
        middle
            .prepend(edge([3., 4.], 0.))
            .prepend(edge([-3., -4.], 1.))
            .value(),
        GeneralSum([0., 0.])
    );
    let zero_sum = |v| Backup {
        reward: ZeroSum(v),
        discount: 1.,
    };
    let value = Continuation::new(ZeroSum(1.))
        .prepend(zero_sum(m))
        .prepend(zero_sum(-m))
        .value();
    assert_eq!((value.of(0), value.of(1)), (1., -1.));
}

#[test]
fn another_players_correction_cannot_turn_a_strict_win_into_a_tie() {
    let half = 2f64.powi(-53);
    let m = 2f64.powi(54);
    let d = 1f64.next_down();
    let child = Continuation::new(GeneralSum([half.next_up(), 1.])).prepend(Backup {
        reward: GeneralSum([0., m]),
        discount: 1.,
    });
    assert_eq!(child.low, GeneralSum([0., 1.]));

    // Player zero beats a payoff of 1 by one ulp. Player one needs
    // the low word after cancelling the entire leading product.
    let total = child.prepend(Backup {
        reward: GeneralSum([1., -(m * d)]),
        discount: d,
    });
    assert_eq!(total.value(), GeneralSum([1f64.next_up(), d]));
    assert_eq!(total.low, GeneralSum([(-half).next_up(), 0.]));
}

#[test]
fn path_composition_preserves_each_players_coordinates_and_stops_at_zero() {
    fn check<U: Utility>(first: Backup<U>, second: Backup<U>, leaf: U) {
        assert_eq!(Backup::identity().then(first), first);
        assert_eq!(first.then(Backup::identity()), first);
        assert_eq!(
            first.then(second).apply(leaf),
            first.apply(second.apply(leaf))
        );
        let terminal = Backup {
            reward: leaf,
            discount: 0.,
        };
        assert_eq!(terminal.then(first), terminal);
        assert_eq!(first.then(terminal).apply(leaf), first.apply(leaf));
    }
    check(
        Backup {
            reward: 1.,
            discount: 0.5,
        },
        Backup {
            reward: -1.,
            discount: 0.25,
        },
        7.,
    );
    check(
        Backup {
            reward: ZeroSum(2.),
            discount: 1.,
        },
        Backup {
            reward: ZeroSum(-1.),
            discount: 0.25,
        },
        ZeroSum(8.),
    );
    check(
        Backup {
            reward: GeneralSum([2., -1.]),
            discount: 0.125,
        },
        Backup {
            reward: GeneralSum([-1., 4.]),
            discount: 0.5,
        },
        GeneralSum([2., 7.]),
    );
}

#[test]
fn ordinary_target_composition_matches_single_rounding_on_device() {
    let edge = Backup {
        reward: 0.3,
        discount: 0.9,
    };
    let branch = edge.then_target(0.6, 0.6, 0.5);
    assert_eq!(branch.reward, 0.57);
    assert_eq!(branch.apply(0.6), 0.84);
    let step = Backup {
        reward: 0.1,
        discount: 0.9,
    };
    assert_eq!(step.then_target(0.4, f64::NAN, 0.).reward, 0.46);
}

#[test]
fn one_rounding_for_every_edge_coordinate_and_path_segment() {
    let eps = f64::EPSILON;
    let edge = Backup {
        reward: GeneralSum([-1., 1.]),
        discount: 1. - eps,
    };
    let leaf = GeneralSum([1. + eps, -(1. + eps)]);
    let exact = GeneralSum([-eps * eps, eps * eps]);
    assert_eq!(edge.apply(leaf), exact);
    assert_eq!(
        edge.then(Backup {
            reward: leaf,
            discount: 0.
        })
        .reward,
        exact
    );
    assert_eq!(
        edge.then_target(leaf, GeneralSum([f64::NAN; 2]), 0.).reward,
        exact
    );
    let closed = Backup {
        discount: 0.,
        ..edge
    };
    assert_eq!(closed.apply(GeneralSum([f64::NAN; 2])), closed.reward);
}

#[test]
fn first_and_later_visits_keep_exact_ties_after_branch_correction() {
    let m = 2f64.powi(54);
    let value = GeneralSum([1., -m]);
    let step = Backup {
        reward: GeneralSum([-1., m]),
        discount: 1.,
    };
    // The intercept is far from zero. Rounding 1 - weight early would
    // still turn a tie into a gain or loss when the leaf is backed up.
    for weight in [0.41, 0.45, 0.5f64.next_down()] {
        let branch = step.then_target(value, value, weight);
        assert_eq!(branch.apply(value), GeneralSum([0., 0.]), "{weight}");
    }

    // The first visit now has value c². A later return G = Q - c
    // cancels it exactly, even though G is far from the prediction.
    let c = 11. / 16.;
    let q = 1. - 2f64.powi(-51);
    let later = q - c;
    let branch = Backup {
        reward: c * c - 1.,
        discount: 1.,
    }
    .then_target(1., q, c);
    assert_eq!(branch.apply(q), c * c);
    assert_eq!(branch.apply(later), 0.);
}

#[test]
fn an_oversized_correction_can_leave_a_small_representable_intercept() {
    let m = f64::MAX;
    let ulp = 2f64.powi(971);
    for sign in [-1., 1.] {
        for d in [0.125, 0.5, 0.75, 1.] {
            let step = Backup {
                reward: -sign * (d * m),
                discount: d,
            };
            let got = step.then_target(sign * m, -sign * (ulp * 0.5), 1.);
            let rounding = d.mul_add(m, -(d * m));
            assert_eq!(got.reward, sign * (d * (ulp * 0.5) + rounding));
        }
        let tiny = f64::from_bits(1);
        let step = Backup {
            reward: 0.,
            discount: tiny,
        };
        let got = step.then_target(sign * m, -sign * m, 1.);
        assert_eq!(got.reward, sign * (2. * tiny) * m);
    }
}

#[cfg(any(feature = "search", feature = "rl"))]
#[test]
fn interpolation_keeps_small_differences_on_both_sides_of_zero() {
    // Rounded once from the exact rational value of a + w * (b - a)
    // for the given binary64 inputs. In the last two cases b - a
    // overflows, and the two separately rounded products cancel.
    let m = f64::MAX;
    for (a, b, w, bits) in [
        (-0.27, 0.63, 0.3, 0xbc78_51eb_851e_b852),
        (0.63, -0.27, 0.7, 0x3c80_a3d7_0a3d_70a4),
        (0.75 * m, -m, 3. / 7., 0x7c7d_b6db_6db6_db6c),
        (0.25 * m, -m, 0.2, 0xfc6f_ffff_ffff_ffff),
    ] {
        let x = f64::from_bits(bits);
        let start = GeneralSum([a, -a, m]);
        let end = GeneralSum([b, -b, m]);
        assert_eq!(interpolate(start, end, w), GeneralSum([x, -x, m]));
        assert_eq!(interpolate(start, end, 0.), start);
        assert_eq!(interpolate(start, end, 1.), end);
    }
}
