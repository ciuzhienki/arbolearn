use super::*;
use crate::rl::End;
use std::cell::Cell;

// From the root, A followed by the controller gets 0, A followed by a fresh search gets 10.
// B gets 1. Even a perfect controller rollout prefers B to A.
#[test]
fn complete_controller_returns_can_misrank_actions_after_replanning() {
    let model = |&s: &u8, &a: &char| match (s, a) {
        (0, 'A') => Ok(Step::new(1, 0.)),
        (0, 'B') => Ok(Step::terminal(2, 1.)),
        (1, 'C') => Ok(Step::terminal(3, 0.)),
        (1, 'D') => Ok(Step::terminal(4, 10.)),
        _ => Err("illegal"),
    };
    let mut plan = RolloutPlan::new(0, model, 2, 1.).unwrap();
    assert_eq!(plan.advance(), None);
    assert_eq!(
        plan.rollout(|d, _| if d == 0 { 'A' } else { 'D' })
            .unwrap()
            .value,
        10.
    );
    let a = plan.rollout(|d, _| if d == 0 { 'A' } else { 'C' }).unwrap();
    let b = plan.rollout(|_, _| 'B').unwrap();
    assert!(b.value > a.value && !b.improved);
    assert_eq!(plan.actions().copied().collect::<String>(), "AD");
    assert_eq!(plan.advance().unwrap().action, 'A');
    assert_eq!(*plan.state(), 1);
    assert!(!plan.rollout(|_, _| 'C').unwrap().improved);
    assert_eq!(plan.value(), Some(10.));
    assert_eq!(plan.advance().unwrap().action, 'D');
    assert_eq!(plan.remaining(), 0);
    assert_eq!(
        plan.rollout(|_, _| 'D'),
        Err(Error::Search(sampled::Error::InvalidRoot))
    );
}

#[test]
fn suffix_values_keep_both_discounts_and_the_original_horizon() {
    let model = |&s: &u8, &a: &f64| {
        Ok::<_, ()>(Step {
            discount: if s == 1 { 0. } else { 0.5 },
            ..Step::new(s + 1, a)
        })
    };
    let mut plan = RolloutPlan::new(0, model, 4, 0.5).unwrap();
    let initial = plan.rollout(|_, _| 4.).unwrap();
    assert_eq!(initial.value, 5.);
    assert_eq!(initial.steps, 4);
    assert!(
        !plan
            .rollout(|i, _| if i < 2 { 4. } else { 8. })
            .unwrap()
            .improved
    );
    assert_eq!(plan.advance().unwrap().info, 5.);
    assert_eq!(plan.value(), Some(4.));
    assert_eq!(plan.advance().unwrap().info, 4.);
    assert_eq!(plan.value(), Some(5.));
    assert_eq!(plan.rollout(|_, _| 8.).unwrap().value, 10.);
    assert_eq!(plan.remaining(), 2);
    assert_eq!(plan.advance().unwrap().info, 10.);
    assert_eq!(plan.advance().unwrap().info, 8.);
    assert_eq!(plan.remaining(), 0);
    assert_eq!(plan.value(), None);
}

#[test]
fn failed_candidates_leave_the_incumbent_intact_and_a_cut_ends_the_path() {
    let model = |&s: &i32, &a: &f64| {
        if a == 0. {
            return Err("broken");
        }
        let mut step = Step::new(s + 1, a);
        if a == -1. {
            step.discount = 1.1;
        }
        if s == 2 {
            step.end = End::Truncated;
        }
        Ok(step)
    };
    assert!(RolloutPlan::new(0, model, 0, 1.).is_err());
    assert!(RolloutPlan::new(0, model, 7, f64::NAN).is_err());
    let mut plan = RolloutPlan::new(0, model, 7, 1.).unwrap();
    assert_eq!(plan.rollout(|_, _| 1.).unwrap().steps, 3);
    assert_eq!(
        plan.try_rollout(|i, _| if i == 2 { Err(13) } else { Ok(7.) }),
        Err(Error::Proposal(13))
    );
    for (a, cause) in [
        (0., Error::Dynamics("broken")),
        (-1., Error::Search(sampled::Error::InvalidDiscount)),
        (f64::MAX, Error::Search(sampled::Error::InvalidUtility)),
        (f64::NAN, Error::Search(sampled::Error::InvalidUtility)),
    ] {
        assert_eq!(plan.rollout(|_, _| a), Err(cause));
        assert_eq!(plan.value(), Some(3.));
        assert_eq!(plan.actions().len(), 3);
        assert_eq!(plan.remaining(), 7);
    }
    for i in 0..3 {
        assert_eq!(plan.advance().unwrap().info, f64::from(3 - i));
    }
    assert_eq!(plan.remaining(), 0);
    assert_eq!(plan.advance(), None);
}

#[test]
fn a_prefix_is_completed_from_the_resulting_state_and_can_end_early() {
    let step = |s: &i32, a: &i32| {
        Ok::<_, ()>(if *a == 0 {
            Step::terminal(*s, 0.)
        } else {
            Step::new(*s + *a, f64::from(*a))
        })
    };
    let mut plan = RolloutPlan::new(1, step, 3, 1.).unwrap();
    let trial = plan
        .try_prefix([3, 4], |i, s| {
            assert_eq!((i, *s), (2, 8));
            Ok::<_, ()>(*s)
        })
        .unwrap();
    assert_eq!(trial.value, 15.);
    assert_eq!(plan.actions().copied().collect::<Vec<_>>(), [3, 4, 8]);
    assert!(plan.try_prefix([99], |_, _| Err("incomplete")).is_err());
    assert_eq!(plan.value(), Some(15.));
    let cut = plan.try_prefix([1, 0, 2], |_, _| Err(())).unwrap();
    assert_eq!(cut.steps, 2);
    assert!(!cut.improved);
    assert_eq!(
        plan.try_prefix([7, 8, 9, 10], |_, _| Err(()))
            .unwrap()
            .value,
        24.
    );
    assert_eq!(plan.advance().unwrap().action, 7);
}

#[test]
fn a_small_terminal_gain_can_change_the_best_complete_path() {
    let m = 2f64.powi(54);
    let model = |&s: &u8, &r: &f64| Ok::<_, ()>(Step::new(s + 1, r));
    let mut plan = RolloutPlan::new(0, model, 3, 1.).unwrap();
    plan.rollout(|_, _| 0.).unwrap();
    let trial = plan.rollout(|i, _| [-m, m, 1.][i]).unwrap();
    assert_eq!(trial.value, 1.);
    assert!(trial.improved);
    assert_eq!(plan.advance().unwrap().action, -m);
    assert_eq!(plan.value(), Some(m));
    assert_eq!(plan.advance().unwrap().action, m);
    assert_eq!(plan.value(), Some(1.));
}

#[test]
fn truncation_bootstrap_flips_ranking_against_termination_and_skips_closed_edges() {
    let model = |&s: &u8, &a: &char| match (s, a) {
        (0, 'A') => Ok(Step {
            observation: 10,
            reward: 1.,
            discount: 0.5,
            end: End::Truncated,
        }),
        (0, 'B') => Ok(Step::terminal(20, 3.)),
        _ => Err("illegal"),
    };
    let calls = Cell::new(0);
    let tail = |s: &u8| {
        calls.set(calls.get() + 1);
        if *s == 10 { 20. } else { 100. }
    };
    let mut plan = RolloutPlan::new_with_tail(0, model, tail, 3, 0.5).unwrap();
    let b = plan.rollout(|_, _| 'B').unwrap();
    assert_eq!(b.value, 3.);
    assert_eq!(calls.get(), 0);
    let a = plan.rollout(|_, _| 'A').unwrap();
    assert_eq!(a.value, 6.);
    assert!(a.improved);
    assert_eq!(calls.get(), 1);
    let step = plan.advance().unwrap();
    assert_eq!((step.action, step.info), ('A', 6.));
    assert_eq!(plan.remaining(), 0);
    assert_eq!(plan.value(), None);
}

#[test]
fn horizon_cutoff_bootstraps_once_and_skips_zero_effective_discount() {
    let model = |&s: &u8, &a: &u8| {
        let discount = if s == 1 && a == 0 { 0. } else { 0.5 };
        Ok::<_, ()>(Step {
            observation: s + 1,
            reward: if s == 0 { 2. } else { 4. },
            discount: if s == 0 { 1. } else { discount },
            end: End::Continuing,
        })
    };
    let calls = Cell::new(0);
    let mut plan = RolloutPlan::new_with_tail(
        0,
        model,
        |&s: &u8| {
            calls.set(calls.get() + 1);
            assert_eq!(s, 2);
            8.
        },
        2,
        0.5,
    )
    .unwrap();
    let first = plan.rollout(|_, _| 1).unwrap();
    assert_eq!(first.steps, 2);
    assert_eq!(first.value, 5.);
    assert_eq!(calls.get(), 1);
    let zero_disc = plan.rollout(|_, _| 0).unwrap();
    assert_eq!(zero_disc.value, 4.);
    assert!(!zero_disc.improved);
    assert_eq!(calls.get(), 1);

    let mut gamma_zero = RolloutPlan::new_with_tail(
        0,
        |&s: &u8, &truncated: &bool| {
            Ok::<_, ()>(Step {
                observation: s + 1,
                reward: 2.,
                discount: 1.,
                end: if truncated {
                    End::Truncated
                } else {
                    End::Continuing
                },
            })
        },
        |_: &u8| panic!("zero gamma cannot bootstrap"),
        2,
        0.,
    )
    .unwrap();
    assert_eq!(gamma_zero.rollout(|_, _| false).unwrap().value, 2.);
    assert_eq!(gamma_zero.rollout(|_, _| true).unwrap().value, 2.);
}

#[test]
fn a_discount_cut_inside_a_path_leaves_a_bootstrapped_suffix() {
    let model = |&s: &u8, _: &()| {
        Ok::<_, ()>(Step {
            observation: s + 1,
            reward: 1.,
            discount: f64::from(s),
            end: End::Continuing,
        })
    };
    let mut plan = RolloutPlan::new_with_tail(0, model, |_: &u8| 8., 2, 0.5).unwrap();
    assert_eq!(plan.rollout(|_, _| ()).unwrap().value, 1.);
    plan.advance().unwrap();
    assert_eq!(plan.value(), Some(5.));
}

#[test]
fn advance_preserves_bootstrapped_suffix_values_and_remaining_horizon() {
    let model = |&s: &u8, &a: &u8| Ok::<_, ()>(Step::new(s + a, 1.));
    let calls = Cell::new(0);
    let mut plan = RolloutPlan::new_with_tail(
        0,
        model,
        |&s: &u8| {
            calls.set(calls.get() + 1);
            if s == 2 { 10. } else { 2. }
        },
        2,
        0.5,
    )
    .unwrap();
    let initial = plan.rollout(|_, _| 1).unwrap();
    assert_eq!(initial.value, 4.);
    assert_eq!(calls.get(), 1);
    let first = plan.advance().unwrap();
    assert_eq!((first.action, first.info), (1, 4.));
    assert_eq!(plan.remaining(), 1);
    assert_eq!(plan.value(), Some(6.));
    let worse = plan.rollout(|_, _| 2).unwrap();
    assert_eq!(worse.value, 2.);
    assert!(!worse.improved);
    assert_eq!(calls.get(), 2);
    assert_eq!(plan.value(), Some(6.));
    let second = plan.advance().unwrap();
    assert_eq!((second.action, second.info), (1, 6.));
    assert_eq!(plan.remaining(), 0);
    assert_eq!(plan.value(), None);
}

#[test]
fn invalid_tail_inputs_and_non_finite_estimates_preserve_incumbent() {
    let model = |&s: &i32, &a: &f64| {
        Ok::<_, ()>(Step {
            observation: s + 1,
            reward: if a == 4. { f64::MAX } else { 2. },
            discount: 0.5,
            end: End::Truncated,
        })
    };
    let dummy_tail = |_: &i32| 0.;
    assert_eq!(
        RolloutPlan::new_with_tail(0, model, dummy_tail, 0, 1.).err(),
        Some(sampled::Error::InvalidConfig)
    );
    for bad_gamma in [-0.1, 1.1, f64::NAN] {
        assert_eq!(
            RolloutPlan::new_with_tail(0, model, dummy_tail, 2, bad_gamma).err(),
            Some(sampled::Error::InvalidDiscount)
        );
    }

    let tail_values = [4., f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX];
    let mut index = 0;
    let mut plan = RolloutPlan::new_with_tail(
        0,
        model,
        |_: &i32| {
            let v = tail_values[index];
            index += 1;
            v
        },
        2,
        1.,
    )
    .unwrap();
    assert_eq!(plan.rollout(|_, _| 0.).unwrap().value, 4.);
    for a in [1., 2., 3., 4.] {
        assert_eq!(
            plan.rollout(|_, _| a),
            Err(Error::Search(sampled::Error::InvalidUtility))
        );
        assert_eq!(plan.value(), Some(4.));
        assert_eq!(plan.actions().len(), 1);
        assert_eq!(*plan.state(), 0);
        assert_eq!(plan.remaining(), 2);
    }

    let default_plan: RolloutPlan<i32, f64, _> = RolloutPlan::new(0, model, 2, 1.).unwrap();
    assert_eq!(default_plan.remaining(), 2);
}

#[test]
fn rebase_replays_only_unplayed_actions_and_extends_the_new_horizon() {
    let model = |&s: &i32, &a: &i32| Ok::<_, ()>(Step::new(s + a, f64::from(s)));
    let mut plan = RolloutPlan::new_with_tail(10, model, |s| f64::from(*s), 3, 1.).unwrap();
    plan.rollout(|i, _| (i + 1) as i32).unwrap();
    assert_eq!(plan.advance().unwrap().action, 1);
    assert_eq!(plan.value(), Some(40.));
    let mut inputs = vec![];
    let trial = plan
        .try_rebase(1, 3, |i, &s, a| {
            inputs.push((i, s, a.copied()));
            Ok::<_, ()>(if i == 0 { 1 } else { a.copied().unwrap_or(4) })
        })
        .unwrap();
    assert_eq!(inputs, [(0, 1, Some(2)), (1, 2, Some(3)), (2, 5, None)]);
    assert_eq!(
        trial,
        Trial {
            steps: 3,
            value: 17.,
            improved: true
        }
    );
    assert_eq!((plan.state(), plan.remaining()), (&1, 3));
    assert_eq!(plan.actions().copied().collect::<Vec<_>>(), [1, 3, 4]);
    assert!(!plan.rollout(|_, _| 0).unwrap().improved);
    assert_eq!(plan.advance().unwrap().info, 17.);
    assert_eq!(plan.value(), Some(16.));
}

#[test]
fn rebase_failure_preserves_the_incumbent_and_its_old_observations() {
    let model = |&s: &i32, &a: &i32| match a {
        -1 => Err("bad action"),
        0 => Ok(Step::terminal(s, 0.)),
        _ => Ok(Step::new(s + a, 1.)),
    };
    let mut plan =
        RolloutPlan::new_with_tail(0, model, |s| if *s < 0 { f64::NAN } else { 0. }, 3, 1.)
            .unwrap();
    plan.rollout(|_, _| 1).unwrap();
    assert_eq!(
        plan.try_rebase(9, 0, |_, _, _| Ok::<_, ()>(1)),
        Err(Error::Search(sampled::Error::InvalidConfig))
    );
    assert_eq!(
        plan.try_rebase(9, 2, |i, _, _| if i == 1 { Err("repair") } else { Ok(1) }),
        Err(Error::Proposal("repair"))
    );
    assert_eq!(
        plan.try_rebase(9, 2, |_, _, _| Ok::<_, ()>(-1)),
        Err(Error::Dynamics("bad action"))
    );
    assert_eq!(
        plan.try_rebase(-9, 2, |_, _, _| Ok::<_, ()>(1)),
        Err(Error::Search(sampled::Error::InvalidUtility))
    );
    assert_eq!(
        (plan.state(), plan.remaining(), plan.value()),
        (&0, 3, Some(3.))
    );
    assert_eq!(plan.advance().unwrap().info, 3.);
    assert_eq!(plan.state(), &1);
    let short = plan.try_rebase(-9, 6, |_, _, _| Ok::<_, ()>(0)).unwrap();
    assert_eq!(short.steps, 1);
    assert_eq!(plan.advance().unwrap().action, 0);
    assert_eq!(plan.remaining(), 0);
    // A predicted terminal can disagree with an observed live state.
    plan.try_rebase(2, 1, |_, _, old| {
        assert_eq!(old, None);
        Ok::<_, ()>(2)
    })
    .unwrap();
    assert_eq!(plan.advance().unwrap().action, 2);
    assert_eq!(plan.state(), &4);
}

#[test]
fn rebase_evaluates_the_new_boundary_and_skips_zero_discount() {
    let calls = Cell::new(0);
    let step = |s: &i32, a: &i32| {
        Ok::<_, ()>(Step {
            observation: s + a,
            reward: 2.,
            discount: if *s == -1 { 0. } else { 0.5 },
            end: End::Truncated,
        })
    };
    let tail = |s: &i32| {
        calls.set(calls.get() + 1);
        f64::from(*s)
    };
    let mut plan = RolloutPlan::new_with_tail(9, step, tail, 3, 0.5).unwrap();
    assert_eq!(plan.rollout(|_, _| 3).unwrap().value, 5.);
    for (state, expected) in [(1, 3.), (-1, 2.)] {
        let check = plan
            .try_rebase(state, 8, |index, _, prior| {
                assert_eq!(index, 0);
                Ok::<_, ()>(*prior.unwrap())
            })
            .unwrap();
        assert_eq!(
            check,
            Trial {
                steps: 1,
                value: expected,
                improved: true
            }
        );
    }
    assert_eq!(calls.get(), 2);
    assert_eq!(plan.advance().unwrap().info, 2.);
    assert_eq!(plan.remaining(), 0);
}
