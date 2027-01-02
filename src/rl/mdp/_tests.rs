use super::*;
use crate::rl::{
    End::{self, Continuing, Terminated, Truncated},
    Transition,
};

fn model(p: f64) -> Result<Mdp, Error> {
    let mut loopback = Branch::new(p, 0, 2.0);
    loopback.discount = 0.5;
    Mdp::new(
        0,
        vec![
            vec![
                vec![],
                vec![loopback, Branch::new(1.0 - p, 1, 4.0)],
                vec![Branch::new(1.0, 1, 2.0)],
            ],
            vec![vec![]; 3],
        ],
    )
}

#[test]
fn value_iteration_and_episode_semantics() {
    let mut env = model(0.5).unwrap();
    assert_eq!(env.states(), 2);
    assert_eq!(env.actions(), 3);
    assert_eq!(env.start(), 0);
    assert_eq!(env.legal(0), Some([1usize, 2].as_slice()));
    assert!(env.legal(2).is_none());
    assert!(env.outcomes(0, 0).is_none());
    assert_eq!(env.outcomes(0, 1).unwrap().len(), 2);
    let mut solution = env.value_iteration(0.8, 1e-12, 100).unwrap();
    assert_eq!(solution.actions, [Some(1), None]);
    assert!((solution.values[0] - 3.75).abs() < 2e-12);
    assert!(solution.residual <= 1e-12);
    let partial = env.value_iteration(0.8, 0.0, 1).unwrap();
    assert_eq!(partial.sweeps, 1);
    assert_eq!(partial.values, [3.0, 0.0]);
    assert!((partial.residual - 0.6).abs() < 1e-12);
    let mut rng = Rng::new(11);
    let start = rng.clone();
    assert_eq!(env.step(&1, &mut rng), Err(Error::NeedsReset));
    let view = env.reset(&mut rng).unwrap();
    assert_eq!(solution.act(&view, &mut rng).unwrap().action, 1);
    assert_eq!(
        solution.act(&Discrete::new(0, [2]), &mut rng),
        Err(Error::Action)
    );
    assert_eq!(env.step(&0, &mut rng), Err(Error::Action));
    assert_eq!(rng, start);
    let mut copy = env.clone();
    let end = env.step(&2, &mut rng).unwrap();
    assert_eq!(end, Step::terminal(Discrete::new(1, []), 2.0));
    assert_eq!(rng, start);
    assert_eq!(env.step(&1, &mut rng), Err(Error::NeedsReset));
    let mut continued = false;
    for _ in 0..64 {
        let step = copy.step(&1, &mut rng).unwrap();
        if step.end.done() {
            assert_eq!(step.reward, 4.0);
            copy.reset(&mut rng).unwrap();
        } else {
            assert_eq!(step.discount, 0.5);
            continued = true;
        }
    }
    assert!(continued);
    assert_ne!(rng, start);
    assert_eq!(model(0.0).unwrap().outcomes(0, 1).unwrap().len(), 1);
}

#[test]
fn reject_malformed_tables_and_iterations() {
    assert_eq!(Mdp::new(0, vec![]).unwrap_err(), Error::Shape);
    assert_eq!(Mdp::new(0, vec![vec![]]).unwrap_err(), Error::Shape);
    assert_eq!(
        Mdp::new(0, vec![vec![vec![]], vec![]]).unwrap_err(),
        Error::Shape
    );
    assert_eq!(Mdp::new(0, vec![vec![vec![]]]).unwrap_err(), Error::Start);
    assert_eq!(
        Mdp::new(1, vec![vec![vec![Branch::new(1.0, 0, 0.0)]]]).unwrap_err(),
        Error::Start
    );
    for branch in [
        Branch::new(f64::NAN, 0, 0.0),
        Branch::new(0.99, 0, 0.0),
        Branch::new(1.0, 2, 0.0),
        Branch::new(1.0, 0, f64::INFINITY),
        Branch {
            discount: 1.1,
            ..Branch::new(1.0, 0, 0.0)
        },
    ] {
        let error = Mdp::new(0, vec![vec![vec![branch]]]).unwrap_err();
        assert_eq!(
            error,
            Error::Distribution {
                state: 0,
                action: 0
            }
        );
        assert!(error.to_string().contains("state 0"));
    }
    let valid = model(1.0).unwrap();
    for (gamma, tol, count) in [
        (1.1, 0.1, 1),
        (0.9, f64::NAN, 1),
        (0.8, -1.0, 1),
        (0.5, 0.1, 0),
    ] {
        assert_eq!(
            valid.value_iteration(gamma, tol, count),
            Err(Error::Iteration)
        );
    }
    let infinite = Mdp::new(0, vec![vec![vec![Branch::new(1.0, 0, f64::MAX)]]]).unwrap();
    assert_eq!(
        infinite.value_iteration(1.0, 0.0, 10),
        Err(Error::NonFinite)
    );
}

fn sample(
    action: usize,
    next: usize,
    reward: f64,
    discount: f64,
    end: End,
) -> Transition<View, usize> {
    let actions = match end {
        Terminated => vec![],
        Continuing | Truncated => vec![1, 2],
    };
    Transition {
        observation: Discrete::new(0, [2, 1]),
        action,
        info: (),
        next: Step {
            observation: Discrete::new(next, actions),
            reward,
            discount,
            end,
        },
    }
}

#[test]
fn learned_model_conditions_rewards_and_discounts_on_successors() {
    let mut counts = Empirical::new(3, 3).unwrap();
    assert_eq!(
        counts.snapshot(0).unwrap_err(),
        FitError::Model(Error::Start)
    );
    let mut row = sample(1, 0, 1.0, 0.25, Truncated);
    counts.observe(&row).unwrap();
    assert_eq!(counts.missing().collect::<Vec<_>>(), [(0, 2)]);
    assert_eq!(
        counts.snapshot(0).unwrap_err(),
        FitError::Missing {
            state: 0,
            action: 2
        }
    );
    row.observation.actions.reverse();
    row.next.reward = 3.0;
    row.next.end = Continuing;
    row.next.discount = 0.75;
    counts.observe(&row).unwrap();
    counts.observe(&sample(1, 1, 5.0, 1.0, Terminated)).unwrap();
    counts
        .observe(&sample(2, 1, -1.0, 0.0, Terminated))
        .unwrap();
    let snapshot = counts.snapshot(0).unwrap();
    assert_eq!(snapshot.legal(0).unwrap(), [1, 2]);
    assert_eq!(snapshot.legal(1).unwrap(), []);
    assert_eq!(snapshot.legal(2).unwrap(), []);
    assert_eq!(counts.visits(0, 1), 3);
    assert_eq!(counts.outcome_count(), 3);
    assert_eq!(
        snapshot.outcomes(0, 1).unwrap(),
        [
            Branch {
                probability: 2.0 / 3.0,
                next: 0,
                reward: 2.0,
                discount: 0.5,
            },
            Branch {
                probability: 1.0 / 3.0,
                next: 1,
                reward: 5.0,
                discount: 0.0,
            },
        ]
    );
    let solved = snapshot.value_iteration(0.75, 1e-12, 128).unwrap();
    assert!((solved.values[0] - 4.0).abs() < 2e-12);
    counts.observe(&sample(1, 1, 0.0, 0.0, Terminated)).unwrap();
    assert_eq!(snapshot.outcomes(0, 1).unwrap()[0].probability, 2.0 / 3.0);
    assert_eq!(
        counts.snapshot(0).unwrap().outcomes(0, 1).unwrap()[0].probability,
        0.5
    );
}

#[test]
fn incomplete_or_inconsistent_experience_is_never_a_terminal_by_default() {
    for (states, actions) in [
        (0, 1),
        (1, 0),
        (usize::MAX, 2),
        (isize::MAX as usize / size_of::<Row>() + 1, 1),
    ] {
        assert_eq!(
            Empirical::new(states, actions).unwrap_err(),
            FitError::Shape
        );
    }
    let mut counts = Empirical::new(3, 3).unwrap();
    let mut row = sample(1, 1, 2.0, 1.0, Truncated);
    counts.observe(&row).unwrap();
    let missing = counts.missing().collect::<Vec<_>>();
    assert_eq!(missing, [(0, 2), (1, 1), (1, 2)]);
    for (bad, error) in [
        (
            sample(1, 1, 0.0, 1.0, Terminated),
            FitError::Inconsistent(1),
        ),
        (sample(1, 4, 0.0, 0.0, Continuing), FitError::State(4)),
        (sample(0, 2, 0.0, 0.0, Terminated), FitError::Action),
        (sample(2, 2, f64::NAN, 0.0, Terminated), FitError::Reward),
        (sample(2, 2, 0.0, -1.0, Continuing), FitError::Discount),
    ] {
        assert_eq!(counts.observe(&bad), Err(error));
        assert_eq!(counts.missing().collect::<Vec<_>>(), missing);
        assert_eq!(counts.visits(0, 1), 1);
        assert_eq!(counts.outcome_count(), 1);
    }
    for actions in [vec![], vec![1, 1], vec![1, 3]] {
        row.observation.actions = actions;
        assert_eq!(counts.observe(&row), Err(FitError::State(0)));
    }
    row.observation.actions = vec![1];
    assert_eq!(counts.observe(&row), Err(FitError::Inconsistent(0)));
    let mut empty = Empirical::new(3, 3).unwrap();
    assert_eq!(
        empty.observe(&sample(1, 0, 1.0, 0.0, Terminated)),
        Err(FitError::Inconsistent(0))
    );
    assert_eq!(empty.missing().count(), 0);
    counts.observe(&sample(2, 2, 1.0, 1.0, Terminated)).unwrap();
}

#[test]
fn very_large_opposite_rewards_preserve_a_finite_mean() {
    let mut counts = Empirical::new(2, 3).unwrap();
    for action in [1, 2] {
        for reward in [f64::MAX, -f64::MAX] {
            counts
                .observe(&sample(action, 1, reward, 0.0, Terminated))
                .unwrap();
        }
    }
    let snapshot = counts.snapshot(0).unwrap();
    assert_eq!(snapshot.outcomes(0, 1).unwrap()[0].reward, 0.0);
}

#[test]
fn a_single_backup_only_needs_values_on_discounted_live_successors() {
    let mdp = model(0.5).unwrap();
    let invalid = [f64::NAN; 2];
    assert_eq!(mdp.action_value(0, 1, 0., &invalid), Ok(3.));
    assert_eq!(mdp.action_value(0, 2, 1., &invalid), Ok(2.));
    assert_eq!(mdp.action_value(0, 1, 1., &invalid), Err(Error::NonFinite));
    assert_eq!(mdp.action_value(0, 1, 0.5, &[8., f64::NAN]), Ok(4.));
    assert_eq!(mdp.action_value(0, 1, 0.5, &[8.]), Err(Error::Shape));
    assert_eq!(
        mdp.action_value(0, 1, -0.5, &invalid),
        Err(Error::Iteration)
    );
    for (s, a) in [(0, 0), (1, 1), (2, 0), (0, 3)] {
        assert_eq!(mdp.action_value(s, a, 1., &invalid), Err(Error::Action));
    }
}

#[test]
fn finite_policy_evaluation_matches_the_complete_tree() {
    let env = model(0.5).unwrap();
    let fixed = [Some(1), None];
    let one_hot = [[0., 1., 0.], [0.; 3]];
    let random = [[0., 0.25, 0.75], [0.; 3]];
    let mut expected = 0.;
    let mut mixed = 0.;
    for steps in 0..16 {
        let values = env.evaluate_policy(&fixed, 0.8, steps).unwrap();
        assert_eq!(env.evaluate_mixture(&one_hot, 0.8, steps).unwrap(), values);
        assert_eq!(values[0], expected);
        assert_eq!(values[1], 0.);
        let policy = env.evaluate_mixture(&random, 0.8, steps).unwrap();
        assert_eq!(policy[0], mixed);
        // Round the conditional value once, then combine the two
        // chance outcomes before applying the policy probability.
        let draw = |child| 0.5 * 0.4_f64.mul_add(child, 2.) + 0.5 * 4.;
        expected = draw(expected);
        mixed = 0.25 * draw(mixed) + 0.75 * 2.;
        assert_eq!(expected, env.action_value(0, 1, 0.8, &values).unwrap());
    }
    assert_eq!(
        env.evaluate_policy(&fixed, 0., usize::MAX).unwrap(),
        [3., 0.]
    );
    assert_eq!(
        env.evaluate_mixture(&[[0., 1. - 1e-12, 0.], [0.; 3]], 0., 1)
            .unwrap(),
        [3., 0.]
    );
    let infinite = Mdp::new(0, vec![vec![vec![Branch::new(1.0, 0, f64::MAX)]]]).unwrap();
    assert_eq!(
        infinite.evaluate_policy(&[Some(0)], 1., 2),
        Err(Error::NonFinite)
    );
}

#[test]
fn policy_evaluation_checks_the_mask_before_the_first_sweep() {
    let env = model(0.5).unwrap();
    let live = [0., 0., 1.];
    let terminal = [0.; 3];
    for choice in [Some(0), Some(3), None] {
        assert_eq!(
            env.evaluate_policy(&[choice, None], 1., 0),
            Err(Error::Policy { state: 0 })
        );
    }
    assert_eq!(
        env.evaluate_policy(&[Some(1), Some(2)], 1., 0),
        Err(Error::Policy { state: 1 })
    );
    assert_eq!(env.evaluate_policy(&[], 1., 0), Err(Error::Shape));
    assert_eq!(
        env.evaluate_policy(&[Some(1), None], f64::NAN, 0),
        Err(Error::Iteration)
    );
    assert_eq!(env.evaluate_mixture(&[live], 1., 0), Err(Error::Shape));
    assert_eq!(
        env.evaluate_mixture(&[[0.; 2]; 2], 1., 0),
        Err(Error::Shape)
    );
    assert_eq!(
        env.evaluate_mixture(&[live, live], 1., 0),
        Err(Error::Policy { state: 1 })
    );
    for bad in [
        terminal,
        [1., 0., 0.],
        [0., 0.4, 0.4],
        [1e-15, 1., 0.],
        [0., -0.1, 1.],
        [0., f64::NAN, 0.],
    ] {
        assert_eq!(
            env.evaluate_mixture(&[bad, terminal], 1., 0),
            Err(Error::Policy { state: 0 })
        );
    }
}

#[test]
fn absent_actions_can_only_be_fixed_at_zero() {
    let mut data = Empirical::new(3, 3).unwrap();
    let baseline = [[0., 1., 0.], [0.; 3], [0.; 3]];
    data.observe(&sample(1, 1, 2., 0., Terminated)).unwrap();
    let missing = FitError::Missing {
        state: 0,
        action: 2,
    };
    assert_eq!(data.baseline_model(0, &baseline, 0).unwrap_err(), missing);
    let mut other = baseline;
    other[0] = [0., 1., f64::MIN_POSITIVE];
    assert_eq!(data.baseline_model(0, &other, 1).unwrap_err(), missing);
    for minimum in [1, 2] {
        let plan = data.baseline_model(0, &baseline, minimum).unwrap();
        assert_eq!(plan.model().legal(0), Some(&[1][..]));
        assert_eq!(plan.free_mass(0), Some(f64::from(minimum == 1)));
        let best = plan.model().value_iteration(1., 1e-9, 2).unwrap();
        assert_eq!(plan.expand_policy(&best.actions).unwrap(), baseline);
        assert_eq!(best.values, [2., 0., 0.]);
    }
    assert_eq!(data.snapshot(0).unwrap_err(), missing);
    data.observe(&sample(2, 1, 5., 0., Terminated)).unwrap();
    let plan = data.baseline_model(0, &baseline, 1).unwrap();
    assert_eq!(plan.model().legal(0), Some(&[1, 2][..]));
    let best = plan.model().value_iteration(1., 1e-9, 2).unwrap();
    assert_eq!(plan.expand_policy(&best.actions).unwrap()[0], [0., 0., 1.]);
}

#[test]
fn an_unobserved_live_endpoint_is_not_a_terminal() {
    let mut data = Empirical::new(3, 3).unwrap();
    data.observe(&sample(1, 1, 2., 1., Truncated)).unwrap();
    let mut policy = [[0., 1., 0.], [0.; 3], [0.; 3]];
    assert_eq!(
        data.baseline_model(0, &policy, 1).unwrap_err(),
        FitError::Model(Error::Policy { state: 1 })
    );
    policy[1] = [0., 0., 1.];
    assert_eq!(
        data.baseline_model(0, &policy, 1).unwrap_err(),
        FitError::Missing {
            state: 1,
            action: 2
        }
    );
    assert_eq!(
        data.baseline_model(0, &policy[..2], 1).unwrap_err(),
        FitError::Model(Error::Shape)
    );
}

#[test]
fn decisions_and_chance_nodes_use_the_same_mean_as_a_frozen_root() {
    let rewards = [1e18, 3., -1e18, -2.];
    let chance = rewards.map(|q| Branch::new(0.25, 1, q)).to_vec();
    let law = Mdp::new(
        0,
        vec![
            vec![chance, vec![Branch::new(1., 1, 0.)]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let choices = rewards.map(|q| vec![Branch::new(1., 1, q)]).to_vec();
    let decision = Mdp::new(0, vec![choices, vec![vec![]; 4]]).unwrap();
    let expected = crate::root::Rule::Visits.expected(&rewards).unwrap();
    assert_eq!(expected, 0.25);
    assert_eq!(law.action_value(0, 0, 1., &[0., 0.]), Ok(expected));
    assert_eq!(
        law.evaluate_policy(&[Some(0), None], 1., 1).unwrap(),
        [expected, 0.]
    );
    assert_eq!(
        decision
            .evaluate_mixture(&[[0.25; 4], [0.; 4]], 1., 1)
            .unwrap(),
        [expected, 0.]
    );
    assert_eq!(
        law.value_iteration(1., 0., 2).unwrap().actions,
        [Some(0), None]
    );
    #[cfg(feature = "search")]
    {
        let mut finite = crate::rl::planning::FiniteModel::new(&law, 1., None).unwrap();
        assert_eq!(finite.nodes()[2].value, expected);
        assert_eq!(finite.update_values(&[0., 1.]).unwrap()[2], expected);
    }
}

#[test]
fn nonfinite_outcomes_cannot_be_hidden_by_a_cancellation_fallback() {
    let law = Mdp::new(
        0,
        vec![vec![vec![
            Branch::new(0.5, 0, f64::MAX),
            Branch::new(0.5, 0, -f64::MAX),
        ]]],
    )
    .unwrap();
    for v in [f64::MAX, -f64::MAX, f64::NAN] {
        assert_eq!(law.action_value(0, 0, 1., &[v]), Err(Error::NonFinite));
    }
}

#[test]
fn sampling_is_independent_of_the_live_cursor_and_replays_its_draws() {
    let mut task = model(0.5).unwrap();
    let mut dynamics = Rng::new(109);
    let mut simulator = dynamics.clone();
    let mut invalid = dynamics.clone();
    assert_eq!(task.sample(1, 1, &mut invalid), Err(Error::Action));
    assert_eq!(task.sample(2, 1, &mut invalid), Err(Error::Action));
    assert_eq!(task.sample(0, 0, &mut invalid), Err(Error::Action));
    assert_eq!(invalid, dynamics);
    for action in [1, 2].into_iter().cycle().take(64) {
        let predicted = task.sample(0, action, &mut simulator).unwrap();
        task.reset(&mut dynamics).unwrap();
        assert_eq!(task.sample(0, 2, &mut invalid).unwrap().reward, 2.);
        assert_eq!(task.step(&action, &mut dynamics).unwrap(), predicted);
        assert_eq!(dynamics, simulator);
    }
    assert_eq!(invalid, Rng::new(109));
}
