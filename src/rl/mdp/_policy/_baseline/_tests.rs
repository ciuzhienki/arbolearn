use super::*;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const PI: [[f64; 4]; 3] = [[0.25, 0.5, 0., 0.25], [0., 0.125, 0.875, 0.], [0.; 4]];

fn task() -> Result<Mdp> {
    Ok(Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 2, 1.)],
                vec![
                    Branch {
                        discount: 0.75,
                        ..Branch::new(0.25, 0, 1.)
                    },
                    Branch {
                        discount: 0.25,
                        ..Branch::new(0.75, 1, -3.)
                    },
                ],
                vec![],
                vec![Branch::new(1., 1, 2.)],
            ],
            vec![
                vec![],
                vec![Branch::new(1., 0, 0.5)],
                vec![Branch::new(1., 2, -2.)],
                vec![],
            ],
            vec![vec![]; 4],
        ],
    )?)
}
fn close(x: &[f64], y: &[f64]) {
    assert_eq!(x.len(), y.len());
    for (&a, &b) in x.iter().zip(y) {
        assert!((a - b).abs() < 1e-13, "{a} {b}");
    }
}

#[test]
fn every_conditional_policy_has_the_expanded_return_at_each_horizon() -> Result {
    let task = task()?;
    let mut calls = vec![];
    let plan = task.baseline_model(&PI, 5, |s, a| {
        calls.push((s, a));
        if s == 0 && a != 1 { 5 } else { 4 }
    })?;
    assert_eq!(calls, [(0, 0), (0, 1), (0, 3), (1, 1), (1, 2)]);
    assert_eq!(plan.model().legal(0), Some([0, 3].as_slice()));
    assert_eq!(plan.model().legal(1), Some([1].as_slice()));
    let priors = plan.conditional_baseline();
    assert_eq!(priors[0], [0.5, 0., 0., 0.5]);
    assert_eq!(priors[1], [0., 1., 0., 0.]);
    for (s, prior) in priors.iter().enumerate() {
        assert_eq!(plan.expand(s, prior)?, PI[s]);
    }
    assert_eq!(plan.free_mass(0), Some(0.5));
    assert_eq!(plan.free_mass(1), Some(0.));
    assert_eq!(plan.free_mass(2), Some(0.));
    assert_eq!(plan.free_mass(3), None);
    for a in [0., 0.2, 0.5, 1.] {
        let choices = [[a, 0., 0., 1. - a], [0., 1., 0., 0.], [0.; 4]];
        let expanded = choices
            .iter()
            .enumerate()
            .map(|(s, row)| plan.expand(s, row))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(expanded[0], [a * 0.5, 0.5, 0., (1. - a) * 0.5]);
        assert_eq!(expanded[1], PI[1]);
        assert_eq!(expanded[2], PI[2]);
        for gamma in [0., 0.85, 1.] {
            for steps in [0, 1, 2, 9, 48] {
                close(
                    &task.evaluate_mixture(&expanded, gamma, steps)?,
                    &plan.model().evaluate_mixture(&choices, gamma, steps)?,
                );
            }
        }
    }
    let best = plan.model().value_iteration(0.9, 1e-13, 256)?;
    let deployed = plan.expand_policy(&best.actions)?;
    close(&task.evaluate_mixture(&deployed, 0.9, 200)?, &best.values);
    let initial = task.evaluate_mixture(&PI, 0.9, 200)?;
    assert!(
        best.values
            .iter()
            .zip(initial)
            .all(|(&x, y)| x >= y - 1e-13)
    );
    Ok(())
}

#[test]
fn all_fixed_and_unconstrained_are_the_policy_and_original_models() -> Result {
    let task = task()?;
    let fixed = task.baseline_model(&PI, 1, |_, _| 0)?;
    let free = task.baseline_model(&PI, 0, |_, _| 0)?;
    for s in 0..3 {
        assert_eq!(free.model().legal(s), task.legal(s));
        for a in 0..4 {
            assert_eq!(free.model().outcomes(s, a), task.outcomes(s, a));
        }
    }
    let opinion = [Some(0), Some(1), None];
    assert_eq!(fixed.expand_policy(&opinion)?, PI);
    close(
        &fixed.model().evaluate_policy(&opinion, 0.99, 80)?,
        &task.evaluate_mixture(&PI, 0.99, 80)?,
    );
    let restricted = task.policy_union(&[opinion])?;
    let baseline = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0.; 4]];
    let filtered = restricted.baseline_model(&baseline, 0, |_, _| 0)?;
    assert_eq!(filtered.model().legal(0), Some([0].as_slice()));
    assert!(restricted.baseline_model(&PI, 1, |_, _| 1).is_err());
    Ok(())
}

#[test]
fn distinguish_zero_baseline_from_zero_mass_available_for_improvement() -> Result {
    let task = task()?;
    let mut baseline = PI;
    baseline[0] = [1., 0., 0., 0.];
    let active = task.baseline_model(&baseline, 1, |_, a| u64::from(a != 1))?;
    assert_eq!(active.model().legal(0), Some([0, 3].as_slice()));
    assert_eq!(active.expand(0, &[0., 0., 0., 1.])?, [0., 0., 0., 1.]);
    let forced = task.baseline_model(&baseline, 1, |_, a| u64::from(a != 0))?;
    assert_eq!(forced.model().legal(0), Some([0].as_slice()));
    assert_eq!(forced.expand(0, &[1., 0., 0., 0.])?, baseline[0]);
    baseline[0][1] = 1e-25;
    let tiny = task.baseline_model(&baseline, 1, |_, a| u64::from(a != 0))?;
    assert_eq!(tiny.free_mass(0), Some(1e-25));
    assert_eq!(tiny.expand(0, &[0., 0., 0., 1.])?, [1., 0., 0., 1e-25]);
    Ok(())
}

#[test]
fn expansion_checks_the_reduced_mask_and_combines_duplicate_proposals() -> Result {
    let task = task()?;
    assert!(matches!(
        task.baseline_model(&PI[..2], 1, |_, _| 1),
        Err(Error::Shape)
    ));
    for row in [[0.5, 0., 0.5, 0.], [0.; 4], [f64::NAN, 0., 0., 1.]] {
        let mut pi = PI;
        pi[0] = row;
        assert!(matches!(
            task.baseline_model(&pi, 1, |_, _| 0),
            Err(Error::Policy { state: 0 })
        ));
    }
    let plan = task.baseline_model(&PI, 1, |_, a| u64::from(a != 1))?;
    let root = |policy| TrainingTargets {
        policy,
        value: Some(f64::NAN),
    };
    assert_eq!(
        plan.expand_targets(0, &root(vec![(0, 0.25), (3, 0.5), (0, 0.25)]))?,
        PI[0]
    );
    assert_eq!(plan.expand_targets(2, &root(vec![]))?, PI[2]);
    assert!(plan.expand_targets(0, &root(vec![])).is_err());
    for a in [1, 2, 4] {
        assert!(plan.expand_targets(0, &root(vec![(a, 1.)])).is_err());
        assert!(plan.expand_policy(&[Some(a), Some(2), None]).is_err());
    }
    assert!(plan.expand(1, &[1.]).is_err());
    assert!(plan.expand(3, &[0.; 4]).is_err());
    assert!(plan.expand_policy(&[None; 2]).is_err());
    assert!(plan.expand_policy(&[None; 3]).is_err());
    Ok(())
}

#[cfg(feature = "search")]
#[test]
fn finite_search_includes_protected_returns_before_the_first_visit() -> Result {
    use crate::rl::{
        Discrete, Policy,
        planning::{FiniteModel, Planner},
    };
    use crate::rng::Rng;
    let task = task()?;
    let plan = task.baseline_model(&PI, 1, |_, a| u64::from(a != 1))?;
    let values = [1., -1., 0.];
    let model = FiniteModel::new(plan.model(), 0.8, Some(&values))?;
    let node = &model.nodes()[0];
    for edge in &node.edges {
        let chance = &model.nodes()[edge.next];
        assert!(chance.chance);
        let expected = task.action_value(0, 1, 0.8, &values)? * 0.5
            + task.action_value(0, edge.action, 0.8, &values)? * 0.5;
        close(&[chance.value], &[expected]);
    }
    for visits in [2, 4, 16, 128] {
        let mut planner = Planner::new(model.clone(), visits);
        let decision = planner
            .recurrent()
            .act(&Discrete::new(0, [0, 3]), &mut Rng::new(123))?;
        let lifted = plan.expand_targets(0, &decision.info)?;
        assert_eq!(lifted[1], 0.5);
        assert_eq!(lifted[2], 0.);
        close(&[lifted.iter().sum()], &[1.]);
    }
    Ok(())
}

mod deployment {
    use super::*;
    use crate::{
        rl::{
            BatchInput, BatchPolicy, Decision, Policy,
            control::{ActionProbability, Collector, FrozenPolicy},
            mdp::View,
        },
        rng::Rng,
    };

    fn constrained() -> Result<BaselineModel> {
        Ok(task()?.baseline_model(&PI, 1, |s, a| u64::from(s == 0 && a != 1))?)
    }

    #[test]
    fn protected_and_free_masses_survive_sampling_and_collection() -> Result {
        let plan = constrained()?;
        let p = FrozenPolicy::from_columns(4, &[0.25, 0., 0., 0.75, 0., 1., 0., 0.], [1., 2.])?;
        let mut actor = plan.deploy(p);
        let views = [View::new(0, [3, 0, 1]), View::new(1, [2, 1])];
        let expected = [[0.125, 0.5, 0., 0.375], PI[1]];
        let mut rng = Rng::new(931);
        for (obs, probabilities) in views.iter().zip(expected) {
            let mut counts = [0; 4];
            for _ in 0..4096 {
                let choice = actor.act(obs, &mut rng)?;
                counts[choice.action] += 1;
                assert_eq!(
                    actor.action_probability(obs, &choice, &choice.action),
                    Some(probabilities[choice.action])
                );
                assert_eq!(actor.action_probability(obs, &choice, &5), Some(0.));
                if obs.state == 0 {
                    assert!([0, 3].contains(&choice.info.action));
                } else {
                    assert_eq!(choice.info.action, 1);
                }
            }
            for (count, mass) in counts.into_iter().zip(probabilities) {
                assert!((f64::from(count) / 4096. - mass).abs() < 0.04);
            }
        }
        let mut scalar = Collector::new(actor.clone());
        let mut batched = Collector::new(actor);
        let seeds = (0..63).map(|i| (i as u64, &views[i % 2]));
        let mut inputs = BatchInput::for_reanalysis(seeds.clone());
        let choices = batched.act_batch(&mut inputs)?;
        assert_eq!(choices.len(), inputs.len());
        for (((seed, obs), choice), input) in seeds.zip(choices).zip(&mut inputs) {
            let mut r = Rng::new(seed);
            assert_eq!(choice, scalar.act(obs, &mut r)?);
            assert_eq!(choice.info.probability, expected[obs.state][choice.action]);
            assert_eq!(*input.parts().1, r);
            assert_eq!(input.observation(), obs);
        }
        Ok(())
    }

    #[test]
    fn no_restriction_preserves_the_original_draw_and_rng() -> Result {
        let model = task()?;
        let plan = model.baseline_model(&PI, 0, |_, _| 0)?;
        let mut p = FrozenPolicy::from_columns(4, &PI[0], [0.])?;
        let mut actor = plan.deploy(p.clone());
        let obs = View::new(0, [0, 1, 3]);
        let mut rng = Rng::new(0);
        let mut other = rng.clone();
        for _ in 0..32 {
            let actual = actor.act(&obs, &mut rng)?;
            assert_eq!(actual.info, p.act(&obs, &mut other)?);
            assert_eq!(actual.action, actual.info.action);
            assert_eq!(rng, other);
        }
        Ok(())
    }

    #[test]
    fn projected_batches_reject_permuted_lanes_before_committing_draws() -> Result {
        struct Swap;
        impl BatchPolicy<View> for Swap {
            type Action = usize;
            type Info = ();
            type Error = ();

            fn act_batch(
                &mut self,
                inputs: &mut [BatchInput<View>],
            ) -> std::result::Result<Vec<Decision<usize>>, ()> {
                inputs.swap(0, 1);
                Ok(inputs
                    .iter_mut()
                    .map(|input| {
                        let (obs, rng) = input.parts();
                        rng.next_u64();
                        Decision::new(*obs.actions.last().unwrap())
                    })
                    .collect())
            }
        }

        // The swapped actions [2, 3] are both illegal in original order.
        let plan = task()?.baseline_model(&PI, 0, |_, _| 0)?;
        let mut inputs =
            BatchInput::for_reanalysis([(4, &View::new(0, [0, 1, 3])), (9, &View::new(1, [1, 2]))]);
        assert_eq!(
            plan.deploy(Swap).act_batch(&mut inputs),
            Err(DeploymentError::Order)
        );
        for (input, seed) in inputs.iter_mut().zip([4, 9]) {
            assert_eq!(*input.parts().1, Rng::new(seed));
        }
        Ok(())
    }

    struct Malformed(bool);
    impl BatchPolicy<View> for Malformed {
        type Action = usize;
        type Info = ();
        type Error = ();
        fn act_batch(
            &mut self,
            inputs: &mut [BatchInput<View>],
        ) -> std::result::Result<Vec<Decision<usize>>, ()> {
            assert_eq!(inputs.len(), 2);
            assert_eq!(inputs[0].observation().actions, [0, 3]);
            assert_eq!(inputs[1].observation().actions, [1]);
            for (i, input) in inputs.iter_mut().enumerate() {
                assert_eq!(input.lane(), i);
                assert!(input.first());
                input.parts().1.next_u64();
            }
            let mut output = vec![Decision::new(3)];
            if self.0 {
                output.push(Decision::new(2));
            }
            Ok(output)
        }
    }

    #[test]
    fn masks_and_batch_replies_are_checked_before_advancing_the_caller() -> Result {
        let plan = constrained()?;
        let mut actor = plan.deploy(Malformed(false));
        let obs = View::new(1, [1, 2]);
        for invalid in [vec![1, 0], vec![0, 3], vec![0, 1, 3, 3], vec![0, 1, 3, 4]] {
            let mut inputs = BatchInput::for_reanalysis([(4, &View::new(0, invalid)), (9, &obs)]);
            assert_eq!(
                actor.act_batch(&mut inputs),
                Err(DeploymentError::Observation { state: 0 })
            );
        }
        let mut inputs = BatchInput::for_reanalysis([(4, &View::new(0, [3, 1, 0])), (9, &obs)]);
        assert_eq!(
            actor.act_batch(&mut inputs),
            Err(DeploymentError::Count {
                expected: 2,
                received: 1
            })
        );
        actor.policy.0 = true;
        assert_eq!(
            actor.act_batch(&mut inputs),
            Err(DeploymentError::Choice { state: 1 })
        );
        for (input, seed) in inputs.iter_mut().zip([4, 9]) {
            assert_eq!(*input.parts().1, Rng::new(seed));
        }
        Ok(())
    }

    #[cfg(feature = "search")]
    #[test]
    fn search_labels_and_actual_behavior_use_their_own_readouts() -> Result {
        use crate::rl::planning::{FiniteModel, Planner, Play};
        let plan = constrained()?;
        let model =
            FiniteModel::with_policy(plan.model(), 1., &[0.; 3], &plan.conditional_baseline())?;
        let obs = View::new(0, [0, 1, 3]);
        let mut rng = Rng::new(5);
        for play in [Play::Recommended, Play::Improved] {
            let mut search = Planner::new(model.clone(), 7);
            search.play = play;
            let mut actor = plan.deploy(search.recurrent());
            let actual = actor.act(&obs, &mut rng)?;
            let inner = &actual.info;
            let pi = if play == Play::Improved {
                plan.expand_targets(0, &inner.info)?
            } else {
                plan.expand_choice(0, Some(inner.action))?
            };
            let physical = (0..4)
                .map(|a| actor.action_probability(&obs, &actual, &a).unwrap())
                .collect::<Vec<_>>();
            close(&physical, &pi);
            assert_eq!(physical[1], 0.5);
            assert!(physical[actual.action] > 0.);
        }
        Ok(())
    }
}
