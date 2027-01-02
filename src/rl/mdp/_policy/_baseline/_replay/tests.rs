use super::*;
use crate::{
    rl::{
        ActionEstimate, End, Policy, Step, Transition,
        control::{ActionProbability, FrozenPolicy, QTable, ValuePolicy},
        mdp::{Branch, Mdp},
        returns::{TraceConfig, reanalyze_vtrace},
    },
    rng::Rng,
    root::{PolicyCost, PriorUpdate, PriorValue},
};

type Check = Result<(), Box<dyn std::error::Error>>;

fn plan(minimum: u64) -> Result<BaselineModel, Error> {
    let arm = |v| vec![Branch::new(1., 1, v)];
    Mdp::new(
        0,
        vec![vec![arm(0.), arm(1.), arm(5.), arm(9.)], vec![vec![]; 4]],
    )?
    .baseline_model(&[[0.5, 0.25, 0.25, 0.], [0.; 4]], minimum, |_, a| {
        if a < 2 { 8 } else { 1 }
    })
}

#[test]
fn reanalysis_matches_the_deployed_probabilities_including_a_fixed_state() -> Check {
    let view = View::new(0, [1, 3, 2, 0]);
    let queries = view
        .actions
        .iter()
        .map(|a| ActionQuery {
            seed: 23,
            observation: &view,
            action: Some(a),
        })
        .collect::<Vec<_>>();
    for minimum in [0, 2, 10] {
        let plan = plan(minimum)?;
        let mut policy = plan.model().value_iteration(1., 1e-9, 2)?;
        let estimates = plan.evaluator(&mut policy).evaluate_policy(&queries)?;
        let expanded = plan.expand_choice(0, policy.actions[0])?;
        let value = policy.values[0];
        let mut controller = plan.deploy(policy);
        let choice = controller.act(&view, &mut Rng::new(23))?;
        for (&a, estimate) in view.actions.iter().zip(estimates) {
            assert_eq!(estimate.value, value);
            assert_eq!(estimate.probability, expanded[a]);
            assert_eq!(
                controller.action_probability(&view, &choice, &a),
                Some(estimate.probability)
            );
        }
    }
    Ok(())
}

#[test]
fn projected_batch_requests_no_q_for_a_protected_or_excluded_move() -> Check {
    let plan = plan(2)?;
    let view = View::new(0, [0, 1, 2, 3]);
    let actions = [None, Some(&1), Some(&2), Some(&3)];
    let queries = actions
        .iter()
        .enumerate()
        .map(|(i, &action)| ActionQuery {
            seed: 17 + i as u64,
            observation: &view,
            action,
        })
        .collect::<Vec<_>>();
    let mut calls = 0;
    let mut teacher = |projected: &[ActionQuery<'_, View, usize>]| -> Result<_, Error> {
        calls += 1;
        assert_eq!(projected.len(), queries.len());
        Ok(projected
            .iter()
            .enumerate()
            .map(|(i, q)| {
                assert_eq!(q.observation.actions, [0, 1]);
                assert_eq!(q.seed, queries[i].seed);
                if i == 1 {
                    assert_eq!(q.action, Some(&1));
                    ActionEstimate {
                        value: 4.,
                        probability: 0.25,
                        q: 8.,
                    }
                } else {
                    assert!(q.action.is_none());
                    ActionEstimate::bootstrap(4.)
                }
            })
            .collect::<Vec<_>>())
    };
    let mut evaluator = plan.evaluator(&mut teacher);
    assert!(evaluator.evaluate_policy(&[])?.is_empty());
    let estimates = evaluator.evaluate_policy(&queries)?;
    for (v, p) in estimates.into_iter().zip([0., 0.1875, 0.25, 0.]) {
        assert_eq!(
            v,
            PolicyEstimate {
                value: 4.,
                probability: p
            }
        );
    }
    drop(evaluator);
    assert_eq!(calls, 1);
    Ok(())
}

#[test]
fn charge_a_protected_decision_once_and_keep_a_pre_reset_baseline() -> Check {
    let plan = plan(2)?;
    let fee = PolicyCost::from_units(0, PriorValue::Soft, 0.5, false)?;
    let mut teacher =
        FrozenPolicy::from_columns(4, &[0.75, 0.25, 0., 0.], [3.])?.with_costs(vec![fee])?;
    let view = View::new(0, [1, 0, 2]);

    use crate::rl::{BatchInput, BatchPolicy, control::Collector};
    let mut actor = Collector::new(plan.deploy(teacher.clone()));
    let mut inputs = BatchInput::for_reanalysis((0..17).map(|seed| (seed, &view)));
    let rows = actor.act_batch_with_costs(&mut inputs)?;
    assert!(rows.estimates().iter().any(|row| row.action == 2));
    for ((choice, cost), (seed, input)) in rows.into_rows().zip((0..).zip(&mut inputs)) {
        let mut rng = Rng::new(seed);
        let scalar = actor.act_with_cost(&view, &mut rng)?;
        assert_eq!(cost, fee);
        assert_eq!((choice, cost), scalar);
        assert_eq!(*input.parts().1, rng);
    }
    let mut evaluator = plan.evaluator(&mut teacher);
    let rows = [
        Transition {
            observation: view.clone(),
            action: 2,
            info: 0.25,
            next: Step {
                end: End::Truncated,
                ..Step::new(view.clone(), 5.)
            },
        },
        Transition {
            observation: view.clone(),
            action: 1,
            info: 0.1875,
            next: Step::terminal(View::new(1, []), 1.),
        },
    ];
    let out = reanalyze_vtrace(
        &rows,
        &mut evaluator,
        TraceConfig {
            gamma: 0.5,
            ..Default::default()
        },
        |p| *p,
    )?;
    assert_eq!(out[0].target, 5. - 0.5 + 0.5 * 3.);
    assert_eq!(out[1].target, 1. - 0.5);
    Ok(())
}

#[test]
fn a_state_query_retains_the_same_price_as_a_recorded_choice() -> Check {
    let plan = plan(2)?;
    let view = View::new(0, [0, 1, 2]);
    let queries = [Some(&1), Some(&2), None].map(|action| ActionQuery {
        observation: &view,
        action,
        seed: 42,
    });
    let mut online = QTable::default();
    online.set(0, 1, 1.)?;
    let rule = PriorUpdate::new(1.).with_value(PriorValue::Soft);
    let mut table = online.policy(rule);
    let mut learned = ValuePolicy::new(&online, rule);
    let table = plan
        .evaluator(&mut table)
        .evaluate_policy_costs(&queries)?
        .into_rows()
        .collect::<Vec<_>>();
    let learned = plan
        .evaluator(&mut learned)
        .evaluate_policy_costs(&queries)?;
    assert!(learned.into_rows().eq(table.iter().copied()));
    assert_eq!(table[1].0.probability, 0.25);
    assert_eq!(table[2].0.probability, 0.);
    assert!(!table[0].1.is_zero());
    for (estimate, cost) in &table {
        assert_eq!(estimate.value, table[0].0.value);
        assert_eq!(*cost, table[0].1);
    }
    Ok(())
}

#[test]
fn reject_bad_masks_counts_and_free_probabilities() -> Check {
    let plan = plan(2)?;
    let view = View::new(0, [1, 0, 2]);
    let request = ActionQuery {
        seed: 33,
        observation: &view,
        action: Some(&1),
    };
    let mut replies = |_: &[ActionQuery<'_, View, usize>]| -> Result<_, Error> {
        Ok(vec![ActionEstimate {
            q: 2.,
            probability: 2.,
            value: 1.,
        }])
    };
    let mut teacher = plan.evaluator(&mut replies);
    assert_eq!(
        teacher.evaluate_policy(&[request]),
        Err(DeploymentError::Estimate { state: 0 }),
    );
    assert_eq!(
        teacher.evaluate_policy(&[request, request]),
        Err(DeploymentError::Count {
            expected: 2,
            received: 1
        }),
    );
    assert_eq!(
        teacher.evaluate_policy(&[ActionQuery {
            action: Some(&3),
            ..request
        }]),
        Err(DeploymentError::Choice { state: 0 }),
    );
    assert_eq!(
        teacher.evaluate_policy(&[ActionQuery {
            observation: &View::new(0, [0, 1]),
            ..request
        }]),
        Err(DeploymentError::Observation { state: 0 }),
    );
    Ok(())
}

#[test]
fn reject_unavailable_actions_but_allow_valid_ones_without_samples() -> Check {
    use crate::rl::mdp::Empirical;
    let baseline = [[1., 0., 0.], [0.; 3]];
    let mut data = Empirical::new(2, 3)?;
    let view = View::new(0, [0, 1]);
    data.observe(&Transition {
        observation: view.clone(),
        action: 0,
        info: (),
        next: Step::terminal(View::new(1, []), 1.),
    })?;
    let empirical = data.baseline_model(0, &baseline, 1)?;
    let complete = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 1, 1.)],
                vec![Branch::new(1., 1, 2.)],
                vec![],
            ],
            vec![vec![]; 3],
        ],
    )?
    .baseline_model(&baseline, 1, |s, a| data.visits(s, a))?;
    for plan in [empirical, complete] {
        let mut policy = plan.model().value_iteration(1., 1e-9, 2)?;
        let mut evaluator = plan.evaluator(&mut policy);
        let query = ActionQuery {
            observation: &view,
            action: Some(&1),
            seed: 0,
        };
        let ok = evaluator.evaluate_policy(&[query])?;
        assert_eq!(
            ok[0],
            PolicyEstimate {
                value: 1.,
                probability: 0.
            }
        );
        let wrong = View::new(0, [0, 1, 2]);
        assert_eq!(
            evaluator.evaluate_policy(&[ActionQuery {
                observation: &wrong,
                ..query
            }]),
            Err(DeploymentError::Observation { state: 0 }),
        );
    }
    Ok(())
}

#[test]
fn skipped_state_ids_do_not_move_a_policy_to_another_observation() -> Check {
    let task = Mdp::new(
        1,
        vec![
            vec![vec![], vec![]],
            vec![vec![Branch::new(1., 0, 1.)], vec![Branch::new(1., 0, 5.)]],
        ],
    )?;
    let plan = task.baseline_model(
        &[[0., 0.], [0.25, 0.75]],
        2,
        |_, a| if a == 0 { 1 } else { 5 },
    )?;
    let baseline = plan.conditional_baseline();
    let values = plan.model().evaluate_mixture(&baseline, 1., 1)?;
    let mut frozen = plan.model().freeze_mixture(&baseline, &values)?;
    assert!(frozen.act(&View::new(0, [0]), &mut Rng::new(9)).is_err());
    let obs = View::new(1, [1, 0]);
    let queries = obs
        .actions
        .iter()
        .map(|a| ActionQuery {
            observation: &obs,
            action: Some(a),
            seed: 0,
        })
        .collect::<Vec<_>>();
    let estimates = plan.evaluator(&mut frozen).evaluate_policy(&queries)?;
    assert_eq!(
        estimates[0],
        PolicyEstimate {
            value: 4.,
            probability: 0.75
        }
    );
    assert_eq!(
        estimates[1],
        PolicyEstimate {
            value: 4.,
            probability: 0.25
        }
    );
    assert!(task.freeze_mixture(&baseline, &[1.]).is_err());
    assert!(task.freeze_mixture(&baseline, &[1., f64::NAN]).is_err());
    assert!(task.freeze_mixture(&[[1., 0.], [1., 0.]], &values).is_err());
    assert!(
        plan.model()
            .freeze_mixture(&[[0., 0.], [1., 0.]], &values)
            .is_err()
    );
    Ok(())
}

#[test]
fn a_skipped_free_branch_has_zero_mass_without_a_fictitious_q() -> Check {
    use crate::rl::control::FrozenActions;
    let plan = plan(2)?;
    let mut teacher = FrozenActions::<f64>::from_visited(
        4,
        &[0],
        &[3, 0, 0, 0],
        &[3., f64::NAN, f64::NAN, f64::NAN],
        crate::root::Rule::Visits,
    )?;
    let view = View::new(0, [0, 1, 2]);
    let query = ActionQuery {
        seed: 2,
        observation: &view,
        action: Some(&1),
    };
    let out = plan
        .evaluator(&mut teacher.as_policy())
        .evaluate_policy(&[query])?;
    assert_eq!(
        out[0],
        PolicyEstimate {
            probability: 0.,
            value: 3.
        }
    );
    assert!(
        plan.evaluator(&mut teacher)
            .evaluate_policy(&[query])
            .is_err()
    );
    Ok(())
}

#[test]
fn enumerating_deployed_actions_recovers_the_regularized_search_value() -> Check {
    let plan = plan(2)?;
    let view = View::new(0, [2, 0, 1]);
    // The reduced Q values both include a quarter of the protected reward.
    let mut table = QTable::default();
    table.set(0, 0, 1.25)?;
    table.set(0, 1, 2.)?;
    let rule = PriorUpdate::new(1.).with_value(PriorValue::Soft);
    let mut teacher = table.policy(rule);
    let queries = view
        .actions
        .iter()
        .map(|a| ActionQuery {
            seed: 0,
            observation: &view,
            action: Some(a),
        })
        .collect::<Vec<_>>();
    let mut evaluator = plan.evaluator(&mut teacher);
    let estimates = evaluator.evaluate_policy(&queries)?;
    let rows = view
        .actions
        .iter()
        .zip(&estimates)
        .map(|(&a, e)| Transition {
            observation: view.clone(),
            action: a,
            info: e.probability,
            next: Step::terminal(View::new(1, []), [0., 1., 5., 9.][a]),
        })
        .collect::<Vec<_>>();
    let values = reanalyze_vtrace(&rows, &mut evaluator, TraceConfig::default(), |p| *p)?;
    let recovered = values
        .iter()
        .zip(&estimates)
        .map(|(v, e)| v.target * e.probability)
        .sum::<f64>();
    assert!((recovered - estimates[0].value).abs() < 1e-14);
    Ok(())
}
