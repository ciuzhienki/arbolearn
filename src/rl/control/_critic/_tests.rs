use super::*;
use crate::rl::control::{Collector, QTable, ValuePolicy};
use crate::rl::returns::{TraceConfig, reanalyze_returns};
use crate::rl::{Step, Transition, reanalyze};
use crate::root::Rule;
use crate::utility::GeneralSum;
use std::cell::Cell;

#[test]
fn a_critic_preserves_the_actors_shared_probability_lookup() {
    struct Actor(Cell<usize>);
    impl ActionProbability<(), usize, ()> for Actor {
        fn action_probability(
            &self,
            _: &(),
            decision: &Decision<usize>,
            action: &usize,
        ) -> Option<f64> {
            self.0.set(self.0.get() + 1);
            Some(f64::from(decision.action == *action))
        }

        fn action_probabilities(
            &self,
            _: &(),
            decision: &Decision<usize>,
            actions: &[usize],
        ) -> Option<Vec<f64>> {
            self.0.set(self.0.get() + 1);
            Some(
                actions
                    .iter()
                    .map(|&a| f64::from(decision.action == a))
                    .collect(),
            )
        }
    }
    let actor = PolicyWithCritic::new(Actor(Cell::new(0)), ());
    assert_eq!(
        actor.action_probabilities(&(), &Decision::new(1), &[2, 1, 0, 1]),
        Some(vec![0., 1., 0., 1.])
    );
    assert_eq!(actor.policy.0.get(), 1);
}

#[test]
fn repeated_proposals_share_one_estimate_per_action_in_both_lookup_paths() {
    let labels = TrainingTargets {
        policy: vec![(2, 0.25), (0, 0.25), (2, 0.5), (777, 0.)],
        value: None::<f64>,
    };
    for n in [3, 16, 17, 256] {
        let mut scores = Scores {
            player: 1,
            values: (0..n)
                .rev()
                .map(|a| {
                    (
                        a,
                        GeneralSum(match a {
                            0 => [-4., 4.],
                            2 => [12., -4.],
                            _ => [3., 3.],
                        }),
                    )
                })
                .collect(),
        };
        let estimate = scores.evaluate_policy(&labels, Some(&2)).unwrap();
        let value = GeneralSum([8., -2.]);
        assert_eq!(estimate.value, value);
        assert_eq!(estimate.q, GeneralSum([12., -4.]));
        assert_eq!(estimate.probability, 0.75);
        let other = scores.evaluate_policy(&labels, Some(&1)).unwrap();
        assert_eq!(other.q, GeneralSum([3., 3.]));
        assert_eq!(other.probability, 0.);
        assert_eq!(
            scores.evaluate_policy(&labels, None),
            Ok(ActionEstimate::bootstrap(value))
        );
        assert_eq!(
            scores.evaluate_policy(&labels, Some(&777)),
            Err(Error::MissingValue)
        );
        scores.values.push(scores.values[0]);
        assert_eq!(
            scores.evaluate_policy(&labels, None),
            Err(Error::DuplicateAction)
        );
        scores.values.pop();
        scores.values.pop();
        assert_eq!(
            scores.evaluate_policy(&labels, None),
            Err(Error::MissingValue)
        );
    }
}

#[test]
fn invalid_weights_are_rejected_before_querying_the_critic() {
    let mut labels = TrainingTargets {
        policy: vec![(0, 0.), (1, 1.), (2, 0.)],
        value: Some(0.),
    };
    let mut seen = vec![];
    assert_eq!(
        labels.try_evaluate(|a| {
            seen.push(*a);
            Err::<f64, _>(Error::MissingValue)
        }),
        Err(Error::MissingValue)
    );
    assert_eq!(seen, [1]);
    let mut q = Scores {
        player: 1,
        values: vec![(1, 3.), (2, f64::NAN)],
    };
    assert_eq!(q.evaluate_policy(&labels, None), Err(Error::InvalidPlayer));
    q.player = 0;
    assert_eq!(q.evaluate_policy(&labels, None), Err(Error::NonFinite));
    q.values.pop();
    labels.policy[0].1 = 0.1;
    assert_eq!(
        q.evaluate_policy(&labels, None),
        Err(Error::InvalidProbability)
    );
    assert_eq!(
        labels.try_evaluate(|a| {
            seen.push(*a);
            Ok::<_, root::Error>(2.)
        }),
        Err(root::Error::NoDecision)
    );
    assert_eq!(seen, [1]);
}

#[test]
fn reading_a_finished_policy_agrees_with_fused_double_backups() {
    let mut online = QTable::default();
    let mut critic = QTable::default();
    online.set(1, 0, 5.).unwrap();
    online.set(1, 2, 5.).unwrap();
    critic.set(1, 0, 4.).unwrap();
    critic.set(1, 2, -8.).unwrap();
    let obs = Discrete::new(1, [2, 1, 0]);
    let queries = [Some(&1), None, Some(&0), Some(&2)].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 31,
    });
    for rule in [
        Rule::Argmax,
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.75),
        Rule::Visits,
        Rule::Elite(2),
        Rule::Boltzmann(2.),
    ] {
        let mut actor = ValuePolicy::new(&online, rule);
        let mut joint = actor.with_critic(&critic);
        let mut split = PolicyWithCritic::new(actor, &critic);
        let estimates = split.evaluate_actions(&queries).unwrap();
        let fused = joint.evaluate_actions(&queries).unwrap();
        for (x, y) in estimates.iter().zip(&fused) {
            assert_eq!(x.q, y.q);
            assert!((x.value - y.value).abs() < 1e-14);
            assert!((x.probability - y.probability).abs() < 1e-14);
        }
        let batch = reanalyze(&mut split, [(31, &obs), (55, &obs)]).unwrap();
        for (row, seed) in batch.iter().zip([31, 55]) {
            let mut rng = Rng::new(seed);
            let mut original = rng.clone();
            let expected = actor.act(&obs, &mut original).unwrap();
            assert_eq!(*row, split.act(&obs, &mut rng).unwrap());
            assert_eq!(rng, original);
            assert_eq!(row.action, expected.action);
            assert_eq!(row.info.policy, expected.info.policy);
            assert_eq!(row.info.value, Some(estimates[0].value));
        }
    }
}

#[test]
fn tree_backup_and_retrace_keep_the_same_frozen_critic() {
    let online = QTable::default();
    let mut critic = QTable::default();
    critic.set(1, 0, 4.).unwrap();
    let obs = Discrete::new(1, [0, 1]);
    let rows = [
        Transition {
            observation: Discrete::new(0, [0]),
            action: 0,
            info: 1.,
            next: Step::new(obs.clone(), 1.),
        },
        Transition {
            observation: obs,
            action: 0,
            info: 0.25,
            next: Step::terminal(Discrete::new(2, []), 8.),
        },
    ];
    let mut target = PolicyWithCritic::new(ValuePolicy::new(&online, Rule::GREEDY), &critic);
    let cfg = TraceConfig {
        gamma: 0.5,
        ..TraceConfig::default()
    };
    assert_eq!(
        reanalyze_returns(&rows, &mut target, cfg, |_| None).unwrap(),
        [3., 8.]
    );
    assert_eq!(
        reanalyze_returns(&rows, &mut target, cfg, |&p| Some(p)).unwrap(),
        [4., 8.]
    );
}

#[test]
fn failed_scalar_queries_leave_the_stream_untouched() {
    let obs = Discrete::new(0, [0, 1]);
    let actor = |_: &Discrete<i32, i32>, rng: &mut Rng| {
        let _ = rng.next_u64();
        Ok::<_, ()>(Decision {
            action: 0,
            info: TrainingTargets {
                policy: vec![(0, 1.)],
                value: None::<f64>,
            },
        })
    };
    let mut rng = Rng::new(1);
    for failure in 0..3 {
        let critic = |_: &[&Discrete<i32, i32>]| match failure {
            0 => Ok(vec![]),
            1 => Err("failed"),
            _ => Ok(vec![Scores {
                player: 0,
                values: vec![(1, 0.)],
            }]),
        };
        let mut pair = PolicyWithCritic::new(actor, critic);
        let err = pair.act(&obs, &mut rng).unwrap_err();
        assert_eq!(
            err,
            match failure {
                0 => CriticError::Critic(ValueError::Count {
                    expected: 1,
                    received: 0
                }),
                1 => CriticError::Critic(ValueError::Source("failed")),
                _ => CriticError::Invalid {
                    row: 0,
                    error: Error::WrongValueCount
                },
            }
        );
        assert_eq!(rng, Rng::new(1));
    }
}

#[test]
fn empty_batches_and_illegal_recordings_cost_no_inference() {
    let calls = Cell::new(0);
    let source = |obs: &[&Discrete<u8, u8>]| {
        calls.set(calls.get() + 1);
        Ok::<_, ()>(vec![
            Scores {
                player: 0,
                values: vec![(1, 2.), (2, 4.)]
            };
            obs.len()
        ])
    };
    let obs = Discrete::new(4, [1, 2]);
    let mut actor = PolicyWithCritic::new(ValuePolicy::new(source, Rule::GREEDY), source);
    assert!(actor.act_batch(&mut []).unwrap().is_empty());
    assert!(actor.evaluate_actions(&[]).unwrap().is_empty());
    let queries = [Some(&1), None, Some(&0)].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 31,
    });
    assert!(matches!(
        actor.evaluate_actions(&queries),
        Err(CriticError::Invalid {
            row: 2,
            error: Error::IllegalAction
        })
    ));
    assert_eq!(calls.get(), 0);
    let valid = actor.evaluate_actions(&queries[..2]).unwrap();
    assert_eq!(valid[0].probability, 0.);
    assert_eq!(calls.get(), 2);
    let mut collector = Collector::new(actor);
    let recorded = collector.act(&obs, &mut Rng::new(1)).unwrap();
    assert_eq!(recorded.info.probability, 1.);
    assert_eq!(recorded.info.targets.value, Some(4.));
}

#[cfg(feature = "search")]
#[test]
fn unvisited_actions_can_be_recorded_even_at_a_one_visit_root() {
    use crate::rl::planning::{ActionValues, Planner};
    use crate::search::Noise;
    let obs = Discrete::new(1u8, [3u8, 1, 2]);
    let mut p =
        Planner::new(ActionValues::new(|_: &u8, a: u8| f64::from(a)), 1).with_rule(Rule::Visits);
    p.spec.noise = Noise::Zero;
    let mut critic = QTable::default();
    for &a in &obs.actions {
        critic.set(1, a, -f64::from(a)).unwrap();
    }
    let plan = p.recurrent().act(&obs, &mut Rng::new(5)).unwrap();
    let mut target = p.recurrent().with_critic(&critic);
    let chosen = target.act(&obs, &mut Rng::new(5)).unwrap();
    assert_eq!(chosen.action, plan.action);
    assert_eq!(chosen.info.policy, plan.info.policy);
    assert_eq!(chosen.info.value, Some(-f64::from(plan.action)));
    let queries = [Some(&3), Some(&1), Some(&2), None].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 5,
    });
    let estimates = target.evaluate_actions(&queries).unwrap();
    for (q, &a) in estimates.iter().zip(&obs.actions) {
        assert_eq!(Some(q.value), chosen.info.value);
        assert_eq!(q.probability, f64::from(a == chosen.action));
        assert_eq!(q.q, -f64::from(a));
    }
    assert_eq!(estimates[3], ActionEstimate::bootstrap(estimates[0].value));
}

#[cfg(feature = "search")]
#[test]
fn a_deterministic_game_actor_still_teaches_a_distribution() {
    use crate::_testing::tictactoe::TicTacToe;
    use crate::rl::planning::{Planner, Play, Position, Uniform};
    use crate::search::Noise;
    use crate::utility::ZeroSum;
    let obs = Discrete::new(TicTacToe::default(), [1u8, 4, 8]);
    let mut planner = Planner::new(Uniform, 9).with_rule(Rule::EpsilonGreedy(1.));
    planner.spec.noise = Noise::Zero;
    planner.play = Play::Mode;
    let critic = |observations: &[&Position<TicTacToe>]| {
        Ok::<_, ()>(vec![
            Scores {
                player: 0,
                values: vec![(1, ZeroSum(1.)), (4, ZeroSum(-1.)), (8, ZeroSum(0.))],
            };
            observations.len()
        ])
    };
    let mut paired = planner.with_critic(critic);
    let q = paired
        .evaluate_actions(&[ActionQuery {
            observation: &obs,
            action: Some(&4),
            seed: 100,
        }])
        .unwrap();
    assert_eq!(q[0].probability, 1. / 3.);
    assert_eq!(q[0].q, ZeroSum(-1.));
    let mut actor = Collector::new(paired);
    let d = actor.act(&obs, &mut Rng::new(100)).unwrap();
    assert_eq!(d.action, 1);
    assert_eq!(d.info.probability, 1.);
    assert_eq!(d.info.targets.value, Some(ZeroSum(0.)));
    assert_eq!(d.info.targets.policy.len(), 3);
}

#[test]
fn a_failed_batch_restores_each_lane_and_replay_reports_the_same_error() {
    struct Actor(u8);
    impl BatchPolicy<Discrete<u8, u8>> for Actor {
        type Action = u8;
        type Info = TrainingTargets<u8, f64>;
        type Error = ();
        fn act_batch(
            &mut self,
            inputs: &mut [BatchInput<Discrete<u8, u8>>],
        ) -> Result<Vec<Choice<u8, f64>>, ()> {
            for row in inputs.iter_mut() {
                let _ = row.parts().1.next_u64();
            }
            match self.0 {
                0 => inputs.reverse(),
                1 => return Err(()),
                2 => return Ok(vec![]),
                _ => {}
            }
            Ok(vec![
                Decision {
                    action: 1,
                    info: TrainingTargets {
                        policy: vec![(2, 0.75), (1, 0.25)],
                        value: Some(99.)
                    },
                };
                inputs.len()
            ])
        }
    }
    let cases = [Discrete::new(0u8, [1, 2]), Discrete::new(1u8, [1, 2])];
    let critic = |mode| {
        move |obs: &[&Discrete<u8, u8>]| {
            Ok::<_, ()>(
                obs.iter()
                    .map(|x| Scores {
                        player: 0,
                        values: match (x.state, mode) {
                            (1, 3) => vec![(1, 3.), (1, 2.)],
                            (1, 4) => vec![(3, 3.), (1, 2.)],
                            (1, 5) => vec![(1, f64::NAN), (2, 2.)],
                            _ => vec![(2, 4.), (1, 0.)],
                        },
                    })
                    .collect::<Vec<_>>(),
            )
        }
    };
    let queries = cases.each_ref().map(|observation| ActionQuery {
        observation,
        seed: 56,
        action: Some(&2),
    });
    let mut inputs = BatchInput::for_reanalysis([(56, &cases[0]), (59, &cases[1])]);
    inputs.reverse();
    for (mode, expected) in [
        (0, CriticError::Order),
        (1, CriticError::Policy(())),
        (
            2,
            CriticError::Count {
                expected: 2,
                received: 0,
            },
        ),
        (
            3,
            CriticError::Invalid {
                row: 0,
                error: Error::DuplicateAction,
            },
        ),
        (
            4,
            CriticError::Invalid {
                row: 0,
                error: Error::IllegalAction,
            },
        ),
        (
            5,
            CriticError::Invalid {
                row: 0,
                error: Error::NonFinite,
            },
        ),
    ] {
        let mut pair = PolicyWithCritic::new(Actor(mode), critic(mode));
        assert_eq!(pair.act_batch(&mut inputs), Err(expected));
        let replay = match expected {
            CriticError::Invalid { error, .. } => CriticError::Invalid { row: 1, error },
            other => other,
        };
        assert_eq!(pair.evaluate_actions(&queries), Err(replay));
        for (row, seed) in inputs.iter_mut().zip([59, 56]) {
            assert_eq!(row.lane(), usize::from(row.observation().state));
            assert_eq!(*row.parts().1, Rng::new(seed));
        }
    }
    let mut valid = PolicyWithCritic::new(Actor(6), critic(6));
    let output = valid.act_batch(&mut inputs).unwrap();
    assert!(output.iter().all(|d| d.info.value == Some(3.)));
    for (row, seed) in inputs.iter_mut().zip([59, 56]) {
        let mut expected = Rng::new(seed);
        let _ = expected.next_u64();
        assert_eq!(*row.parts().1, expected);
    }
    for estimate in valid.evaluate_actions(&queries).unwrap() {
        assert_eq!(
            (estimate.q, estimate.probability, estimate.value),
            (4., 0.75, 3.)
        );
    }
}

mod priced;
