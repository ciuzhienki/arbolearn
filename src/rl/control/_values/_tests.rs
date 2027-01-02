use super::*;
use crate::rl::{control::EpsilonGreedy, reanalyze};
use crate::utility::GeneralSum;
use std::convert::Infallible;

mod argmax;
mod sweep;

#[test]
fn the_second_scorer_changes_the_label_and_leaves_play_to_the_selector() {
    use crate::rl::control::Collector;
    let mut online = QTable::default();
    let mut critic = QTable::default();
    for (a, q, v) in [('a', 9., 8.), ('b', 9., 2.), ('c', 0., 100.)] {
        online.set(0, a, q).unwrap();
        critic.set(0, a, v).unwrap();
    }
    let obs = Discrete::new(0, ['b', 'c', 'a']);
    for selection in [Selection::Mode, Selection::Sample] {
        let base = ValuePolicy::new(&online, Rule::GREEDY);
        let mut single = Collector::new(base.with_selection(selection));
        let mut double = Collector::new(base.with_critic(&critic).with_selection(selection));
        let decisions = reanalyze(&mut double, (0..64).map(|s| (s, &obs))).unwrap();
        let mut saw_a = false;
        for (i, d) in decisions.into_iter().enumerate() {
            let mut rng = Rng::new(i as u64);
            let mut other = rng.clone();
            let first = single.act(&obs, &mut rng).unwrap();
            assert_eq!(d, double.act(&obs, &mut other).unwrap());
            assert_eq!(rng, other);
            assert_eq!(first.action, d.action);
            assert_eq!(first.info.probability, d.info.probability);
            assert_eq!(first.info.targets.policy, d.info.targets.policy);
            assert_eq!(first.info.targets.value, Some(9.));
            assert_eq!(d.info.targets.value, Some(5.));
            assert_ne!(d.action, 'c');
            saw_a |= d.action == 'a';
            if selection == Selection::Mode {
                assert_eq!(rng, Rng::new(i as u64));
                assert_eq!((d.action, d.info.probability), ('b', 1.));
            } else {
                assert_eq!(d.info.probability, 0.5);
            }
        }
        assert_eq!(saw_a, selection == Selection::Sample);
        let queries = ['a', 'b', 'c'].each_ref().map(|a| ActionQuery {
            seed: 0,
            observation: &obs,
            action: Some(a),
        });
        let estimates = double.policy.evaluate_actions(&queries).unwrap();
        let rows = estimates
            .into_iter()
            .map(|e| (e.value, e.q, e.probability))
            .collect::<Vec<_>>();
        assert_eq!(rows, [(5., 8., 0.5), (5., 2., 0.5), (5., 100., 0.)]);
    }
}

#[test]
fn action_sampling_and_replay_share_the_same_root() {
    let mut table = QTable::default();
    for (a, value) in [('a', 1.), ('b', 5.), ('c', 5.), ('d', 99.)] {
        table.set(0, a, value).unwrap();
    }
    let obs = Discrete::new(0, ['b', 'a', 'c']);
    for rule in [
        Rule::GREEDY,
        Rule::Argmax,
        Rule::EpsilonGreedy(0.4),
        Rule::Boltzmann(3.),
        Rule::Elite(2),
        Rule::Visits,
    ] {
        let mut actor = ValuePolicy::new(&table, rule);
        let expected = table.targets_with(&obs, rule).unwrap();
        assert_eq!(
            actor.targets(&[&obs]).unwrap(),
            std::slice::from_ref(&expected)
        );
        let decisions = reanalyze(&mut actor, (0..64).map(|i| (i, &obs))).unwrap();
        for (i, d) in decisions.into_iter().enumerate() {
            assert_eq!(d.info, expected);
            assert_eq!(d, actor.act(&obs, &mut Rng::new(i as u64)).unwrap());
        }
        let queries = obs
            .actions
            .iter()
            .map(Some)
            .chain([None])
            .map(|action| ActionQuery {
                seed: 13,
                observation: &obs,
                action,
            })
            .collect::<Vec<_>>();
        let estimates = actor.evaluate_actions(&queries).unwrap();
        assert_eq!(
            estimates[3],
            ActionEstimate::bootstrap(expected.value.unwrap())
        );
        for (&estimate, &(a, p)) in estimates.iter().zip(&expected.policy) {
            assert_eq!(estimate.value, expected.value.unwrap());
            assert_eq!(estimate.q, table.value(&0, &a));
            assert_eq!(
                Some(estimate.probability),
                expected.probability_of(Selection::Sample, |&b| b == a)
            );
            if let Rule::EpsilonGreedy(e) = rule {
                let reference = table
                    .action_estimate(&obs, &a, EpsilonGreedy::new(e).unwrap())
                    .unwrap();
                assert_eq!(reference.probability, p);
                assert!((estimate.value - reference.value).abs() < 1e-14);
            }
        }
    }
    let mut actor = ValuePolicy::new(&table, Rule::Visits);
    let query = ActionQuery {
        seed: 0,
        observation: &obs,
        action: Some(&'d'),
    };
    assert_eq!(
        actor.evaluate_actions(&[query]),
        Err(ValueError::MissingAction)
    );
    let repeated = Discrete::new(0, ['a', 'a']);
    assert_eq!(
        actor.targets(&[&repeated]),
        Err(ValueError::Source(Error::DuplicateAction))
    );
}

#[test]
fn closure_uses_the_acting_player_and_checks_cardinality() {
    let mut calls = 0;
    let source = |obs: &[&u8]| -> Result<Vec<Scores<_, _>>, Infallible> {
        calls += 1;
        Ok(obs
            .iter()
            .map(|&&player| Scores {
                player,
                values: vec![(0, GeneralSum([2., 1.])), (1, GeneralSum([1., 2.]))],
            })
            .collect())
    };
    let mut actor = ValuePolicy::new(source, Rule::GREEDY);
    assert!(actor.targets(&[]).unwrap().is_empty());
    let rows = actor.targets(&[&0, &1]).unwrap();
    assert_eq!(rows[0].value, Some(GeneralSum([2., 1.])));
    assert_eq!(rows[1].value, Some(GeneralSum([1., 2.])));
    assert_eq!(
        actor.targets(&[&2]),
        Err(ValueError::Target(root::Error::NoDecision))
    );
    assert_eq!(calls, 2);
    let mut wrong = ValuePolicy::new(
        |_: &[&()]| Ok::<_, ()>(Vec::<Scores<usize>>::new()),
        Rule::Visits,
    );
    assert_eq!(
        wrong.targets(&[&()]),
        Err(ValueError::Count {
            expected: 1,
            received: 0
        })
    );
}

#[test]
fn recorded_actions_must_identify_a_unique_score() {
    let duplicate = |_: &[&()]| {
        Ok::<_, ()>(vec![Scores {
            player: 0,
            values: vec![(0, 1.), (0, 2.)],
        }])
    };
    let mut actor = ValuePolicy::new(duplicate, Rule::Visits);
    assert_eq!(
        actor.evaluate_actions(&[ActionQuery {
            seed: 1,
            observation: &(),
            action: Some(&0)
        }]),
        Err(ValueError::RepeatedAction)
    );
    let empty = Scores {
        player: 1,
        values: vec![(0, 3.)],
    };
    assert_eq!(empty.greedy(), None);
}

#[test]
fn double_visit_sweeps_keep_the_integer_denominator_after_cancellation() {
    let mut select = QTable::default();
    let mut critic = QTable::default();
    let obs = Discrete::new(0, [0, 1, 2]);
    for (a, payoff) in [f64::MAX, -f64::MAX, 5.].into_iter().enumerate() {
        select.set(0, a, a as f64).unwrap();
        critic.set(0, a, payoff).unwrap();
    }
    let mut policy = ValuePolicy::new(&select, Rule::Visits).with_critic(&critic);
    let row = policy.targets(&[&obs]).unwrap().remove(0);
    assert_eq!(row.value, Some(5. / 3.));
    assert_ne!(row.value, Some(5. * (1. / 3.)));
    assert_eq!(row.policy, [(0, 1. / 3.), (1, 1. / 3.), (2, 1. / 3.)]);
}

#[test]
fn double_selection_uses_the_acting_player_and_backs_up_both_coordinates() {
    let mut batches = Vec::new();
    let actor = |inputs: &[&()]| {
        batches.push(inputs.len());
        Ok::<_, ()>(vec![
            Scores {
                player: 1,
                values: vec![
                    ('x', GeneralSum([9., 2.])),
                    ('y', GeneralSum([0., 6.])),
                    ('z', GeneralSum([5., 6.]))
                ]
            };
            inputs.len()
        ])
    };
    let critic = |inputs: &[&()]| {
        Ok::<_, Infallible>(vec![
            Scores {
                player: 1,
                values: vec![
                    ('x', GeneralSum([4., -8.])),
                    ('y', GeneralSum([8., 0.])),
                    ('z', GeneralSum([-8., 16.]))
                ]
            };
            inputs.len()
        ])
    };
    let mut agent = ValuePolicy::new(actor, Rule::EpsilonGreedy(0.75)).with_critic(critic);
    let queries = [Some(&'x'), Some(&'y'), Some(&'z'), None].map(|action| ActionQuery {
        observation: &(),
        action,
        seed: 0,
    });
    assert!(agent.evaluate_actions(&[]).unwrap().is_empty());
    let result = agent.evaluate_actions(&queries).unwrap();
    let target = agent.targets(&[&()]).unwrap().pop().unwrap();
    assert_eq!(target.policy, [('x', 0.25), ('y', 0.375), ('z', 0.375)]);
    let expected = GeneralSum([1., 4.]);
    assert_eq!(target.value, Some(expected));
    assert_eq!(result[3], ActionEstimate::bootstrap(expected));
    for (i, (_, q)) in critic(&[&()]).unwrap()[0].values.iter().enumerate() {
        assert_eq!(
            result[i],
            ActionEstimate {
                q: *q,
                probability: target.policy[i].1,
                value: expected
            }
        );
    }
    assert_eq!(batches, [4, 1]);
}

#[test]
fn double_evaluation_checks_both_sources_before_pairing_legal_actions() {
    let mut online = QTable::default();
    online.set(0, 'a', 9.).unwrap();
    let obs = Discrete::new(0, ['a', 'b']);
    let other = Discrete::new(1, ['b', 'a']);
    let actor = ValuePolicy::new(&online, Rule::GREEDY);
    let source = |_: &[&Discrete<i32, char>]| {
        Ok::<_, ()>(vec![
            Scores {
                player: 0,
                values: vec![('a', 1.), ('b', 0.)]
            };
            2
        ])
    };
    let mut agent = actor.with_critic(source);
    assert_eq!(
        agent.targets(&[&obs, &other]),
        Err(DoubleError::Misaligned { row: 1 })
    );
    assert_eq!(
        agent.targets(&[&obs]),
        Err(DoubleError::Critic(ValueError::Count {
            expected: 1,
            received: 2
        }))
    );
    let wrong = |_: &[&Discrete<i32, char>]| {
        Ok::<_, ()>(vec![Scores {
            player: 1,
            values: vec![('a', 1.), ('b', 0.)],
        }])
    };
    assert_eq!(
        actor.with_critic(wrong).targets(&[&obs]),
        Err(DoubleError::Misaligned { row: 0 })
    );
    let bad = |_: &[&Discrete<i32, char>]| {
        Ok::<_, ()>(vec![Scores {
            player: 0,
            values: vec![('a', 1.), ('b', f64::NAN)],
        }])
    };
    assert_eq!(
        actor.with_critic(bad).targets(&[&obs]),
        Err(DoubleError::Critic(ValueError::Target(
            root::Error::NonFinite
        )))
    );
    let fail = |_: &[&Discrete<i32, char>]| Err::<Vec<Scores<char>>, _>("offline");
    assert_eq!(
        actor.with_critic(fail).targets(&[&obs]),
        Err(DoubleError::Critic(ValueError::Source("offline")))
    );
    assert_eq!(
        ValuePolicy::new(fail, Rule::GREEDY)
            .with_critic(&online)
            .targets(&[&obs]),
        Err(DoubleError::Selector(ValueError::Source("offline")))
    );
    let query = ActionQuery {
        observation: &obs,
        action: Some(&'z'),
        seed: 0,
    };
    assert_eq!(
        actor.with_critic(&online).evaluate_actions(&[query]),
        Err(DoubleError::Critic(ValueError::MissingAction))
    );
    let mut invalid = ValuePolicy::new(&online, Rule::Elite(3)).with_critic(&online);
    assert_eq!(
        invalid.targets(&[&obs]),
        Err(DoubleError::Selector(ValueError::Target(
            root::Error::InvalidRule
        )))
    );
}

#[test]
fn table_and_fixed_rule_share_exactly_the_same_selector_at_every_cut() {
    let obs = Discrete::new(1, [2, 0, 3]);
    let mut a = QTable::default();
    let mut c = QTable::default();
    for (i, (p, q)) in [(2., 7.), (900., 900.), (3., 2.), (2., 8.)]
        .into_iter()
        .enumerate()
    {
        a.set(1, i, p).unwrap();
        c.set(1, i, q).unwrap();
    }
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.1),
        Rule::Elite(2),
        Rule::Boltzmann(0.7),
    ] {
        let mut pair = ValuePolicy::new(&a, rule).with_critic(&c);
        let label = pair.selector.targets(&[&obs]).unwrap().pop().unwrap();
        let target = pair.targets(&[&obs]).unwrap().pop().unwrap();
        let expected = label.evaluate(|action| c.value(&1, action)).unwrap();
        assert_eq!(label.policy, target.policy);
        assert!((target.value.unwrap() - expected).abs() < 1e-12);
        for &(action, _) in &label.policy {
            // This policy draws from the materialized distribution,
            // including for epsilon-greedy targets. Replay must use
            // the sampling mass after the same rescaling.
            let p = label
                .probability_of(Selection::Sample, |&a| a == action)
                .unwrap();
            let q = ActionQuery {
                seed: 0,
                action: Some(&action),
                observation: &obs,
            };
            assert_eq!(
                pair.evaluate_actions(&[q]).unwrap()[0],
                ActionEstimate {
                    value: target.value.unwrap(),
                    probability: p,
                    q: c.value(&1, &action)
                }
            );
        }
    }
}

#[test]
fn deterministic_reads_keep_the_winners_complete_utility_without_scratch() {
    let mut row = Scores {
        player: 1,
        values: vec![
            (3, GeneralSum([8., 3.])),
            (2, GeneralSum([2., 3.])),
            (1, GeneralSum([9., 1.])),
        ],
    };
    let estimate = |row: &Scores<u8, GeneralSum<2>>, action| row.first_estimate::<()>(action);
    assert_eq!(
        estimate(&row, Some(&2)).unwrap(),
        ActionEstimate {
            value: GeneralSum([8., 3.]),
            q: GeneralSum([2., 3.]),
            probability: 0.
        }
    );
    assert_eq!(estimate(&row, Some(&3)).unwrap().probability, 1.);
    assert_eq!(
        estimate(&row, None).unwrap(),
        ActionEstimate::bootstrap(GeneralSum([8., 3.]))
    );
    assert_eq!(estimate(&row, Some(&4)), Err(ValueError::MissingAction));
    row.values[2].0 = 3;
    assert_eq!(estimate(&row, Some(&3)), Err(ValueError::RepeatedAction));
    row.values[2].1 = GeneralSum([f64::NAN, 1.]);
    assert_eq!(
        estimate(&row, None),
        Err(ValueError::Target(root::Error::NonFinite))
    );
    row.player = 2;
    assert_eq!(
        estimate(&row, None),
        Err(ValueError::Target(root::Error::NoDecision))
    );
}

#[test]
fn collector_replay_and_constant_critic_keep_the_prior_and_its_price() {
    use crate::rl::control::Collector;
    use crate::root::{PriorUpdate, PriorValue};
    let mut online = QTable::default();
    online.set(2, 'b', 1.).unwrap();
    online.set(2, 'c', 100.).unwrap();
    let mut target = QTable::default();
    for a in ['a', 'b', 'c'] {
        target.set(2, a, 4.).unwrap();
    }
    let obs = Discrete::new(2, ['b', 'c', 'a']);
    let update = PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft);
    let rule = ActionPrior::new(update, |o: &Discrete<i32, char>, a: &char| {
        assert_eq!(o.state, 2);
        match a {
            'a' => 3.,
            'b' => 1.,
            _ => 0.,
        }
    });
    let mut actor = ValuePolicy::new(&online, rule);
    let expected = actor.targets(&[&obs]).unwrap().remove(0);
    let soft = 1.5_f64.ln() / 3_f64.ln();
    assert!((expected.value.unwrap() - soft).abs() < 1e-14);
    assert!((expected.policy[0].1 - 0.5).abs() < 1e-14);
    assert_eq!(expected.policy[1], ('c', 0.));
    let query = ActionQuery {
        seed: 0,
        observation: &obs,
        action: Some(&'c'),
    };
    let raw = actor.evaluate_actions(&[query]).unwrap()[0];
    assert_eq!(
        (raw.value, raw.q, raw.probability),
        (expected.value.unwrap(), 100., 0.)
    );
    let labels = reanalyze(&mut actor, (0..16).map(|i| (i, &obs))).unwrap();
    assert!(
        labels
            .into_iter()
            .all(|d| d.action != 'c' && d.info == expected)
    );
    let mut pair = actor.with_critic(&target);
    let backed = pair.targets(&[&obs]).unwrap().remove(0);
    assert_eq!(backed.policy, expected.policy);
    assert!((backed.value.unwrap() - (4. - (0.5 - soft))).abs() < 1e-14);
    let row = pair.evaluate_actions(&[query]).unwrap()[0];
    assert_eq!(
        (row.value, row.q, row.probability),
        (backed.value.unwrap(), 4., 0.)
    );
    let mut collector = Collector::new(pair);
    let records = reanalyze(&mut collector, (0..16).map(|i| (i, &obs))).unwrap();
    for d in records {
        assert_eq!(d.info.targets, backed);
        assert!((d.info.probability - 0.5).abs() < 1e-14);
    }
    let unsupported = Discrete::new(2, ['c']);
    assert!(matches!(
        actor.targets(&[&unsupported]),
        Err(ValueError::Target(root::Error::NoDecision))
    ));
}
