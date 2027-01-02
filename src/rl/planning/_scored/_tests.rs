use super::*;
use crate::rl::{
    Policy, Step,
    control::{QTable, Scores},
    planning::{Deterministic, OneStep, Planner},
};
use crate::rng::Rng;
use crate::root::Rule;
use crate::search::{Error, Noise};
use crate::utility::GeneralSum;

type Obs = Discrete<i32, usize>;
type Label = Scores<usize>;
fn step(s: &i32, a: usize) -> Result<Step<Obs>, ()> {
    Ok(Step::new(Discrete::new(s + a as i32, [1, 0]), 1.))
}

#[test]
fn one_step_is_a_bellman_backup_of_the_same_score_policy() {
    let obs = Discrete::new(0, [0, 1]);
    let mut q = QTable::default();
    for (state, action, x) in [(0, 0, 1.), (0, 1, 5.), (1, 0, 8.), (1, 1, -4.)] {
        q.set(state, action, x).unwrap();
    }
    for rule in [
        Rule::GREEDY,
        Rule::Boltzmann(0.7),
        Rule::EpsilonGreedy(0.25),
        Rule::Elite(2),
        Rule::Visits,
    ] {
        for scope in [PriorScope::All, PriorScope::Interior, PriorScope::Root] {
            for fields in [ScoreUse::Value, ScoreUse::Prior, ScoreUse::Both] {
                let base = Deterministic::new(0.5, step, |_| -1.).unwrap();
                let mut guided = Scored::new(base, ValuePolicy::new(&q, rule), fields);
                guided.scope = scope;
                let mut first = Vec::new();
                guided.initial(&[&obs], &mut first);
                let Prediction::Decision { priors, value, .. } = &first[0] else {
                    panic!()
                };
                let expected = q.targets_with(&obs, rule).unwrap();
                if fields == ScoreUse::Value || scope == PriorScope::Interior {
                    assert_eq!(priors, &[1., 1.]);
                } else {
                    assert_eq!(
                        priors,
                        &expected
                            .policy
                            .iter()
                            .map(|p| p.1 as f32)
                            .collect::<Vec<_>>()
                    );
                }
                if fields == ScoreUse::Prior || scope == PriorScope::Interior {
                    assert_eq!(*value, -1.);
                } else {
                    assert_eq!(Some(*value), expected.value);
                }
                let scores = OneStep::new(&mut guided).values(&[&obs]).unwrap();
                for &(a, v) in &scores[0].values {
                    let next = step(&0, a).unwrap().observation;
                    let expected = if fields == ScoreUse::Prior || scope == PriorScope::Root {
                        -1.
                    } else {
                        q.expected_value(&next, rule).unwrap()
                    };
                    assert!((1. + 0.5 * expected - v).abs() < 1e-13);
                }
                assert!(guided.last_error().is_none());
            }
        }
    }
}

#[test]
fn missing_outputs_bad_orders_and_predictor_errors_are_recoverable() {
    use std::cell::Cell;
    let mode = Cell::new(0);
    let score = |batch: &[&Obs]| -> Result<Vec<Label>, &'static str> {
        let mut rows = batch
            .iter()
            .map(|obs| Scores {
                player: 0,
                values: obs.actions.iter().map(|&a| (a, 1.)).collect(),
            })
            .collect::<Vec<_>>();
        match mode.get() {
            0 => return Err("network"),
            1 => rows.clear(),
            2 => rows[0].player = 1,
            3 => rows[0].values.reverse(),
            4 => rows[0].values[0].1 = f64::NAN,
            _ => (),
        }
        Ok(rows)
    };
    let base = Deterministic::new(0.5, step, |_| 0.).unwrap();
    let mut model = Scored::new(base, ValuePolicy::new(score, Rule::GREEDY), ScoreUse::Both);
    let obs = Discrete::new(0, [0, 1]);
    for scope in [PriorScope::Root, PriorScope::Interior] {
        model.scope = scope;
        for k in 0..5 {
            mode.set(k);
            let err = OneStep::new(&mut model).values(&[&obs]).unwrap_err();
            assert_eq!(err, PlanError::Search(Error::NonFinitePrior));
            let cause = match k {
                0 => ScoreError::Evaluation(ValueError::Source("network")),
                1 => ScoreError::Evaluation(ValueError::Count {
                    expected: if scope == PriorScope::Root { 1 } else { 2 },
                    received: 0,
                }),
                2 | 3 => ScoreError::Misaligned { row: 0 },
                _ => ScoreError::Evaluation(ValueError::Target(crate::root::Error::NonFinite)),
            };
            assert_eq!(model.last_error(), Some(&cause));
            assert!(!cause.to_string().is_empty());
        }
        mode.set(5);
        assert!(OneStep::new(&mut model).values(&[&obs]).is_ok());
        assert!(model.last_error().is_none());
    }
}

type U = GeneralSum<2>;
type Node = Prediction<i32, usize, U>;
fn node(handle: i32) -> Node {
    Prediction::Decision {
        value: GeneralSum([10., 20.]),
        handle,
        player: 1,
        actions: vec![2, 1, 0],
        priors: vec![2., 1., 1.],
    }
}

struct Batch(usize);
impl Model<i32, usize> for Batch {
    type Handle = i32;
    type Utility = U;
    fn initial(&mut self, inputs: &[&Obs], out: &mut Vec<Node>) {
        out.extend(
            inputs
                .iter()
                .filter(|o| o.state >= 0)
                .map(|obs| node(obs.state)),
        );
    }
    fn release(&mut self, _: i32) {
        self.0 += 1;
    }
    fn incomplete_batch(&self) -> PlanError {
        PlanError::Model
    }
}

impl Evaluator<i32, usize, U> for Batch {
    fn evaluate(&mut self, batch: &[&Input<i32, usize>], out: &mut Vec<Transition<i32, usize, U>>) {
        out.extend(batch.iter().map(|x| Transition {
            reward: GeneralSum([1., 2.]),
            discount: 0.5,
            child: match x.action {
                0 => Prediction::Terminal(GeneralSum([4., 5.])),
                1 => Prediction::Chance {
                    handle: 9,
                    value: GeneralSum([2., 3.]),
                    outcomes: vec![(2, 1.)],
                },
                _ => node(6),
            },
        }));
    }
}

#[test]
fn compact_only_the_live_decisions_and_exclude_hidden_high_scores() {
    use std::cell::RefCell;
    let seen = RefCell::new(Vec::new());
    let score = |batch: &[&Obs]| {
        seen.borrow_mut()
            .push(batch.iter().map(|o| o.state).collect::<Vec<_>>());
        Ok::<_, ()>(
            batch
                .iter()
                .map(|obs| Scores {
                    player: 1,
                    values: obs
                        .actions
                        .iter()
                        .map(|&a| {
                            (
                                a,
                                GeneralSum(match a {
                                    0 => [7., 1.],
                                    1 => [-10., 1000.],
                                    _ => [3., 5.],
                                }),
                            )
                        })
                        .collect(),
                })
                .collect::<Vec<_>>(),
        )
    };
    let mut guided = Scored::new(
        Batch(0),
        ValuePolicy::new(score, Rule::GREEDY),
        ScoreUse::Both,
    );
    let partial = Discrete::new(0, [0, 2]);
    let complete = Discrete::new(1, [0, 1, 2]);
    let mut roots = Vec::new();
    guided.initial(&[&partial, &complete], &mut roots);
    assert_eq!(roots[0].value(), GeneralSum([3., 5.]));
    assert_eq!(roots[1].value(), GeneralSum([-10., 1000.]));
    assert!(matches!(&roots[0],Prediction::Decision{priors,..} if priors == &[1.,0.,0.]));
    seen.borrow_mut().clear();
    let values = OneStep::new(&mut guided)
        .values(&[&partial, &complete])
        .unwrap();
    assert_eq!(*seen.borrow(), [vec![0, 1], vec![6, 6]]);
    assert_eq!(values[0].values[0], (0, GeneralSum([3., 4.5])));
    assert_eq!(values[1].values[1], (1, GeneralSum([2., 3.5])));
    assert_eq!(values[1].values[2], (2, GeneralSum([-4., 502.])));
    assert_eq!(guided.inner.0, 5);
    let bad = Discrete::new(-1, [0]);
    assert_eq!(
        OneStep::new(&mut guided).values(&[&bad]),
        Err(PlanError::Model)
    );
    let mut planner = Planner::new(guided, 8);
    planner.spec.noise = Noise::Zero;
    let before = planner.evaluator.inner.0;
    let choice = planner.recurrent().act(&partial, &mut Rng::new(8)).unwrap();
    assert_eq!(choice.action, 2);
    assert!(planner.evaluator.inner.0 > before);
    assert!(choice.info.policy.iter().all(|(a, _)| *a != 1));
}

#[test]
fn equal_length_bad_masks_never_reach_either_scorer() {
    use crate::rl::{control::Boltzmann, planning::Guided};
    use std::cell::Cell;
    let calls = Cell::new(0);
    let score = |_: &[&Obs]| {
        calls.set(calls.get() + 1);
        Err::<Vec<Scores<usize, U>>, _>("hidden move")
    };
    let mut batch = Scored::new(
        Batch(0),
        ValuePolicy::new(score, Rule::GREEDY),
        ScoreUse::Both,
    );
    let mut point = Guided::new(Batch(0), Boltzmann::new(1.).unwrap(), |_, _, _| {
        calls.set(calls.get() + 1);
        f64::NAN
    });
    for mask in [[0, 2, 2], [0, 2, 3]] {
        let obs = Discrete::new(0, mask);
        for err in [
            OneStep::new(&mut batch).values(&[&obs]),
            OneStep::new(&mut point).values(&[&obs]),
        ] {
            assert_eq!(err, Err(PlanError::Search(Error::InvalidActions)));
        }
    }
    assert_eq!(calls.get(), 0);
    assert_eq!((batch.inner.0, point.inner.0), (2, 2));
    assert!(batch.last_error().is_none());
}

#[test]
fn hidden_logits_cannot_flatten_visible_priors() {
    use crate::rl::{control::Boltzmann, planning::Guided};
    let mut guided = Guided::new(Batch(0), Boltzmann::new(1.).unwrap(), |_, _, a| match a {
        0 => 0.,
        1 => 1000.,
        _ => 3f64.ln(),
    });
    let mut out = vec![];
    let partial = Discrete::new(0, [0, 2]);
    let complete = Discrete::new(1, [2, 0, 1]);
    guided.initial(&[&partial, &complete], &mut out);
    assert!(matches!(&out[0],Prediction::Decision{priors,..} if priors == &[0.75, 0., 0.25]));
    assert!(matches!(&out[1],Prediction::Decision{priors,..} if priors[1] == 1. && priors[0] > 0.));
}

#[test]
fn actor_and_critic_may_fill_only_the_requested_fields() {
    let partial = Discrete::new(0, [0, 2]);
    let complete = Discrete::new(1, [0, 1, 2]);
    for fields in [ScoreUse::Prior, ScoreUse::Value, ScoreUse::Both] {
        let predict = |leaves: &mut [Leaf<'_, i32, usize, U>]| {
            assert_eq!(leaves.len(), 2);
            assert_eq!(leaves[0].observation.actions, [2, 0]);
            assert_eq!(leaves[1].observation.actions, [2, 1, 0]);
            for leaf in leaves {
                assert_eq!(leaf.player, 1);
                assert!(leaf.value.is_none());
                assert!(leaf.priors.iter().all(|p| p.is_nan()));
                if fields != ScoreUse::Value {
                    for (p, &a) in leaf.priors.iter_mut().zip(&leaf.observation.actions) {
                        *p = a as f64;
                    }
                }
                if fields != ScoreUse::Prior {
                    leaf.value = Some(GeneralSum([f64::from(leaf.observation.state), 7.]));
                }
            }
            Ok::<_, ()>(())
        };
        let mut model = Scored::new(Batch(0), predict, fields);
        let mut out = Vec::new();
        model.initial(&[&partial, &complete], &mut out);
        assert!(model.last_error().is_none());
        for (i, node) in out.iter().enumerate() {
            let Prediction::Decision { priors, value, .. } = node else {
                panic!()
            };
            let expected = if fields == ScoreUse::Value {
                [2., 1., 1.]
            } else {
                [2., i as f32, 0.]
            };
            assert_eq!(priors, &expected);
            assert_eq!(
                *value,
                if fields == ScoreUse::Prior {
                    GeneralSum([10., 20.])
                } else {
                    GeneralSum([i as f64, 7.])
                }
            );
        }
    }
}

#[test]
fn reject_incomplete_invalid_and_reordered_leaf_batches_before_applying_predictions() {
    let inputs = [Discrete::new(0, [0, 2]), Discrete::new(1, [0, 2])];
    for mode in 0..10 {
        let predict = |leaves: &mut [Leaf<'_, i32, usize, U>]| {
            for leaf in &mut *leaves {
                leaf.priors.fill(1.);
                leaf.value = Some(GeneralSum([3., 4.]));
            }
            match mode {
                0 => leaves[1].value = None,
                1 => leaves[1].value = Some(GeneralSum([1., f64::NAN])),
                2 => leaves[1].priors[0] = -1.,
                3 => leaves[1].priors[1] = f64::INFINITY,
                4 => leaves[1].priors.fill(f64::NAN),
                5 => leaves[1].priors.fill(f64::NEG_INFINITY),
                6 => leaves[1].priors.fill(0.),
                7 => leaves[1].player = 0,
                8 => leaves.swap(0, 1),
                _ => return Err("model"),
            }
            Ok(())
        };
        let mut model = Scored::new(Batch(0), predict, ScoreUse::Both);
        assert_eq!(
            OneStep::new(&mut model).values(&[&inputs[0], &inputs[1]]),
            Err(PlanError::Search(Error::NonFinitePrior))
        );
        let error = match mode {
            7 => ScoreError::Misaligned { row: 1 },
            8 => ScoreError::Misaligned { row: 0 },
            9 => ScoreError::Evaluation("model"),
            _ => ScoreError::Invalid { row: 1 },
        };
        assert_eq!(model.last_error(), Some(&error));
        assert!(!error.to_string().is_empty());
        assert_eq!(model.inner.0, 2);
    }
}

#[test]
fn identical_prior_labels_for_action_scores_and_live_leaves() {
    use crate::rl::control::ActionPrior;
    use crate::root::{PriorUpdate, PriorValue};
    let mut q = QTable::default();
    q.set(0, 1, 1.).unwrap();
    let mut critic = QTable::default();
    critic.set(0, 0, 4.).unwrap();
    critic.set(0, 1, 4.).unwrap();
    let update = PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft);
    let rule = ActionPrior::new(update, |_: &Obs, a: &usize| if *a == 0 { 3. } else { 1. });
    let obs = Discrete::new(0, [1, 0]);
    let mut actor = ValuePolicy::new(&q, rule);
    let mut double = actor.with_critic(&critic);
    let raw = actor.targets(&[&obs]).unwrap().remove(0);
    let priced = double.targets(&[&obs]).unwrap().remove(0);
    assert_eq!(raw.policy, priced.policy);
    let mut scratch = Vec::new();
    let leaves = evaluate(
        &mut actor,
        [(&obs, 0)].into_iter(),
        ScoreUse::Both,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(leaves[0].value, raw.value);
    assert_eq!(leaves[0].priors, [raw.policy[0].1, raw.policy[1].1]);
    let leaves = evaluate(
        &mut double,
        [(&obs, 0)].into_iter(),
        ScoreUse::Both,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(leaves[0].value, priced.value);
    assert_eq!(leaves[0].priors, [raw.policy[0].1, raw.policy[1].1]);
}

#[test]
fn double_leaves_match_depth_one_labels_and_charges_across_mixed_widths() {
    use crate::root::{PriorUpdate, PriorValue};
    let mut selector = QTable::default();
    selector.set(1, 2, 4.).unwrap();
    let mut critic = QTable::default();
    critic.set(1, 1, 6.).unwrap();
    let a = Obs::new(0, [1]);
    let b = Obs::new(1, [2, 1, 0]);
    let c = Obs::new(2, [0, 1]);
    let obs = [&a, &b, &c];
    let update = PriorUpdate::new(1.).with_value(PriorValue::Soft);
    let mut policy = ValuePolicy::new(&selector, update).with_critic(&critic);
    let expected = policy.targets_with_costs(&obs).unwrap();
    let mut scratch = Vec::new();
    let rows = evaluate_batch(
        &mut policy,
        obs.into_iter().map(|o| (o, 0)),
        ScoreUse::Both,
        &mut scratch,
        true,
    )
    .unwrap();
    let (leaves, costs) = rows.into_parts();
    assert!(
        costs
            .iter()
            .copied()
            .map(PolicyCost::is_zero)
            .eq([true, false, true])
    );
    for ((leaf, cost), (label, price)) in leaves.into_iter().zip(costs).zip(expected.into_rows()) {
        assert_eq!(leaf.value, label.value);
        assert!(
            leaf.priors
                .iter()
                .copied()
                .eq(label.policy.into_iter().map(|(_, p)| p))
        );
        assert_eq!(cost, price);
    }
}

#[test]
fn a_late_critic_error_precedes_every_leaf_prior() {
    use crate::rl::control::ActionPrior;
    let selector = QTable::<i32, usize>::default();
    let critic = |_: &[&Obs]| {
        Ok::<_, ()>(vec![
            Label {
                player: 0,
                values: vec![(0, 1.)],
            },
            Label {
                player: 0,
                values: vec![(0, f64::NAN)],
            },
        ])
    };
    let rule = ActionPrior::new(
        crate::root::PriorUpdate::new(1.),
        |_: &Obs, _: &usize| -> f64 {
            panic!("prior requested before validating both critic rows")
        },
    );
    let mut policy = ValuePolicy::new(&selector, rule).with_critic(critic);
    let obs = Obs::new(0, [0]);
    let mut scratch = Vec::new();
    let result = evaluate(
        &mut policy,
        [(&obs, 0); 2].into_iter(),
        ScoreUse::Both,
        &mut scratch,
    );
    assert_eq!(
        result.err(),
        Some(ScoreError::Evaluation(DoubleError::Critic(
            ValueError::Target(crate::root::Error::NonFinite),
        )))
    );
}
