use super::*;
use crate::model::{self, Evaluator, ModelSearch};
use crate::rl::control::{EpsilonGreedy, QTable};
use crate::rl::planning::{ActionValues, Deterministic, Planner};
use crate::rl::{End, Step, reanalyze};
use crate::search::{Noise, Spec};
use crate::utility::GeneralSum;

mod borrowed;
mod targets;

#[test]
fn a_bandit_full_coverage_and_greedy_lookup_agree_on_the_best_live_action() {
    let mut table = QTable::default();
    table.set(0, 1, -1.).unwrap();
    table.set(0, 9, 3.).unwrap();
    table.set(0, 5, 100.).unwrap();
    let obs = Discrete::new(0, [1, 9]);
    let mut model = ActionValues::new(|s: &i32, a| table.value(s, &a));
    let mut lookahead = OneStep::new(&mut model);
    let result = lookahead.act(&obs, &mut Rng::new(4)).unwrap();
    assert_eq!(result.info.values, [(1, -1.), (9, 3.)]);
    assert_eq!(result.action, 9);
    assert_eq!(table.greedy_value(&obs), Some(3.));
    assert!(lookahead.values::<i32, i32>(&[]).unwrap().is_empty());
    assert_eq!(
        lookahead.values(&[&Discrete::new(0, [])]),
        Err(PlanError::NoAction)
    );
    assert_eq!(
        lookahead.values(&[&Discrete::new(0, [9, 9])]),
        Err(PlanError::Search(Error::DuplicateAction))
    );
    let mut planner = Planner::new(model, 2);
    planner.spec.noise = Noise::Zero;
    assert_eq!(
        planner
            .recurrent()
            .act(&obs, &mut Rng::new(3))
            .unwrap()
            .action,
        result.action
    );
}

#[test]
fn expected_sarsa_and_q_learning_match_a_first_visit_including_time_limits() {
    let mut table = QTable::default();
    table.set(1, 4, 8.).unwrap();
    table.set(1, 8, 0.).unwrap();
    table.set(1, 9, 12.).unwrap();
    let obs = Discrete::new(0, [1, 2]);
    let child = Discrete::new(1, [8, 4]);
    assert!(
        table
            .expected_value(&Discrete::new(1, [4, 4]), EpsilonGreedy::GREEDY)
            .is_err()
    );
    for behavior in [
        EpsilonGreedy::GREEDY,
        EpsilonGreedy::new(0.25).unwrap(),
        EpsilonGreedy::UNIFORM,
    ] {
        let step = |_: &i32, action| {
            Ok::<_, ()>(if action == 1 {
                Step {
                    observation: child.clone(),
                    reward: 2.,
                    end: End::Truncated,
                    discount: 0.25,
                }
            } else {
                Step::terminal(Discrete::new(2, []), 2.625)
            })
        };
        let mut model =
            Deterministic::new(0.5, step, |s| table.expected_value(s, behavior).unwrap()).unwrap();
        let lookahead = OneStep::new(&mut model).values(&[&obs]).unwrap().remove(0);
        let steps = obs
            .actions
            .iter()
            .map(|&a| step(&0, a).unwrap())
            .collect::<Vec<_>>();
        let independent = crate::rl::returns::bootstrap_returns(
            &steps,
            &mut table.policy(behavior),
            0.5,
            9,
            None,
        )
        .unwrap();
        assert!(
            independent
                .iter()
                .copied()
                .eq(lookahead.values.iter().map(|&(_, q)| q))
        );
        let mut roots = Vec::new();
        model.initial(&[&obs], &mut roots);
        let mut tree = ModelSearch::new(&roots[0], Default::default()).unwrap();
        let mut spec = Spec::halving(2);
        spec.noise = Noise::Zero;
        tree.begin(spec).unwrap();
        model::single(&mut tree, &mut model, 1, || false).unwrap();
        for &(action, q) in &lookahead.values {
            let row = crate::rl::Transition {
                observation: obs.clone(),
                action,
                info: (),
                next: step(&0, action).unwrap(),
            };
            let mut copy = table.clone();
            let update = if behavior == EpsilonGreedy::GREEDY {
                copy.q_learning(&row, 1., 0.5)
            } else {
                copy.expected_sarsa(&row, 1., 0.5, behavior)
            }
            .unwrap();
            assert_eq!(update.target, q);
            assert_eq!(update.after, q);
            let edge = tree.outcome().root_node().edge(action).unwrap();
            assert_eq!((edge.visits, edge.value()), (1, Some(q)));
        }
        assert_eq!(tree.outcome().played_action(), lookahead.greedy());
        use crate::root::Rule;
        for rule in [
            Rule::Visits,
            Rule::Boltzmann(0.2),
            Rule::Elite(1),
            Rule::EpsilonGreedy(behavior.epsilon()),
        ] {
            assert_eq!(
                tree.outcome().targets_with(rule),
                lookahead.targets_with(rule)
            );
        }
    }
}

struct Vector;
type Pair = GeneralSum<2>;

impl Model<(), u8> for Vector {
    type Handle = ();
    type Utility = Pair;
    fn initial(
        &mut self,
        observations: &[&Discrete<(), u8>],
        out: &mut Vec<Prediction<(), u8, Pair>>,
    ) {
        out.extend(observations.iter().map(|_| Prediction::Decision {
            handle: (),
            player: 1,
            value: Pair::zero(),
            actions: vec![3, 2, 1],
            priors: vec![10., 1., 0.],
        }));
    }
}

impl Evaluator<(), u8, Pair> for Vector {
    fn evaluate(&mut self, batch: &[&Input<(), u8>], out: &mut Vec<Transition<(), u8, Pair>>) {
        out.extend(batch.iter().map(|input| {
            let a = f64::from(input.action);
            Transition {
                reward: GeneralSum([a, 0.]),
                discount: 0.5,
                child: Prediction::Terminal(GeneralSum([0., -a])),
            }
        }));
    }
}

#[test]
fn batched_greedy_uses_the_acting_player_and_observation_order() {
    let mut vector = Vector;
    let mut policy = OneStep::new(&mut vector).with_batch_limit(2);
    let a = Discrete::new((), [2, 3]);
    let b = Discrete::new((), [3, 1, 2]);
    let result = reanalyze(&mut policy, [(1, &a), (2, &b)]).unwrap();
    assert_eq!(result[0].action, 2);
    assert_eq!(result[1].action, 1);
    assert_eq!(result[0].info.values[0].1, GeneralSum([2., -1.]));
    assert_eq!(result[1].info.values[0].0, 3);
    for bad in [vec![1, 1], vec![4]] {
        assert_eq!(
            policy.values(&[&Discrete::new((), bad)]),
            Err(PlanError::Search(Error::InvalidActions))
        );
    }
    let mut ties = ActionValues::new(|_: &(), _: u8| 2.);
    assert_eq!(
        OneStep::new(&mut ties).values(&[&b]).unwrap()[0].greedy(),
        Some(3)
    );
}

#[test]
fn boltzmann_checks_every_payoff_and_keeps_the_search_prior_floor() {
    use crate::rl::control::Boltzmann;
    use crate::root::{self, Rule};
    let rule = Boltzmann::new(0.5).unwrap();
    let mut scores = OneStepValues {
        player: 1,
        values: vec![(3, GeneralSum([7., -1.])), (1, GeneralSum([0., 2.]))],
    };
    for player in [0, 1] {
        scores.player = player;
        let labels = scores.targets_with(Rule::Boltzmann(0.5)).unwrap();
        let expected = labels.policy.iter().map(|&(_, p)| p).collect::<Vec<_>>();
        assert_eq!(scores.probabilities(rule).unwrap(), expected);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = scores.clone();
            let GeneralSum(payoffs) = &mut bad.values[1].1;
            payoffs[usize::from(1 - player)] = invalid;
            assert_eq!(bad.greedy(), None);
            assert_eq!(
                bad.targets_with(Rule::Boltzmann(0.5)),
                Err(root::Error::NonFinite)
            );
            assert_eq!(bad.probabilities(rule), Err(PlanError::InvalidPolicy));
        }
    }

    struct Label;
    let scores = OneStepValues {
        player: 1,
        values: vec![
            (Label, GeneralSum([0., 1.])),
            (Label, GeneralSum([1., -1e6])),
        ],
    };
    let mut expected = [1., -1e6];
    rule.normalize(&mut expected).unwrap();
    assert_eq!(scores.probabilities(rule).unwrap(), expected);
    assert!(expected[1] as f32 > 0.);
}

#[test]
fn explicit_labels_can_choose_a_valued_zero_prior_action() {
    use crate::rl::planning::{Play, Target};
    use crate::root::{PriorUpdate, Rule};
    use crate::search::{Interior, RootPolicy};
    let obs = Discrete::new((), [3, 1]);
    let mut planner = Planner::new(Vector, 2);
    planner.spec.root = RootPolicy::Interior;
    planner.config.interior = Interior::Uct { c: 0. };
    let oracle = planner.one_step().values(&[&obs]).unwrap().remove(0);
    for play in [Play::Mode, Play::Improved] {
        planner.play = play;
        planner.target = Rule::Argmax.into();
        let chosen = planner.recurrent().act(&obs, &mut Rng::new(7)).unwrap();
        assert_eq!(chosen.action, 1);
        assert_eq!(chosen.info, oracle.targets_with(Rule::Argmax).unwrap());
        planner.target = Target::Prior(PriorUpdate::new(1.));
        let prior = planner.recurrent().act(&obs, &mut Rng::new(7)).unwrap();
        assert_eq!(prior.action, 3);
        assert_eq!(prior.info.policy, [(3, 1.), (1, 0.)]);
        assert_eq!(prior.info.value, Some(GeneralSum([3., -1.5])));
    }
}

#[test]
fn finite_inputs_can_overflow_a_backup() {
    let mut model = Deterministic::new(
        1.,
        |_: &(), _| Ok::<_, ()>(Step::new(Discrete::new((), [1]), f64::MAX)),
        |_| f64::MAX,
    )
    .unwrap();
    assert_eq!(
        OneStep::new(&mut model).values(&[&Discrete::new((), [1])]),
        Err(PlanError::Search(Error::NonFiniteValue))
    );
}

#[test]
fn replay_uses_the_same_branch_as_play_and_preserves_the_stream() {
    use crate::rl::{ActionEvaluator, ActionQuery, control::ValuePolicy};
    use crate::root::Rule;
    let obs = Discrete::new((), [3, 1, 2]);
    let inputs = [Some(&3), None, Some(&1), Some(&2)].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 7,
    });
    let mut vector = Vector;
    let mut policy = OneStep::new(&mut vector).with_batch_limit(2);
    let mut rng = Rng::new(42);
    let mut original = rng.clone();
    let action = policy.act(&obs, &mut rng).unwrap().action;
    assert_eq!(rng.next_u64(), original.next_u64());
    let direct = policy.evaluate_actions(&inputs).unwrap();
    let mut shared = ValuePolicy::new(policy, Rule::Argmax);
    assert_eq!(shared.evaluate_actions(&inputs).unwrap(), direct);
    for (query, v) in inputs.iter().zip(&direct) {
        assert_eq!(v.value, GeneralSum([1., -0.5]));
        if let Some(&a) = query.action {
            assert_eq!(v.probability, f64::from(a == action));
        }
    }
    let mut ties = ActionValues::new(|_: &(), _: u8| 1.);
    let mut teacher = OneStep::new(&mut ties);
    let rows = teacher.evaluate_actions(&inputs).unwrap();
    assert_eq!(rows[0].probability, 1.);
    assert_eq!(rows[2].probability, 0.);
    let invalid = ActionQuery {
        observation: &obs,
        action: Some(&5),
        seed: 3,
    };
    assert_eq!(
        teacher.evaluate_actions(&[invalid]),
        Err(PlanError::Search(Error::InvalidActions))
    );
}

#[test]
fn batched_expansion_borrows_one_state_per_root_through_wrappers() {
    use crate::rl::control::Boltzmann;
    use crate::rl::planning::{Guided, InferenceCounts, LambdaModel, Measured, PotentialModel};
    use std::cell::Cell;

    struct Counted<'a>(&'a Cell<usize>);
    impl Clone for Counted<'_> {
        fn clone(&self) -> Self {
            self.0.set(self.0.get() + 1);
            Self(self.0)
        }
    }
    let copies = Cell::new(0);
    let a = Discrete::new(Counted(&copies), [2u8, 1, 7, 8, 3]);
    let b = Discrete::new(Counted(&copies), [9u8, 0]);
    let observations = [&a, &b, &a];
    let model = Deterministic::new(
        0.5,
        |_: &Counted<'_>, action: u8| {
            Ok::<_, ()>(Step::new(
                Discrete::new(Counted(&copies), [0, 1]),
                f64::from(action),
            ))
        },
        |_| 4.,
    )
    .unwrap();
    let guided = Guided::new(
        model,
        Boltzmann::new(0.5).unwrap(),
        |_: &Counted<'_>, _, a| f64::from(a),
    );
    let shaped = PotentialModel::new(guided, |_: &Counted<'_>| 0.);
    let mut model = Measured::new(LambdaModel::new(shaped, 0.25).unwrap());
    let mut direct = ActionValues::new(|_: &Counted<'_>, a: u8| 2. + f64::from(a));
    for limit in [1usize, 2, 5, 12, 32] {
        copies.set(0);
        let from_tree = OneStep::new(&mut model)
            .with_batch_limit(limit)
            .values(&observations)
            .unwrap();
        assert_eq!(copies.get(), observations.len());
        assert_eq!(
            model.take_counts(),
            InferenceCounts {
                initial_batches: observations.len().div_ceil(limit),
                initial_rows: observations.len(),
                recurrent_batches: 12usize.div_ceil(limit),
                recurrent_rows: 12,
            }
        );
        copies.set(0);
        let from_scores = OneStep::new(&mut direct)
            .with_batch_limit(limit)
            .values(&observations)
            .unwrap();
        assert_eq!(copies.get(), observations.len());
        assert_eq!(from_tree, from_scores);
        for (obs, row) in observations.into_iter().zip(from_tree) {
            assert!(
                row.values
                    .iter()
                    .copied()
                    .eq(obs.actions.iter().map(|&a| (a, 2. + f64::from(a))))
            );
        }
    }
}
