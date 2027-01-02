//! Tests of learned dynamics, request lifetimes, and reuse. The references are a rules engine and an empirical transition model.

mod _batches;
mod _chance;
mod _drivers;
mod _explain;
mod _freeze;
mod _means;
mod _overflow;
mod _priors;
mod _rounds;

use super::*;
use crate::_testing::dice::Dice;
use crate::_testing::{Tree, Uniform, legal};
use crate::game::{Game, GeneralSum, ZeroSum};
use crate::search::{
    Interior, Noise, RootPolicy, Spill, Statistics, Status, StopReason, Transform,
};

type Score = GeneralSum<1>;

fn score(value: f64) -> Score {
    GeneralSum([value])
}

fn root() -> Prediction<u32, u8, Score> {
    Prediction::Decision {
        handle: 100,
        player: 0,
        value: score(0.0),
        actions: vec![0, 1],
        priors: vec![1.0, 1.0],
    }
}

fn dice_prediction(state: Dice) -> Prediction<Dice, u8, ZeroSum> {
    let mut outcomes = Vec::new();
    if let Some(value) = state.outcome() {
        Prediction::Terminal(value)
    } else if state.chance_outcomes(&mut outcomes) {
        Prediction::Chance {
            handle: state,
            value: ZeroSum(0.0),
            outcomes,
        }
    } else {
        let actions = legal(&state);
        Prediction::Decision {
            handle: state,
            player: state.to_move(),
            value: ZeroSum(0.0),
            priors: vec![1.0; actions.len()],
            actions,
        }
    }
}

fn dice_transition(input: Input<Dice, u8>) -> Transition<Dice, u8, ZeroSum> {
    let mut state = input.parent;
    assert!(legal(&state).contains(&input.action));
    state.play(input.action);
    Transition {
        reward: ZeroSum(0.0),
        discount: 1.0,
        child: dice_prediction(state),
    }
}

#[derive(Default)]
struct DiceModel {
    widest: usize,
}

impl Evaluator<Dice, u8, ZeroSum> for DiceModel {
    fn evaluate(
        &mut self,
        batch: &[&Input<Dice, u8>],
        out: &mut Vec<Transition<Dice, u8, ZeroSum>>,
    ) {
        assert!(out.is_empty());
        self.widest = self.widest.max(batch.len());
        out.extend(batch.iter().map(|&&input| dice_transition(input)));
    }
}

#[test]
fn invalid_predictions_neither_spend_a_visit_nor_install_a_handle() {
    let mut search = ModelSearch::new(&root(), Config::default()).unwrap();
    search.begin(deterministic(32)).unwrap();
    let mut requests = Vec::new();
    search.step(2, &mut requests);
    let token = requests[0].token;
    let before = search.outcome().actions();
    let decision = |player, actions, priors| Prediction::Decision {
        handle: 500,
        player,
        actions,
        priors,
        value: score(0.5),
    };
    let chance = |outcomes| Prediction::Chance {
        handle: 500,
        outcomes,
        value: score(0.5),
    };
    let response = |child| Transition {
        reward: score(0.2),
        discount: 0.5,
        child,
    };
    for (child, error) in [
        (decision(1, vec![0], vec![1.0]), Error::InvalidPlayer),
        (decision(0, vec![], vec![]), Error::PriorCount),
        (decision(0, vec![0], vec![]), Error::PriorCount),
        (decision(0, vec![0], vec![f32::NAN]), Error::NonFinitePrior),
        (
            decision(0, vec![1, 1], vec![1.0, 2.0]),
            Error::DuplicateAction,
        ),
        (chance(vec![]), Error::InvalidProbability),
        (chance(vec![(0, 0.0)]), Error::InvalidProbability),
        (chance(vec![(0, 1.0), (1, -1.0)]), Error::InvalidProbability),
        (chance(vec![(0, f64::INFINITY)]), Error::InvalidProbability),
        (chance(vec![(0, 0.5), (0, 0.5)]), Error::DuplicateAction),
        (Prediction::Terminal(score(f64::NAN)), Error::NonFiniteValue),
    ] {
        assert_eq!(
            ModelSearch::new(&child, Config::default()).unwrap_err(),
            error
        );
        assert_eq!(search.resolve(token, &response(child)), Err(error));
    }
    let mut transition = response(Prediction::Terminal(score(1.0)));
    for discount in [-0.1, 1.1, f64::NAN] {
        transition.discount = discount;
        assert_eq!(
            search.resolve(token, &transition),
            Err(Error::InvalidDiscount)
        );
    }
    transition.discount = 0.5;
    transition.reward = score(f64::INFINITY);
    assert_eq!(
        search.resolve(token, &transition),
        Err(Error::NonFiniteValue)
    );
    assert_eq!(search.outcome().actions(), before);
    assert_eq!(search.in_flight(), 2);
    transition.reward = score(0.2);
    search.resolve(token, &transition).unwrap();
    search.cancel();
    assert_eq!(search.outcome().actions()[0].value, Some(score(0.7)));
    assert_eq!(search.into_handles(), vec![100]);
}

fn deterministic(budget: u32) -> Spec<u8> {
    Spec {
        noise: Noise::Zero,
        ..Spec::halving(budget)
    }
}

/// The stochastic action costs 0.1 and discounts its payoff by half. The model learns its distribution and mean rewards from observed (outcome, reward) pairs.
struct Empirical {
    counts: [u32; 2],
    means: [f64; 2],
}

impl Empirical {
    fn fit(samples: &[(u8, f64)]) -> Self {
        let mut model = Self {
            counts: [0; 2],
            means: [0.0; 2],
        };
        for &(outcome, reward) in samples {
            let i = usize::from(outcome);
            model.counts[i] += 1;
            model.means[i] += (reward - model.means[i]) / f64::from(model.counts[i]);
        }
        model
    }

    fn predict(&self, input: Input<u32, u8>) -> Transition<u32, u8, Score> {
        let (reward, discount, child) = match (input.parent, input.action) {
            (100, 0) => (0.4, 0.0, Prediction::Terminal(score(10.0))),
            (100, 1) => (
                -0.1,
                0.5,
                Prediction::Chance {
                    handle: 101,
                    value: score(0.1),
                    outcomes: (0..2)
                        .map(|a| (a, f64::from(self.counts[usize::from(a)])))
                        .collect(),
                },
            ),
            (101, a) => (
                self.means[usize::from(a)],
                1.0,
                Prediction::Terminal(score(0.0)),
            ),
            _ => panic!("unexpected input {input:?}"),
        };
        Transition {
            reward: score(reward),
            discount,
            child,
        }
    }
}

fn run_model(s: &mut ModelSearch<u32, u8, Score>, model: &Empirical, k: u32) -> usize {
    let mut inputs = Vec::new();
    for _ in 0..500 {
        let mut requests = Vec::new();
        let step = s.step(k, &mut requests);
        assert!(step.placed <= k);
        for r in requests.iter().rev() {
            assert!(!inputs.contains(&r.state), "duplicate request");
            inputs.push(r.state);
            s.resolve(r.token, &model.predict(r.state)).unwrap();
        }
        if matches!(step.status, Status::Finished(_)) {
            assert!(s.drained());
            return inputs.len();
        }
    }
    panic!("search did not finish")
}

#[test]
fn learned_distributions_rewards_and_discounts_determine_the_move() {
    for (data, expectation, action) in [
        ([(0, 0.0), (1, 1.0), (1, 2.0), (1, 3.0)], 1.5, 1),
        ([(0, 0.0), (0, 0.0), (0, 0.0), (1, 2.0)], 0.5, 0),
    ] {
        let model = Empirical::fit(&data);
        for k in [1, 8] {
            for spill in [Spill::Root, Spill::Lateral] {
                let config = Config {
                    variance: true,
                    spill,
                    ..Config::default()
                };
                let mut s = ModelSearch::new(&root(), config).unwrap();
                let mut initial_policy = None;
                for expected_calls in [4, 0] {
                    s.begin(deterministic(64)).unwrap();
                    assert_eq!(run_model(&mut s, &model, k), expected_calls);
                    let result = s.outcome();
                    assert_eq!(result.stop_reason(), Some(StopReason::Budget));
                    assert_eq!(result.played_action(), Some(action));
                    assert_eq!(result.bounds(), None);
                    assert_eq!(result.proof(), None);
                    let policy = result.improved_policy();
                    assert_eq!(
                        initial_policy.get_or_insert_with(|| policy.clone()),
                        &policy
                    );
                    let stats = result.actions();
                    assert_eq!((stats[0].visits, stats[1].visits), (32, 32));
                    let afterstate = (0.1 + 31.0 * expectation) / 32.0;
                    let expected = -0.1 + 0.5 * afterstate;
                    assert!((stats[0].value.unwrap().0[0] - 0.4).abs() < 1e-12);
                    assert!((stats[1].value.unwrap().0[0] - expected).abs() < 1e-12);
                    assert!((result.value().0[0] - 32.0 * (0.4 + expected) / 65.0).abs() < 1e-12);
                    assert!(result.spread(0).unwrap().luck > 0.0);
                    assert!(result.spread(1).is_none());
                }
                s.advance(1).unwrap();
                assert_eq!(s.root_handle(), Some(&101));
                assert_eq!(s.take_released(), vec![100]);
                assert!(s.take_released().is_empty());
                assert_eq!(s.outcome().played_action(), None);
                assert_eq!(s.outcome().evaluation(), Some(score(0.1)));
                assert_eq!(s.outcome().policy_value(), Some(score(expectation)));
                s.begin(Spec {
                    statistics: Statistics::Extend,
                    ..deterministic(40)
                })
                .unwrap();
                assert_eq!(run_model(&mut s, &model, k), 0);
                assert_eq!(
                    s.outcome()
                        .actions()
                        .iter()
                        .map(|a| a.new_visits)
                        .sum::<u32>(),
                    9
                );
                s.advance(0).unwrap();
                assert_eq!(s.root_handle(), None);
                assert_eq!(s.into_handles(), vec![101]);
            }
        }
    }
}

#[test]
fn advancing_to_a_missing_prediction_keeps_the_parent_until_resolution() {
    let model = Empirical::fit(&[(0, 0.0), (1, 1.0)]);
    for action in [0, 1] {
        let mut s = ModelSearch::new(&root(), Config::default()).unwrap();
        assert_eq!(s.advance(2), Err(Error::UnknownAction));
        s.advance(action).unwrap();
        assert_eq!(s.root_handle(), None);
        assert!(s.take_released().is_empty());
        s.begin(deterministic(8)).unwrap();
        let mut batch = Vec::new();
        assert_eq!(s.step(4, &mut batch).placed, 0);
        assert_eq!(s.step(4, &mut batch).status, Status::Waiting);
        assert_eq!(batch.len(), 1);
        assert_eq!(
            batch[0].state,
            Input {
                parent: 100,
                action
            }
        );
        assert_eq!(s.advance(0), Err(Error::NotDrained));
        assert_eq!(s.begin(deterministic(1)), Err(Error::NotDrained));
        s.cancel();
        assert!(s.drained());
        assert!(s.take_released().is_empty());
        s.step(1, &mut batch);
        assert_eq!(batch[0].state, batch[1].state);
        let transition = model.predict(batch[0].state);
        s.release_scratch();
        assert_eq!(s.requests.capacity(), 0);
        assert_eq!(s.pending_requests(), 1);
        assert_eq!(
            s.resolve(batch[0].token, &transition),
            Err(Error::StaleToken)
        );
        s.resolve(batch[1].token, &transition).unwrap();
        assert_eq!(
            s.resolve(batch[1].token, &transition),
            Err(Error::UnknownToken)
        );
        s.release_scratch();
        assert_eq!(s.take_released(), vec![100]);
        if action == 0 {
            assert_eq!(s.outcome().value(), score(10.0));
            assert_eq!(s.outcome().evaluation(), None);
            assert_eq!(s.outcome().policy_value(), Some(score(10.0)));
            assert_eq!(s.outcome().stop_reason(), Some(StopReason::TerminalRoot));
            assert!(s.into_handles().is_empty());
        } else {
            assert_eq!(s.outcome().value(), score(0.1));
            assert_eq!(s.outcome().policy_value(), Some(score(0.1)));
            assert_eq!(s.root_handle(), Some(&101));
            assert_eq!(s.into_handles(), vec![101]);
        }
    }
}

#[test]
fn ordered_checks_preserve_predictions_and_report_the_same_errors() {
    for slots in [[0, 1, 2], [2, 0, 1], [2, 0, 2]] {
        let decision = Prediction::Decision {
            handle: 7,
            player: 0,
            value: 1.,
            actions: slots.to_vec(),
            priors: vec![1.; 3],
        };
        let chance = Prediction::Chance {
            handle: 7,
            value: 1.,
            outcomes: slots.map(|a| (a, 0.5)).to_vec(),
        };
        for child in [decision, chance, Prediction::Terminal(2.)] {
            let snapshot = child.clone();
            assert_eq!(child.check_ordered(), child.check());
            assert_eq!(child, snapshot);
            for discount in [1., -1.] {
                let reply = Transition {
                    reward: 2.,
                    discount,
                    child: child.clone(),
                };
                assert_eq!(reply.check_ordered(), reply.check());
            }
        }
    }
}

#[test]
fn revalue_uses_covered_chance_mass_and_preserves_the_horizon() {
    use crate::root::Rule;
    let model = Empirical::fit(&[(0, 0.), (1, 1.), (1, 2.), (1, 3.)]);
    for budget in [2, 4, 8, 64, 256] {
        let mut tree = ModelSearch::new(&root(), Config::default()).unwrap();
        tree.begin(deterministic(budget)).unwrap();
        run_model(&mut tree, &model, 1);
        let out = tree.outcome();
        let chance = out.root_node().edge(1).unwrap().child.unwrap();
        let covered: Vec<_> = chance.edges().filter(|e| e.visits > 0).collect();
        let mean = if covered.is_empty() {
            0.1
        } else {
            covered
                .iter()
                .map(|e| e.prior * model.means[e.action as usize])
                .sum::<f64>()
                / covered.iter().map(|e| e.prior).sum::<f64>()
        };
        if budget == 256 {
            assert_eq!(mean, 1.5)
        }
        for rule in [Rule::GREEDY, Rule::Visits, Rule::Boltzmann(3.)] {
            let actions = out.revalue(rule).unwrap();
            assert_eq!(actions[0].value, score(0.4));
            assert_eq!(actions[1].value, score(-0.1 + 0.5 * mean));
        }
    }
    let mut tree =
        ModelSearch::new_with_horizon(&root(), Config::default(), NonZeroU32::MIN).unwrap();
    tree.begin(deterministic(16)).unwrap();
    run_model(&mut tree, &model, 1);
    assert_eq!(
        tree.outcome().revalue(Rule::GREEDY).unwrap()[1].value,
        score(-0.05)
    );
}
