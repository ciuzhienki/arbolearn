mod collection;
mod indexed;
mod predictions;

use super::*;
use crate::{Mlp, default_device};
use arbolearn::driver::Evaluator;
use arbolearn::game::{Game, ZeroSum};
use arbolearn::rl::planning::{PlanError, Planner, SearchRow};
use arbolearn::rl::{Discrete, Policy, Step, Transition};
use arbolearn::rng::Rng;
use arbolearn::search::{Error as SearchError, TrainingTargets};
use burn::module::{Module, Param};
use burn::tensor::Tensor;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Turn {
    Decision,
    Chance,
    Terminal,
    BadInput,
    BadSlot,
    Collision,
    BadChance,
    BadPlayer,
    Restricted,
    First,
    Again,
}

impl Game for Turn {
    type Utility = ZeroSum;
    type Action = u8;
    fn to_move(&self) -> u8 {
        match self {
            Self::BadPlayer => 2,
            Self::First => 0,
            _ => 1,
        }
    }
    fn check_play(&self, a: u8) -> arbolearn::game::Step<ZeroSum> {
        if *self == Self::Restricted && a == 2 {
            arbolearn::game::Step::Illegal
        } else {
            arbolearn::game::Step::Legal
        }
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self {
            Self::Terminal => {}
            Self::Chance | Self::BadChance => out.extend([8, 9]),
            _ => out.extend([2, 1]),
        }
    }
    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if matches!(self, Self::Chance | Self::BadChance) {
            out.extend([
                (8, f64::MAX),
                (
                    9,
                    if *self == Self::BadChance {
                        -1.0
                    } else {
                        f64::MAX / 4.0
                    },
                ),
            ]);
            true
        } else {
            false
        }
    }
    fn play(&mut self, _: u8) {
        *self = if *self == Self::Again {
            Self::Decision
        } else {
            Self::Terminal
        };
    }
    fn outcome(&self) -> Option<Self::Utility> {
        (*self == Self::Terminal).then_some(ZeroSum(-1.0))
    }
}

#[derive(Clone, Copy)]
struct Code;

impl Encoding for Code {
    type State = Turn;
    fn features(&self, state: &Turn) -> Vec<f32> {
        assert_ne!(*state, Turn::Terminal, "no features for terminal states");
        vec![if *state == Turn::BadInput {
            f32::NAN
        } else {
            1.0
        }]
    }
    fn slot(&self, state: &Turn, a: u8) -> usize {
        assert!(matches!(a, 1 | 2), "not a decision action");
        match state {
            Turn::Collision => 1,
            Turn::BadSlot => 3,
            _ => usize::from(a),
        }
    }
}

#[derive(Module, Debug)]
struct Scores {
    weights: Param<Tensor<2>>,
}
impl Network for Scores {
    fn inputs(&self) -> usize {
        1
    }
    fn outputs(&self) -> usize {
        5
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.weights.val())
    }
}
fn agent() -> PolicyValue<Scores, Code> {
    let d = default_device();
    let network = Scores {
        weights: Param::from_tensor(Tensor::from_data(
            [[1000.0, 0.0, 3.0f32.ln(), 2.0, 0.0]],
            &d,
        )),
    };
    PolicyValue::new(network, Code, &d, 0.05).unwrap()
}

fn row() -> SearchRow<Turn> {
    Transition {
        observation: Discrete::new(Turn::Decision, [2, 1]),
        info: TrainingTargets {
            policy: vec![(1, 0.6), (2, 0.4)],
            value: Some(ZeroSum(0.0)),
        },
        action: 1,
        next: Step::terminal(Discrete::new(Turn::Terminal, []), ZeroSum(-1.0)),
    }
}

#[test]
fn legal_softmax_and_fixed_sum_use_the_correct_output_columns() {
    let evaluator = agent().evaluator();
    assert!(evaluator.predict(&[]).unwrap().is_empty());
    assert_eq!(
        evaluator.predict(&[&Turn::Terminal]).unwrap()[0].value,
        ZeroSum(-1.0)
    );
    let p = evaluator
        .predict(&[&Turn::Terminal, &Turn::Decision, &Turn::Chance])
        .unwrap();
    assert_eq!(p[0].value, ZeroSum(-1.0));
    assert!(p[0].actions.is_empty() && p[0].priors.is_empty());
    assert_eq!(p[1].actions, [2, 1]);
    assert!((p[1].priors[0] - 0.75).abs() < 0.0001);
    assert!((p[1].priors[1] - 0.25).abs() < 0.0001);
    assert_eq!(p[1].value, ZeroSum(1.0));
    assert_eq!(p[2].actions, [8, 9]);
    assert_eq!(p[2].priors, [0.8, 0.2]);
    assert_eq!(p[2].value, ZeroSum(1.0));
}

#[test]
fn a_masked_extreme_logit_changes_neither_loss_nor_gradients() {
    let mut agent = agent();
    let frozen = agent.evaluator();
    let mut only = row();
    only.observation.actions = vec![1];
    only.info.policy = vec![(1, 1.0)];
    let expected = 2.0 - (0.6 * 0.25_f32.ln() + 0.4 * 0.75_f32.ln()) / 2.0;
    assert_eq!(
        agent.update_with_rate(&[&row(), &only], -1.0),
        Err(Error::InvalidRate)
    );
    let loss = agent.update_with_rate(&[&row(), &only], 0.01).unwrap();
    assert!((loss - expected).abs() < 1e-5, "{loss} vs {expected}");
    let loss2 = agent.update(&[&row(), &only]).unwrap();
    assert!(loss2 < loss);
    let scores = crate::_network::read(agent.model().weights.val()).unwrap();
    assert_eq!(scores[0], 1000.0);
    assert!(scores[1] > 0.0 && scores[2] < 3.0_f32.ln());
    let before = frozen.predict(&[&Turn::Decision]).unwrap();
    let after = agent.evaluator().predict(&[&Turn::Decision]).unwrap();
    assert!(after[0].priors[1] > before[0].priors[1]);
    assert!(after[0].value.0 < before[0].value.0 && before[0].value == ZeroSum(1.0));
}

#[test]
fn invalid_outputs_do_not_supply_a_partial_evaluation_or_train_a_bad_label() {
    let mut agent = agent();
    let mut evaluator = agent.evaluator();
    let mut out = Vec::new();
    for (state, err) in [
        (Turn::BadSlot, Error::ActionSlot),
        (Turn::Collision, Error::DuplicateSlot),
        (Turn::BadInput, Error::Observation),
        (Turn::BadChance, Error::Chance),
    ] {
        evaluator.evaluate(&[&Turn::Decision, &state], &mut out);
        assert_eq!(evaluator.last_error(), Some(err));
        assert!(out.is_empty());
    }
    evaluator.evaluate(&[&Turn::Decision], &mut out);
    assert_eq!(evaluator.last_error(), None);
    let mut planner = Planner::new(evaluator, 8);
    let mut obs = row().observation;
    obs.state = Turn::Collision;
    assert_eq!(
        planner.act(&obs, &mut Rng::new(5)),
        Err(PlanError::Search(SearchError::EvaluationCount))
    );
    assert_eq!(planner.evaluator.last_error(), Some(Error::DuplicateSlot));
    assert_eq!(agent.update(&[]), Err(Error::EmptyBatch));
    for policy in [
        vec![],
        vec![(1, 0.9)],
        vec![(1, 0.5), (1, 0.5)],
        vec![(0, 1.0)],
        vec![(1, f64::NAN)],
        vec![(1, 1.2), (2, -0.2)],
    ] {
        let mut bad = row();
        bad.info.policy = policy;
        assert_eq!(agent.update(&[&row(), &bad]), Err(Error::PolicyTarget));
    }
    for value in [None, Some(ZeroSum(1e300))] {
        let mut bad = row();
        bad.info.value = value;
        assert_eq!(agent.update(&[&bad]), Err(Error::ValueTarget));
    }
    assert_eq!(agent.evaluator().predict(&[&Turn::Decision]).unwrap(), out);
    let d = default_device();
    for (n, rate, err) in [
        (2, 0.1, Error::Dimensions),
        (3, f64::NAN, Error::InvalidRate),
    ] {
        let model = Mlp::new(1, 5, n, &d, 7).unwrap();
        assert_eq!(PolicyValue::new(model, Code, &d, rate).err(), Some(err));
    }
}

#[test]
fn training_checks_the_rules_before_calling_the_encoder_or_updating_the_model() {
    let mut agent = agent();
    let before = agent.evaluator().predict(&[&Turn::Decision]).unwrap();
    for (state, actions, taken) in [
        (Turn::Terminal, vec![1, 2], 1),
        (Turn::BadPlayer, vec![1, 2], 1),
        (Turn::Chance, vec![8, 9], 8),
        (Turn::Decision, vec![1], 2),
        (Turn::Decision, vec![1, 0], 1),
        (Turn::Restricted, vec![2, 1], 1),
    ] {
        let mut bad = row();
        bad.observation = Discrete::new(state, actions);
        bad.action = taken;
        bad.info.policy = vec![(taken, 1.0)];
        assert_eq!(
            agent.update(&[&row(), &bad]),
            Err(Error::Control(arbolearn::rl::control::Error::IllegalAction))
        );
    }
    let mut bad = row();
    bad.observation.actions = vec![1, 1];
    assert_eq!(agent.update(&[&bad]), Err(Error::DuplicateSlot));
    assert_eq!(
        agent.evaluator().predict(&[&Turn::Decision]).unwrap(),
        before
    );
    // A restricted or permuted decision may omit zero probabilities.
    let mut good = row();
    good.observation.actions = vec![1, 2];
    good.info.policy = vec![(1, 1.0)];
    let mut narrow = good.clone();
    narrow.observation = Discrete::new(Turn::Restricted, [1]);
    assert!(agent.update(&[&good, &narrow]).unwrap().is_finite());
}

#[test]
fn self_play_can_resume_with_a_fresh_encoder_and_the_same_adam_moments() {
    let mut trained = agent();
    trained.update(&[&row()]).unwrap();
    let mut restored = agent();
    restored.restore(&trained.checkpoint().unwrap()).unwrap();
    assert_eq!(
        trained.update(&[&row()]).unwrap(),
        restored.update(&[&row()]).unwrap()
    );
    let predict = |learner: &PolicyValue<Scores, Code>| {
        learner.evaluator().predict(&[&Turn::Decision]).unwrap()
    };
    assert_eq!(predict(&trained), predict(&restored));
}

#[test]
fn replicas_average_the_search_targets_by_sample_count() {
    let mut serial = agent();
    let mut parallel = agent();
    parallel.set_replicas(&[default_device()]);
    let mut other = row();
    other.info.policy = vec![(2, 1.0)];
    other.info.value = Some(ZeroSum(-1.0));
    let sample = row();
    for _ in 0..3 {
        let batch = [&sample, &sample, &other];
        let a = serial.update(&batch).unwrap();
        let b = parallel.update(&batch).unwrap();
        assert!((a - b).abs() < 2e-5, "{a} differs from {b}");
        let a = serial.evaluator().predict(&[&Turn::Decision]).unwrap();
        let b = parallel.evaluator().predict(&[&Turn::Decision]).unwrap();
        assert!((a[0].value.0 - b[0].value.0).abs() < 2e-5);
    }
}

#[test]
fn labels_without_environment_steps_train_the_same_weights() {
    let mut online = agent();
    let mut offline = agent();
    let original = row();
    let observations = [&original.observation];
    let mut decisions = [arbolearn::rl::Decision {
        action: original.action,
        info: original.info.clone(),
    }];
    assert_eq!(
        offline.update_decisions(&observations, &[]),
        Err(Error::Dimensions)
    );
    assert_eq!(offline.update_decisions(&[], &[]), Err(Error::EmptyBatch));
    decisions[0].action = 0;
    assert_eq!(
        offline.update_decisions(&observations, &decisions),
        Err(Error::Control(arbolearn::rl::control::Error::IllegalAction))
    );
    decisions[0].action = 2;
    decisions[0].info.value = None;
    assert_eq!(
        offline.update_decisions(&observations, &decisions),
        Err(Error::ValueTarget)
    );
    decisions[0].info.value = original.info.value;
    for _ in 0..2 {
        let expected = online.update(&[&original]).unwrap();
        let loss = offline.update_decisions(&observations, &decisions).unwrap();
        assert_eq!(loss, expected);
        assert_eq!(
            crate::_network::read(offline.model().weights.val()).unwrap(),
            crate::_network::read(online.model().weights.val()).unwrap()
        );
    }
}
