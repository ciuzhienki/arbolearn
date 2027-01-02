use super::*;
use arbolearn::{
    rl::{BatchInput, BatchPolicy, Decision, Policy},
    rng::Rng,
};
mod _checkpoint;
mod _clone;
#[cfg(feature = "search")]
mod _contract;
mod _custom;
#[cfg(any(
    all(feature = "mlp-plan", any(feature = "cpu-fast", feature = "cuda-fast")),
    all(feature = "profile-graph", not(feature = "cpu")),
    all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam")
))]
mod _fits;
mod _overflow;
mod _prior;
#[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#[path = "../../bench/q_control/checks.rs"]
mod _recorded;
mod _rules;
#[cfg(all(feature = "mlp-plan", any(feature = "cpu-fast", feature = "cuda-fast")))]
#[path = "../../bench/q_control/plan/tests.rs"]
mod _schedule;
mod _weighted;
use crate::{Mlp, default_device as device};
use arbolearn::rl::{End, Step, control::EpsilonGreedy};
use burn::module::{Module, Param};
use burn::tensor::Tensor;

#[derive(Module, Debug)]
struct Scores {
    weights: Param<Tensor<2>>,
    #[module(skip)]
    evaluated: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Scores {
    fn new(device: &Device, values: [f32; 3]) -> Self {
        Self {
            weights: Param::from_tensor(Tensor::from_data([values], device)),
            evaluated: Default::default(),
        }
    }
}

impl Network for Scores {
    fn inputs(&self) -> usize {
        1
    }
    fn outputs(&self) -> usize {
        3
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let [n, _] = x.dims();
        self.evaluated
            .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        // A single feature is an outer product. Keep the supplied scores intact even when the device uses reduced precision for matrix multiplication.
        x * self.weights.val()
    }
}

fn row() -> Row<Vec<f32>, ()> {
    Row {
        observation: Discrete::new(vec![1.0], [2, 1]),
        action: 2,
        info: (),
        next: Step {
            observation: Discrete::new(vec![1.0], [2, 1]),
            reward: 1.0,
            discount: 0.5,
            end: End::Truncated,
        },
    }
}

#[test]
fn the_online_selector_and_target_evaluator_respect_their_own_masks() {
    let device = device();
    let mut agent = Dqn::new(
        Scores::new(&device, [100.0, 1.0, 4.0]),
        &device,
        DqnConfig {
            gamma: 0.8,
            rule: Rule::Dqn,
            ..Default::default()
        },
    )
    .unwrap();
    agent.target = Scores::new(&device, [50.0, 10.0, -5.0]);
    let truncated = row();
    let mut terminal = row();
    terminal.next = Step::terminal(Discrete::new(vec![], []), 7.0);
    let mut zero = row();
    zero.next.observation.actions.clear();
    zero.next.discount = 0.0;
    let batch = [&truncated, &terminal, &zero];
    // The illegal slot 0 wins both unrestricted maxima.
    assert_eq!(agent.targets(&batch).unwrap(), [5.0, 7.0, 1.0]);
    agent.config.rule = Rule::Double;
    assert_eq!(agent.targets(&batch).unwrap(), [-1.0, 7.0, 1.0]);
    let mut policy = agent.policy(EpsilonGreedy::GREEDY);
    let mut rng = Rng::new(11);
    let a = &truncated.observation;
    let b = Discrete::new(vec![-2.0], [1, 2, 0]);
    assert_eq!(
        policy.values(&[a, &b]).unwrap(),
        [vec![4.0, 1.0], vec![-2.0, -8.0, -200.0]]
    );
    assert_eq!(policy.act(a, &mut rng).unwrap().action, 2);
    assert_eq!(policy.act(&b, &mut rng).unwrap().action, 1);
}

#[test]
fn updates_touch_the_chosen_slot_and_sync_only_on_schedule() {
    let device = device();
    let mut agent = Dqn::new(
        Scores::new(&device, [0.0, 0.0, 1.0]),
        &device,
        DqnConfig {
            gamma: 1.0,
            rule: Rule::Dqn,
            sync_every: 2,
            learning_rate: 0.1,
        },
    )
    .unwrap();
    let frozen = agent.policy(EpsilonGreedy::GREEDY);
    let observation = row().observation;
    let mut train = row();
    train.next = Step::terminal(Discrete::new(vec![], []), 4.0);
    let before = agent.targets(&[&row()]).unwrap();
    assert_eq!(before, [1.5]);
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e39, 1e-50] {
        assert_eq!(
            agent.update_with_rate(&[&train], rate),
            Err(Error::InvalidRate)
        );
    }
    let first = agent.update_with_rate(&[&train], 0.025).unwrap();
    assert_eq!(agent.config().learning_rate, 0.1);
    assert_eq!(
        first,
        Update {
            loss: 2.5,
            step: 1,
            synced: false
        }
    );
    assert_eq!(agent.targets(&[&row()]).unwrap(), before);
    let second = agent.update(&[&train]).unwrap();
    assert!(second.synced && second.step == 2 && second.loss < first.loss);
    assert!(agent.targets(&[&row()]).unwrap()[0] > 1.5);
    assert_eq!(frozen.values(&[&observation]).unwrap()[0], [1.0, 0.0]);
    let scores = agent
        .policy(EpsilonGreedy::GREEDY)
        .values(&[&observation])
        .unwrap();
    assert!((scores[0][0] - 1.125).abs() < 1e-5);
    assert_eq!(scores[0][1], 0.0);
}

#[test]
fn validation_precedes_any_update_or_target_sync() {
    let device = device();
    let q = Scores::new(&device, [0.0; 3]);
    for (config, error) in [
        (
            DqnConfig {
                gamma: f64::NAN,
                ..Default::default()
            },
            Error::Control(DataError::InvalidDiscount),
        ),
        (
            DqnConfig {
                learning_rate: 0.0,
                ..Default::default()
            },
            Error::InvalidRate,
        ),
        (
            DqnConfig {
                sync_every: 0,
                ..Default::default()
            },
            Error::InvalidInterval,
        ),
    ] {
        assert_eq!(Dqn::new(q.clone(), &device, config).err(), Some(error));
    }
    assert!(Mlp::new(1, 0, 2, &device, 1).is_err());
    let mut agent = Dqn::new(q, &device, DqnConfig::default()).unwrap();
    assert_eq!(agent.update::<Vec<f32>, ()>(&[]), Err(Error::EmptyBatch));
    let mut bad = row();
    bad.action = 0;
    assert_eq!(
        agent.update(&[&row(), &bad]),
        Err(Error::Control(DataError::IllegalAction))
    );
    bad = row();
    bad.observation.state[0] = f32::NAN;
    assert_eq!(agent.update(&[&bad]), Err(Error::Observation));
    bad = row();
    bad.next.reward = f64::MAX;
    assert_eq!(
        agent.update(&[&bad]),
        Err(Error::Control(DataError::NonFinite))
    );
    bad = row();
    bad.next.observation.actions = vec![4];
    assert_eq!(agent.update(&[&bad]), Err(Error::ActionSlot));
    bad.next.observation.actions.clear();
    assert_eq!(
        agent.update(&[&bad]),
        Err(Error::Control(DataError::NoActions))
    );
    bad.next.discount = 1.1;
    assert_eq!(
        agent.update(&[&bad]),
        Err(Error::Control(DataError::InvalidDiscount))
    );
    assert_eq!(agent.updates(), 0);
}

#[test]
fn a_seeded_mlp_can_fit_two_terminal_actions_on_opposite_observations() {
    let device = device();
    let config = DqnConfig {
        learning_rate: 0.025,
        ..Default::default()
    };
    let build = || Dqn::new(Mlp::new(1, 8, 3, &device, 44).unwrap(), &device, config).unwrap();
    let mut agent = build();
    let before = agent.policy(EpsilonGreedy::GREEDY);
    let batch: Vec<_> = [
        (-1.0, 1, 1.0),
        (-1.0, 2, -1.0),
        (1.0, 1, -1.0),
        (1.0, 2, 1.0),
    ]
    .into_iter()
    .map(|(x, action, reward)| {
        let mut data = row();
        data.observation.state = vec![x];
        data.action = action;
        data.next = Step::terminal(Discrete::new(vec![], []), reward);
        data
    })
    .collect();
    let input = [&batch[0].observation, &batch[2].observation];
    assert_eq!(
        before.values(&input).unwrap(),
        build()
            .policy(EpsilonGreedy::GREEDY)
            .values(&input)
            .unwrap()
    );
    let refs = batch.iter().collect::<Vec<_>>();
    let start = agent.update(&refs).unwrap().loss;
    for _ in 0..100 {
        agent.update(&refs).unwrap();
    }
    let loss = agent.update(&refs).unwrap().loss;
    assert!(loss < 0.01 * start, "loss {start} -> {loss}");
    let scores = agent.policy(EpsilonGreedy::GREEDY).values(&input).unwrap();
    assert!(scores[0][0] < -0.9 && scores[0][1] > 0.9);
    assert!(scores[1][0] > 0.9 && scores[1][1] < -0.9);
}

#[test]
fn retrace_matches_a_regression_step_and_preserves_the_sync_schedule() {
    use arbolearn::rl::{
        ActionEvaluator, ActionQuery,
        returns::{TraceConfig, reanalyze_returns},
    };
    let d = device();
    let create = || {
        Dqn::new(
            Scores::new(&d, [100., 1., 4.]),
            &d,
            DqnConfig {
                sync_every: 2,
                gamma: 0.5,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut agent = create();
    let mut control = create();
    let mut stream = [row(), row()];
    stream[0].next.end = End::Continuing;
    stream[1].action = 1;
    stream[1].next = Step::terminal(Discrete::new(vec![], []), 7.);
    let obs = &stream[1].observation;
    let mut frozen = agent.target_policy(EpsilonGreedy::UNIFORM);
    let queries = [ActionQuery {
        seed: 17,
        observation: obs,
        action: None,
    }];
    assert_eq!(frozen.evaluate_actions(&queries).unwrap()[0].value, 2.5);
    assert_eq!(
        frozen.evaluate_actions(&[ActionQuery {
            action: Some(&0),
            ..queries[0]
        }]),
        Err(Error::Control(DataError::IllegalAction))
    );
    let cfg = TraceConfig {
        gamma: agent.config().gamma,
        ..Default::default()
    };
    let tree = reanalyze_returns(&stream, &mut frozen, cfg, |_| None).unwrap();
    let targets = reanalyze_returns(&stream, &mut frozen, cfg, |_| Some(0.25)).unwrap();
    assert_eq!(tree, [2.375, 7.]);
    assert_eq!(targets, [3.125, 7.]);
    let rows = [&stream[0], &stream[1]];
    let mut reference = stream.clone();
    for (r, &v) in reference.iter_mut().zip(&targets) {
        r.next = Step::terminal(Discrete::new(vec![], []), v);
    }
    let terminal = [&reference[0], &reference[1]];
    for expected_step in 1..=2 {
        let report = agent.update_returns(&rows, &targets).unwrap();
        assert_eq!(report, control.update(&terminal).unwrap());
        assert_eq!(report.step, expected_step);
        assert_eq!(report.synced, expected_step == 2);
        let online = agent.policy(EpsilonGreedy::UNIFORM).values(&[obs]).unwrap();
        let latest = agent
            .target_policy(EpsilonGreedy::UNIFORM)
            .values(&[obs])
            .unwrap();
        assert_eq!(
            online,
            control
                .policy(EpsilonGreedy::UNIFORM)
                .values(&[obs])
                .unwrap()
        );
        assert_eq!(online == latest, report.synced);
        assert_eq!(frozen.values(&[obs]).unwrap(), [vec![4., 1.]]);
    }
}

#[test]
fn finite_loss_does_not_commit_an_infinite_adam_moment() -> Result<(), Error> {
    let d = device();
    let make = || Dqn::new(Scores::new(&d, [1.; 3]), &d, DqnConfig::default());
    let mut agent = make()?;
    let mut control = make()?;
    let mut large = row();
    // A unit Huber derivative leaves a finite 1e20 gradient. Its square overflows f32 before the second-moment decay is applied.
    large.observation.state = vec![1e20];
    let safe = agent.prepare_returns(&[&row()], &[0.])?;
    let overflow = agent.prepare_returns(&[&large], &[0.])?;
    let failure = agent.update_prepared(&overflow);
    assert_eq!(failure, Err(Error::NonFiniteLoss));
    assert_eq!(
        agent.fit_prepared([&safe, &overflow]),
        Err(Error::NonFiniteLoss)
    );
    assert_eq!(agent.updates(), 0);
    assert_eq!(
        agent.update_prepared(&safe)?,
        control.update_prepared(&safe)?
    );
    assert_eq!(
        read(agent.model().weights.val())?,
        read(control.model().weights.val())?
    );
    Ok(())
}

#[test]
fn adam_checks_the_reduced_square_at_the_f32_boundary() -> Result<(), Error> {
    let d = device();
    let mut agent = Dqn::new(Scores::new(&d, [1.; 3]), &d, DqnConfig::default())?;
    let limit = 2f32.powi(64);
    let mut large = row();
    large.observation.state = vec![limit];
    assert_eq!(
        agent.update_returns(&[&large], &[0.]),
        Err(Error::NonFiniteLoss)
    );
    large.observation.state[0] = limit.next_down();
    assert!(agent.update_returns(&[&large], &[0.])?.loss.is_finite());

    agent.set_replicas(&[d]);
    // Each shard contributes 0.75 * limit. Individually representable squares say nothing about the square of the accumulated gradient.
    large.observation.state[0] = 1.5 * limit;
    assert_eq!(
        agent.update_returns(&[&large, &large], &[0., 0.]),
        Err(Error::NonFiniteLoss)
    );
    assert_eq!(agent.updates(), 1);
    let step = agent.update_returns(&[&large, &row()], &[0., 0.])?;
    assert!(step.loss.is_finite());
    assert_eq!(agent.updates(), 2);
    Ok(())
}

#[test]
fn invalid_complete_targets_are_rejected_before_training() {
    let d = device();
    let mut agent = Dqn::new(Scores::new(&d, [1.; 3]), &d, DqnConfig::default()).unwrap();
    for labels in [&[][..], &[1., 2.], &[f64::MAX], &[f64::NAN]] {
        assert_eq!(
            agent.update_returns(&[&row()], labels),
            Err(Error::ValueTarget)
        );
    }
    let mut bad = row();
    bad.action = 0;
    assert_eq!(
        agent.update_returns(&[&bad], &[1.]),
        Err(Error::Control(DataError::IllegalAction))
    );
    assert_eq!(
        agent.update_returns::<Vec<f32>, ()>(&[], &[]),
        Err(Error::EmptyBatch)
    );
    assert_eq!(agent.updates(), 0);
}

#[cfg(feature = "search")]
#[test]
fn train_on_the_value_of_a_move_the_search_would_have_skipped() {
    use arbolearn::rl::{
        planning::{ActionValues, Planner},
        returns::{TraceConfig, reanalyze_returns},
    };
    use arbolearn::search::Noise;
    let d = device();
    let mut agent = Dqn::new(Scores::new(&d, [0.; 3]), &d, DqnConfig::default()).unwrap();
    let mut stream = [row(), row()];
    stream[0].next.end = End::Continuing;
    stream[1].action = 1;
    stream[1].next = Step::terminal(Discrete::new(vec![], []), -3.);
    let model = ActionValues::new(|_: &Vec<f32>, a: usize| a as f64);
    let mut planner = Planner::new(model, 2);
    planner.spec.noise = Noise::Zero;
    let targets = reanalyze_returns(
        &stream,
        &mut planner.recurrent(),
        TraceConfig::default(),
        |_| None,
    )
    .unwrap();
    assert_eq!(targets[1], -3.);
    agent
        .update_returns(&[&stream[0], &stream[1]], &targets)
        .unwrap();
    let learned = agent
        .policy(EpsilonGreedy::GREEDY)
        .values(&[&stream[1].observation])
        .unwrap();
    assert!(learned[0][0] > 0.);
    assert!(learned[0][1] < 0.);
}

#[test]
fn shared_rule_ignores_masked_outputs_and_keeps_one_frozen_snapshot() {
    use arbolearn::rl::{ActionEvaluator, ActionQuery, control::ValuePolicy};
    use arbolearn::root::Rule as Label;
    let device = device();
    let learner = Dqn::new(
        Scores::new(&device, [99., 5., 1.]),
        &device,
        Default::default(),
    )
    .unwrap();
    let mut actor = ValuePolicy::new(
        learner.policy(EpsilonGreedy::UNIFORM),
        Label::EpsilonGreedy(0.5),
    );
    let obs = row().observation;
    let next = Discrete::new(vec![2.], [1, 2]);
    let scores = actor.targets(&[&obs, &next]).unwrap();
    assert_eq!(scores[0].policy, [(2, 0.25), (1, 0.75)]);
    assert_eq!(scores[1].policy, [(1, 0.75), (2, 0.25)]);
    assert_eq!(scores[0].value, Some(4.));
    assert_eq!(scores[1].value, Some(8.));
    let query = ActionQuery {
        seed: 0,
        observation: &obs,
        action: Some(&2),
    };
    let x = actor.evaluate_actions(&[query]).unwrap()[0];
    assert_eq!((x.q, x.probability, x.value), (1., 0.25, 4.));
}
