use super::*;
use crate::{_network::read, default_device};
use arbolearn::rl::{End, Policy, Step, Transition};
use burn::module::{Module, Param};
use burn::tensor::Tensor;

#[derive(Module, Debug)]
struct Linear {
    weights: Param<Tensor<2>>,
}

impl Network for Linear {
    fn inputs(&self) -> usize {
        1
    }
    fn outputs(&self) -> usize {
        3
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.weights.val())
    }
}

fn model(device: &Device) -> Linear {
    Linear {
        weights: Param::from_tensor(Tensor::from_data([[0.0, 0.0, 1.0]], device)),
    }
}
fn agent() -> Ppo<Linear, 2> {
    let d = default_device();
    Ppo::new(
        model(&d),
        &d,
        PpoConfig {
            gamma: 0.5,
            lambda: 1.0,
            epochs: 1,
            normalize: false,
            learning_rate: 0.01,
            ..Default::default()
        },
    )
    .unwrap()
}

fn sample(actor: &mut Gaussian<Linear, 2>, x: f32, next: Step<[f32; 1]>) -> Row<[f32; 1], 2> {
    let decision = actor.act(&[x], &mut Rng::new(47)).unwrap();
    Transition {
        observation: [x],
        action: decision.action,
        info: decision.info,
        next,
    }
}

// A separate calibration path predicts 1/2 at one step and 2 at two steps.
pub(super) fn paired_plan(reference: f64) -> ReturnPlan {
    use arbolearn::rl::returns::ReturnFit;
    use std::num::NonZeroUsize;
    let mut fit = ReturnFit::new(NonZeroUsize::new(2).unwrap());
    let sample = fit
        .freeze()
        .edges([
            (Step::new((), 0.).backup(0.5), 1.),
            (Step::terminal((), 4.).backup(0.5), 0.),
        ])
        .unwrap();
    fit.observe(sample, reference).unwrap();
    fit.freeze()
}

#[test]
fn gaussian_update_restarts_the_horizon_mixture_at_every_decision() {
    let plan = paired_plan(1.25);
    assert_eq!(plan.weights().collect::<Vec<_>>(), [(1, 0.5), (2, 0.5)]);
    let mut agent = agent();
    let config = agent.config();
    let mut actor = agent.policy();
    let lanes = [vec![
        sample(&mut actor, 1., Step::new([1.], 0.)),
        sample(&mut actor, 1., Step::new([1.], 0.)),
        sample(
            &mut actor,
            1.,
            Step {
                discount: 1.,
                ..Step::terminal([f32::NAN], 4.)
            },
        ),
    ]];
    let mut rng = Rng::new(47);
    let saved = rng.clone();
    assert_eq!(
        agent.update_with_plan(&lanes, &mut rng, &plan, 0.),
        Err(Error::InvalidRate)
    );
    assert_eq!(rng, saved);
    let report = agent
        .update_with_plan(&lanes, &mut rng, &plan, 0.005)
        .unwrap();
    // T = [3/8, 5/4, 4]. Constant lambda 1/2 would leak the third reward
    // into T[0]. With V = 1 and unit ratios, the loss averages A^2 / 2 - A.
    assert!((report.mean_loss - 269. / 384.).abs() < 1e-5, "{report:?}");
    assert_eq!((report.samples, report.steps), (3, 1));
    assert_eq!(agent.config(), config);
}

#[test]
fn first_step_matches_the_analytic_loss_and_moves_toward_a_rewarded_draw() {
    let mut agent = agent();
    let mut actor = agent.policy();
    let row = sample(&mut actor, 1.0, Step::new([4.0], 0.0));
    assert_eq!(row.info.estimate().value, 1.0);
    let latent = *row.info.latent();
    let rollout = vec![vec![row]];
    let mut rng = Rng::new(11);
    let saved = rng.clone();
    assert_eq!(
        agent.update_with_rate(&rollout, &mut rng, f64::NAN),
        Err(Error::InvalidRate)
    );
    assert_eq!(rng, saved);
    let result = agent.update_with_rate(&rollout, &mut rng, 0.005).unwrap();
    assert_eq!(agent.config().learning_rate, 0.01);
    assert!((result.mean_loss + 0.5).abs() < 1.0e-5, "{result:?}");
    assert_eq!((result.samples, result.steps), (1, 1));
    let weights = read(agent.model().weights.val()).unwrap();
    assert!(weights[2] > 1.0 && weights[0] * latent[0] > 0.0 && weights[1] * latent[1] > 0.0);
    assert_eq!(actor.predict(&[&[1.0]]).unwrap()[0].location, [0.0; 2]);
    assert_eq!(agent.update(&rollout, &mut rng), Err(Error::StaleRollout));
}

#[test]
fn bootstrap_at_a_truncation_and_a_cut_uses_each_final_observation() {
    let mut agent = agent();
    let mut actor = agent.policy();
    let truncated = Step {
        observation: [4.0],
        end: End::Truncated,
        reward: 0.0,
        discount: 1.0,
    };
    let lanes = vec![
        vec![
            sample(&mut actor, 1.0, truncated),
            sample(&mut actor, 2.0, Step::terminal([f32::NAN], 0.0)),
        ],
        vec![],
        vec![sample(&mut actor, 1.0, Step::new([-2.0], 1.0))],
    ];
    let report = agent.update(&lanes, &mut Rng::new(5)).unwrap();
    // Advantages 1, -2, -1. Initial ratios are 1. Value losses before weighting are 1, 4, 1.
    assert!((report.mean_loss - 5.0 / 3.0).abs() < 1.0e-5, "{report:?}");
}

#[test]
fn collection_provenance_and_invalid_data_are_checked_before_shuffling() {
    let mut learner = agent();
    let mut rng = Rng::new(62);
    let saved = rng.clone();
    let mut greedy = learner.greedy();
    let mean = greedy.act(&[1.0], &mut rng).unwrap();
    assert_eq!(mean.action, [0.0; 2]);
    let terminal = Step::terminal([0.0], 2.0);
    let mut row = sample(&mut learner.policy(), 1.0, terminal);
    let mut other = sample(&mut agent().policy(), 1.0, terminal);
    let mut jump = row.clone();
    jump.next = Step::new([2.0], 1.0);
    assert_eq!(
        learner.update(&[vec![jump, row.clone()]], &mut rng),
        Err(Error::Discontinuous { lane: 0, row: 0 })
    );
    assert_eq!(rng, saved);
    assert_eq!(
        learner.update::<[f32; 1]>(&[], &mut rng),
        Err(Error::EmptyBatch)
    );
    for rejected in [sample(&mut greedy, 1.0, terminal), other.clone()] {
        assert_eq!(
            learner.update(&[vec![row.clone(), rejected]], &mut rng),
            Err(Error::StaleRollout)
        );
    }
    other = row.clone();
    other.action[0] = 1.0;
    assert_eq!(
        learner.update(&[vec![other]], &mut rng),
        Err(Error::ActionMismatch)
    );
    row.next.reward = f64::NAN;
    assert!(matches!(
        learner.update(&[vec![row.clone()]], &mut rng),
        Err(Error::Returns(_))
    ));
    row.next = Step::new([f32::NAN], 0.0);
    assert_eq!(
        learner.update(&[vec![row]], &mut rng),
        Err(Error::Observation)
    );
    assert_eq!(saved, rng);
    assert_eq!(
        read(learner.model().weights.val()).unwrap(),
        [0.0, 0.0, 1.0]
    );
}

#[test]
fn epochs_cover_the_short_final_batch_and_invalid_configuration_is_rejected() {
    let d = default_device();
    let config = PpoConfig {
        epochs: 3,
        batch_size: 2,
        ..PpoConfig::default()
    };
    let mut learner = Ppo::<_, 2>::new(model(&d), &d, config).unwrap();
    let mut actor = learner.policy();
    let lane = (1..=5)
        .map(|i| sample(&mut actor, i as f32, Step::terminal([0.0], 1.0)))
        .collect();
    let report = learner.update(&[lane], &mut Rng::new(2)).unwrap();
    assert_eq!((report.samples, report.steps), (5, 9));
    assert!(report.mean_loss.is_finite());
    for bad in [
        PpoConfig {
            epochs: 0,
            ..config
        },
        PpoConfig {
            deviation: 0.0,
            ..config
        },
        PpoConfig {
            clip: 1.0,
            ..config
        },
        PpoConfig {
            lambda: f64::NAN,
            ..config
        },
        PpoConfig {
            value_weight: -1.0,
            ..config
        },
    ] {
        assert_eq!(
            Ppo::<_, 2>::new(model(&d), &d, bad).err(),
            Some(Error::PpoConfig)
        );
    }
    assert_eq!(
        Ppo::<_, 1>::new(model(&d), &d, config).err(),
        Some(Error::Dimensions)
    );
}

#[test]
fn restoring_invalidates_every_previous_actor_and_preserves_future_updates() {
    let mut a = agent();
    let mut b = agent();
    let collect = |learner: &Ppo<Linear, 2>| {
        vec![vec![sample(
            &mut learner.policy(),
            1.0,
            Step::terminal([0.0], -1.0),
        )]]
    };
    let mut rng = Rng::new(5);
    a.update(&collect(&a), &mut rng).unwrap();
    let stale = collect(&b);
    let bytes = a.checkpoint().unwrap().to_bytes().unwrap();
    b.restore(&crate::Checkpoint::from_bytes(bytes).unwrap())
        .unwrap();
    assert_eq!(b.update(&stale, &mut rng), Err(Error::StaleRollout));
    let result = a.update(&collect(&a), &mut rng).unwrap();
    assert_eq!(b.update(&collect(&b), &mut rng).unwrap(), result);
    assert_eq!(
        read(a.model().weights.val()).unwrap(),
        read(b.model().weights.val()).unwrap()
    );
}

fn labels() -> arbolearn::root::TrainingTargets<LatentAction<2>> {
    arbolearn::root::TrainingTargets {
        policy: vec![
            (LatentAction::new([20., -1.]).unwrap(), 0.75),
            (LatentAction::new([24., 1.]).unwrap(), 0.25),
        ],
        value: Some(2.5),
    }
}

#[test]
fn distillation_uses_the_latent_mean_even_when_bounded_coordinates_coincide() {
    let mut learner = agent();
    let mut rng = Rng::new(67);
    let old = sample(&mut learner.policy(), 1., Step::terminal([0.], 1.));
    let target = labels();
    assert!(target.policy.iter().all(|(z, _)| z.action()[0] == 1.));
    let result = learner.distill([(&[1.], &target)], &mut rng).unwrap();
    let scale = f64::from(learner.config().deviation);
    let expected = 0.5 * (21. * 21. + 0.25) / scale.powi(2) + 0.5 * 1.5 * 1.5;
    assert!((result.mean_loss - expected).abs() < 0.001, "{result:?}");
    assert_eq!(
        learner.update(&[vec![old]], &mut rng),
        Err(Error::StaleRollout)
    );
    let updated = learner.policy().predict(&[&[1.]]).unwrap()[0];
    let [a, b] = updated.location;
    assert!(a > 0. && b < 0. && updated.value > 1.);
    // Fresh behavior data remains trainable after the supervised step.
    let fresh = sample(&mut learner.policy(), 1., Step::terminal([0.], 1.));
    learner.update(&[vec![fresh]], &mut rng).unwrap();
}

#[test]
fn invalid_distillation_rows_leave_the_policy_version_and_shuffle_untouched() {
    let mut learner = agent();
    let mut rng = Rng::new(17);
    let saved = rng.clone();
    let old = sample(&mut learner.policy(), 1., Step::terminal([0.], 1.));
    let good = labels();
    let x = [1.];
    assert_eq!(LatentAction::new([f32::NAN]), Err(Error::PolicyTarget));
    let empty = std::iter::empty::<(&[f32; 1], _)>();
    assert_eq!(learner.distill(empty, &mut rng), Err(Error::EmptyBatch));
    assert_eq!(
        learner.distill([(&[f32::NAN], &good)], &mut rng),
        Err(Error::Observation)
    );
    for value in [None, Some(f64::MAX), Some(f64::NAN)] {
        let bad = arbolearn::root::TrainingTargets { value, ..labels() };
        assert_eq!(
            learner.distill([(&x, &good), (&x, &bad)], &mut rng),
            Err(Error::ValueTarget)
        );
    }
    for p in [0., -0.1, f64::NAN, 1.5] {
        let mut bad = labels();
        bad.policy[0].1 = p;
        assert_eq!(
            learner.distill([(&x, &good), (&x, &bad)], &mut rng),
            Err(Error::PolicyTarget)
        );
    }
    assert_eq!(rng, saved);
    learner.update(&[vec![old]], &mut rng).unwrap();
}

#[test]
fn distillation_restores_adam_and_weights_for_uneven_batches_and_replicas() {
    let mut plain = agent();
    plain.config.batch_size = 5;
    plain.config.epochs = 2;
    let states = [-1., 0.125, 0., 0.5, 1., 0.7, 2.].map(|x| [x]);
    let target = labels();
    let rows = || states.iter().map(|s| (s, &target));
    let mut rng = Rng::new(41);
    let result = plain.distill(rows(), &mut rng).unwrap();
    assert_eq!((result.samples, result.steps), (7, 4));
    let mut other = agent();
    other.config = plain.config;
    other.restore(&plain.checkpoint().unwrap()).unwrap();
    other.set_replicas(&[default_device(), default_device()]);
    let a = plain.distill(rows(), &mut rng.clone()).unwrap();
    let b = other.distill(rows(), &mut rng).unwrap();
    assert!((a.mean_loss - b.mean_loss).abs() < 0.01, "{a:?} {b:?}");
    let w1 = read(plain.model().weights.val()).unwrap();
    let w2 = read(other.model().weights.val()).unwrap();
    for (x, y) in w1.iter().zip(w2) {
        assert!((x - y).abs() < 5e-4, "{x}, {y}");
    }
}

#[cfg(feature = "search")]
#[test]
fn sampled_actions_round_trip_through_search_and_teach_the_same_network() {
    use arbolearn::rl::planning::{Proposal, SampledPlanner};
    use arbolearn::rl::reanalyze;
    let mut learner = agent();
    let mut snapshot = learner.policy();
    let mut rng = Rng::new(111);
    let state = [1.];
    let draw = snapshot.act(&state, &mut rng.clone()).unwrap();
    let proposal = snapshot.draw(&state, &[0.; 2], 0, &mut rng).unwrap();
    assert_eq!(draw.action, proposal.action());
    assert_eq!(*draw.info.latent(), proposal.latent());

    let mut planner = SampledPlanner::sweep(
        |_: &[f32; 1], &[a, b]: &[f32; 2], _: &mut Rng| {
            Ok::<_, ()>(Step::terminal([0.], f64::from(a - b)))
        },
        snapshot,
        64,
    );
    let labels = reanalyze(&mut planner, (0..12).map(|i| (i, &state))).unwrap();
    for row in &labels {
        let [a, b] = row.action;
        assert_eq!(row.info.value, Some(f64::from(a - b)));
        assert!(
            row.info
                .policy
                .iter()
                .any(|&(z, p)| z.action() == row.action && p == 1.)
        );
    }
    learner
        .distill(labels.iter().map(|d| (&state, &d.info)), &mut rng)
        .unwrap();
    let [x, y] = learner.greedy().act(&state, &mut rng).unwrap().action;
    assert!(x > 0. && y < 0.);
}

#[test]
fn replayed_root_targets_match_direct_distillation_and_expire_rollouts() {
    use arbolearn::rl::training::{ReplayConfig, ReplayTrainer};

    let mut replayed = agent();
    let mut direct = agent();
    let old = sample(&mut replayed.policy(), 1., Step::terminal([0.], 1.));
    let mut rng = Rng::new(49);
    let mut expected_rng = rng.clone();
    let mut replay = ReplayTrainer::new(
        ReplayConfig {
            capacity: 1,
            warmup: 1,
            every: 1,
            updates: 1,
            batch_size: 3,
        },
        7,
    )
    .unwrap();
    let target = labels();
    replay.push(Transition {
        observation: [1.],
        action: [-1., 1.],
        info: labels(),
        next: Step::terminal([0.], 101.),
    });
    let expected = direct
        .distill([(&[1.], &target); 3], &mut expected_rng)
        .unwrap();
    let result = replay.update(&mut replayed.distiller(&mut rng)).unwrap();
    assert_eq!(result, Some(expected));
    assert_eq!(rng, expected_rng);
    assert_eq!(
        read(replayed.model().weights.val()).unwrap(),
        read(direct.model().weights.val()).unwrap()
    );
    assert_eq!(
        replayed.update(&[vec![old]], &mut rng),
        Err(Error::StaleRollout)
    );
}
