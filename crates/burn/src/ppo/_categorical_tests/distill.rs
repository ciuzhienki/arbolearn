use super::*;

#[test]
fn one_replay_call_keeps_the_short_batch_in_every_epoch() {
    use arbolearn::rl::training::{ReplayConfig, ReplayTrainer};

    let device = default_device();
    let mut agent = CategoricalPpo::new(model(&device), &device, PpoConfig::default()).unwrap();
    let mut replay = ReplayTrainer::new(
        ReplayConfig {
            capacity: 1,
            warmup: 1,
            every: 1,
            updates: 1,
            batch_size: 65,
        },
        13,
    )
    .unwrap();
    replay.push(Transition {
        observation: view(),
        action: 2,
        next: Step::terminal(view(), 0.),
        info: arbolearn::root::TrainingTargets {
            policy: vec![(1, 1.)],
            value: Some(1.),
        },
    });
    let mut rng = Rng::new(35);
    let report = replay
        .update(&mut agent.distiller(&mut rng))
        .unwrap()
        .unwrap();
    assert_eq!(
        (replay.seen(), replay.completed(), replay.pending()),
        (1, 1, 0)
    );
    assert_eq!((report.samples, report.steps), (65, 8));
    let mut expected = Rng::new(35);
    let mut order = arbolearn::rl::training::EpochOrder::flat(65).unwrap();
    for _ in 0..4 {
        order.shuffle(&mut expected);
    }
    assert_eq!(rng, expected);
}

#[test]
fn step_count_overflow_precedes_shuffling_and_first_batch_preparation() {
    let config = PpoConfig {
        epochs: usize::MAX,
        ..PpoConfig::default()
    };
    assert_eq!(config.optimizer_steps(0), Err(Error::EmptyBatch));
    assert_eq!(config.optimizer_steps(64), Ok(usize::MAX));
    let device = default_device();
    let mut agent = CategoricalPpo::new(model(&device), &device, config).unwrap();
    let mut rng = Rng::new(18);
    let mut prepared = false;
    let result = agent.optimize(65, &mut rng, config.learning_rate, |_, _| {
        prepared = true;
        Ok(|_: &Scores| Err::<Tensor<1>, _>(Error::NonFiniteLoss))
    });
    assert_eq!(result, Err(Error::PpoConfig));
    assert!(!prepared);
    assert_eq!(rng, Rng::new(18));
}

#[test]
fn a_detached_shard_cannot_hide_behind_a_connected_shard() -> Result<(), Error> {
    for cut_index in [0, 1] {
        for tracked in [false, true] {
            let mut agent = learner();
            agent.set_replicas(&[default_device()]);
            let rollout = sample(&mut agent.policy());
            let weights = read(agent.model().weights.val())?;
            let mut rng = Rng::new(71);
            let mut shard = 0;
            let result = agent.optimize(2, &mut rng, agent.config().learning_rate, |_, _| {
                let detached = shard == cut_index;
                shard += 1;
                Ok(move |model: &Scores| {
                    let loss = model.weights.val().sum();
                    Ok(if detached {
                        loss.detach().set_require_grad(tracked)
                    } else {
                        loss
                    })
                })
            });
            assert_eq!(result, Err(Error::NoGradient));
            assert_eq!(read(agent.model().weights.val())?, weights);
            // The failed batch must not invalidate an earlier rollout.
            let update = agent.update(&[vec![rollout.clone()], vec![rollout]], &mut rng)?;
            assert_eq!(update.steps, 1);
        }
    }
    Ok(())
}

#[test]
fn distillation_skips_zero_mass_terms_but_checks_the_underlying_logits() {
    let d = default_device();
    // All weights must be finite at construction. A finite input can
    // still overflow the logit of an action with zero teacher mass.
    let state = Discrete::new([2.0], [2, 1]);
    let target = arbolearn::root::TrainingTargets {
        policy: vec![(1, 1.)],
        value: Some(1.),
    };
    // Use exact FP32 and TF32 operands. Half of f32::MAX rounds up to
    // 2^127 in TF32, so even the intended finite case used to overflow
    // inside the teacher network. The finite logits still have an
    // unrepresentable difference, exercising the zero-mass mask.
    let high = 3. * 2_f32.powi(125);
    for (low, finite) in [(-high, true), (-2. * high, false)] {
        let weights = [[500.0, high, low, 0.5]];
        let network = Scores {
            weights: Param::from_tensor(Tensor::from_data(weights, &d)),
        };
        let mut agent = CategoricalPpo::new(network, &d, Default::default()).unwrap();
        let result = agent.distill([(&state, &target)], &mut Rng::new(31));
        if finite {
            assert_eq!(result.unwrap().mean_loss, 0.);
            assert_eq!(read(agent.model().weights.val()).unwrap(), weights[0]);
        } else {
            assert_eq!(result, Err(Error::NonFiniteLoss));
        }
    }
}

#[test]
fn categorical_teacher_sums_repeated_slots_and_preserves_the_legal_normalizer() {
    let mut agent = learner();
    let mut rng = Rng::new(31);
    let old = sample(&mut agent.policy());
    let state = view();
    let initial = agent.policy().predict(&[&state]).unwrap().remove(0);
    // Slot 2 has no draws, but participates in the normalizer. Slot 0 has a huge illegal logit.
    let target = arbolearn::root::TrainingTargets {
        policy: vec![(1, 0.2), (1, 0.8), (0, 0.)],
        value: Some(-1.),
    };
    let result = agent.distill([(&state, &target)], &mut rng).unwrap();
    let expected = -initial.probabilities[1].ln() + 2.;
    assert!((result.mean_loss - expected).abs() < 0.002, "{result:?}");
    let weights = read(agent.model().weights.val()).unwrap();
    assert_eq!(weights[0], 1000.);
    assert!(weights[1] > 0. && weights[2] < 3.0f32.ln() && weights[3] < 1.);
    assert_eq!(
        agent.update(&[vec![old]], &mut rng),
        Err(Error::StaleRollout)
    );
}

#[test]
fn rounded_single_precision_and_exact_teacher_probabilities_produce_the_same_update() {
    let (mut a, mut b) = (learner(), learner());
    let state = view();
    let labels = |p| arbolearn::root::TrainingTargets {
        policy: vec![(1, p), (2, p), (1, p)],
        value: Some(-1.),
    };
    let rounded = labels(f64::from(1_f32 / 3.));
    assert!(rounded.policy_mass().is_err());
    let x = a.distill([(&state, &rounded)], &mut Rng::new(72)).unwrap();
    let y = b
        .distill([(&state, &labels(1. / 3.))], &mut Rng::new(72))
        .unwrap();
    assert!((x.mean_loss - y.mean_loss).abs() < 1e-6);
    assert_eq!(
        read(a.model().weights.val()).unwrap(),
        read(b.model().weights.val()).unwrap()
    );
}

#[test]
fn invalid_masks_and_illegal_teacher_mass_are_checked_before_training() {
    let mut agent = learner();
    let mut rng = Rng::new(47);
    let saved = rng.clone();
    let good = arbolearn::root::TrainingTargets {
        policy: vec![(1, 1.)],
        value: Some(0.),
    };
    for (obs, slot, error) in [
        (view(), 0, Error::PolicyTarget),
        (view(), 3, Error::ActionSlot),
        (Discrete::new([1.], [1, 1]), 1, Error::DuplicateSlot),
    ] {
        let bad = arbolearn::root::TrainingTargets {
            policy: vec![(slot, 1.)],
            value: Some(0.),
        };
        assert_eq!(
            agent.distill([(&view(), &good), (&obs, &bad)], &mut rng),
            Err(error)
        );
    }
    assert_eq!(rng, saved);
}

#[test]
fn replayed_masks_and_targets_are_checked_before_drawing_or_training() {
    use arbolearn::rl::training::Learner;

    let mut agent = learner();
    let mut rng = Rng::new(24);
    let before = rng.clone();
    let weights = read(agent.model().weights.val()).unwrap();
    let row = |slot: usize| Transition {
        observation: view(),
        action: 2,
        next: Step::terminal(view(), -7.),
        info: arbolearn::root::TrainingTargets {
            policy: vec![(slot, 1.)],
            value: Some(2.),
        },
    };
    let good = row(1);
    let bad = row(0);
    let mut teacher = agent.distiller(&mut rng);
    assert_eq!(teacher.update(&[&good, &bad]), Err(Error::PolicyTarget));
    assert_eq!(rng, before);
    assert_eq!(read(agent.model().weights.val()).unwrap(), weights);
    let update = agent.distiller(&mut rng).update(&[&good, &good]).unwrap();
    assert_eq!(update.samples, 2);
    let after = read(agent.model().weights.val()).unwrap();
    assert_eq!(after[0], weights[0]);
    assert!(after[1] > weights[1]);
}
