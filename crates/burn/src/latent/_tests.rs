use super::*;
use arbolearn::rl::{Replay, Step};
use std::num::NonZeroUsize;

fn data() -> Replay<Sample<[f32; 1]>> {
    let mut rows = Replay::new(NonZeroUsize::new(4).unwrap());
    for a in [0, 1] {
        let cue = if a == 0 { -1. } else { 1. };
        let second = Discrete::new([0.], [0, 1]);
        rows.push(Transition {
            observation: Discrete::new([cue], [0]),
            action: 0,
            info: Target {
                policy: vec![1., 0.],
                value: 1.,
            },
            next: Step::new(second.clone(), 0.),
        });
        rows.push(Transition {
            observation: second,
            action: a,
            info: Target {
                policy: vec![f64::from(a == 0), f64::from(a == 1)],
                value: 1.,
            },
            next: Step::terminal(Discrete::new([0.], []), 1.),
        });
    }
    rows
}

#[test]
fn train_on_sequences_of_different_lengths() {
    let mut trainer = Trainer::new(
        Shape::new(1, 8, 2).unwrap(),
        &crate::default_device(),
        0.03,
        17,
    )
    .unwrap();
    let replay = data();
    let sequences = (0..4)
        .map(|i| {
            replay
                .sequence(i, 1, NonZeroUsize::new(2).unwrap())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let batch = sequences.iter().collect::<Vec<_>>();
    let first = trainer.update(&batch).unwrap();
    for _ in 0..63 {
        trainer.update(&batch).unwrap();
    }
    let last = trainer.update(&batch).unwrap();
    assert!(last < first * 0.1, "first {first}, last {last}");
    let model = trainer.snapshot().unwrap();
    for (i, x) in [-1., 1.].into_iter().enumerate() {
        let h = model.encode(&[x], None).unwrap();
        for state in [
            model.encode(&[0.], Some((&h, 0, 0.))).unwrap(),
            model.imagine(&h, 0).unwrap(),
        ] {
            assert!(state.policy(&[0, 1]).unwrap()[i] > 0.95);
            let (r, d) = state.outcome(i).unwrap();
            assert!((r - 1.).abs() < 0.2);
            assert!(d < 0.1);
        }
    }
}

fn trainer(seed: u64) -> Trainer {
    Trainer::new(
        Shape::new(1, 6, 2).unwrap(),
        &crate::default_device(),
        0.01,
        seed,
    )
    .unwrap()
}

fn row_loss(units: Units, state: &arbolearn::rl::latent::State, row: &Sample<[f32; 1]>) -> f64 {
    let slots = &row.observation.actions;
    let probs = state.policy(slots).unwrap();
    let cross_entropy = slots
        .iter()
        .zip(probs)
        .map(|(&a, p)| -row.info.policy[a] * f64::from(p).ln())
        .sum::<f64>();
    let (reward, continuation) = state.outcome(row.action).unwrap();
    let c = row.next.continuation();
    ((row.info.value - state.value()) / f64::from(units.value)).powi(2)
        + ((reward - row.next.reward) / f64::from(units.reward)).powi(2)
        + cross_entropy
        - c * continuation.ln()
        - (1. - c) * (1. - continuation).ln()
}

fn replay(rows: Vec<Sample<[f32; 1]>>) -> Replay<Sample<[f32; 1]>> {
    let mut result = Replay::new(NonZeroUsize::new(rows.len()).unwrap());
    result.extend(rows);
    result
}

#[test]
fn compare_the_padded_batch_to_scalar_predictions_with_truncation() {
    for shape in [Shape::new(1, 6, 2).unwrap(), Shape::gated(1, 6, 2).unwrap()] {
        compare_batch(Trainer::new(shape, &crate::default_device(), 0.01, 500).unwrap());
        compare_batch(
            Trainer::new_with_units(
                shape,
                &crate::default_device(),
                0.01,
                500,
                Units {
                    reward: 0.25,
                    value: 8.,
                },
            )
            .unwrap(),
        );
    }
}

fn compare_batch(mut trainer: Trainer) {
    let model = trainer.snapshot().unwrap();
    let mut rows = data().iter().cloned().collect::<Vec<_>>();
    rows[0].next.reward = -0.25;
    rows[1].next.end = arbolearn::rl::End::Truncated;
    rows[1].next.discount = 0.7;
    rows[1].next.observation.actions = vec![1, 0];
    rows[1].observation.actions = vec![1, 0];
    rows[0].next.observation.actions = vec![1, 0];
    rows[1].info.policy = vec![0.35, 0.65];
    let first = model.encode(&[-1.], None).unwrap();
    let planned = model.imagine(&first, 0).unwrap();
    let observed = model.encode(&[0.], Some((&first, 0, -0.25))).unwrap();
    let expected = ((row_loss(trainer.units(), &first, &rows[0])
        + row_loss(trainer.units(), &planned, &rows[1]))
        / 2.
        + row_loss(trainer.units(), &observed, &rows[1]))
        / 2.;
    let buffer = replay(rows);
    let horizon = NonZeroUsize::new(4).unwrap();
    let all = buffer.sequence(0, 4, horizon).unwrap();
    let last = buffer.sequence(1, 4, horizon).unwrap();
    assert_eq!((all.steps().len(), last.steps().len()), (2, 1));
    let got = trainer.update(&[&all, &last]).unwrap();
    // Changing the reward unit can raise the squared loss by orders of magnitude. Compare in proportion to that loss. CUDA matrix products can use reduced precision inputs. CPU inference provides the tighter check.
    let tolerance = if cfg!(feature = "cuda") { 2e-4 } else { 2e-6 };
    assert!(
        (expected - f64::from(got)).abs() < tolerance * (1. + expected),
        "{expected} vs {got}, units {:?}",
        trainer.units()
    );
}

#[test]
fn mixed_windows_match_unpadded_losses_and_all_parameter_gradients() {
    // Three different history lengths and prediction horizons exercise
    // both ends of the padded batch. Vary the weights and legal order too.
    let obs = |i: usize| Discrete::new([i as f32 * 0.5 - 1.], [i % 2, 1 - i % 2]);
    let buffer = replay(
        (0..4)
            .map(|i| Transition {
                observation: obs(i),
                action: i % 2,
                info: Target {
                    policy: vec![0.3, 0.7],
                    value: (i as f64 - 1.) * 0.25,
                },
                next: if i == 3 {
                    Step::terminal(Discrete::new([1.], []), 1.)
                } else {
                    Step::new(obs(i + 1), i as f64 * 0.5 - 0.25)
                },
            })
            .collect(),
    );
    let rows = [(3, 1), (0, 4), (1, 2)].map(|(start, n)| {
        let row = buffer
            .sequence(start, 3, NonZeroUsize::new(n).unwrap())
            .unwrap();
        assert_eq!((row.history().len(), row.steps().len()), (start, n));
        row
    });
    let windows = rows.each_ref();
    let supervision = _batch::Supervision {
        weights: Some(&[0.25, 2., 0.75]),
        targets: Targets::Stored(|label: &Target| label),
    };
    let d = crate::default_device();
    for shape in [Shape::new(1, 7, 2).unwrap(), Shape::gated(1, 7, 2).unwrap()] {
        let run = |batched: bool| {
            let trainer = Trainer::new(shape, &d, 0.01, 453).unwrap();
            let model = &trainer.model;
            let loss = |offset: usize, count: usize| {
                _batch::Batch::new(
                    shape,
                    trainer.units(),
                    &windows[offset..offset + count],
                    &d.clone().autodiff(),
                    offset,
                    |features| Turn {
                        player: 0,
                        features: features.as_slice(),
                    },
                    &supervision,
                )
                .unwrap()
                .loss(model)
                .unwrap()
            };
            let objective = if batched {
                loss(0, 3)
            } else {
                (loss(0, 1) + loss(1, 1) + loss(2, 1)) / 3.
            };
            let gradients = objective.clone().backward();
            let mut out = objective.into_data().try_to_vec::<f32>().unwrap();
            for layer in [&model.encoder, &model.prediction, &model.dynamics] {
                let weights = layer.weight.val().grad(&gradients).unwrap();
                let bias = layer.bias.as_ref().unwrap().val().grad(&gradients).unwrap();
                out.extend_from_slice(weights.into_data().as_slice::<f32>().unwrap());
                out.extend_from_slice(bias.into_data().as_slice::<f32>().unwrap());
            }
            out
        };
        let actual = run(true);
        let expected = run(false);
        assert_eq!(actual.len(), expected.len());
        let tol = if cfg!(feature = "cuda") { 1e-3 } else { 1e-5 };
        for (i, (&x, y)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (x - y).abs() <= tol * (1. + y.abs()),
                "component {i}, {x} vs {y}"
            );
        }
    }
}

#[test]
fn future_frames_are_never_inputs_to_the_dynamics() {
    let original = data();
    let mut changed = original.iter().cloned().collect::<Vec<_>>();
    changed[0].next.observation.state = [97.];
    changed[1].observation.state = [97.];
    let alternate = replay(changed);
    let mut left = trainer(4);
    let mut right = trainer(4);
    let mut losses = Vec::new();
    for (model, samples) in [(&mut left, &original), (&mut right, &alternate)] {
        let seq = samples
            .sequence(0, 2, NonZeroUsize::new(2).unwrap())
            .unwrap();
        losses.push(model.update(&[&seq]).unwrap());
    }
    assert!((losses[0] - losses[1]).abs() < 1e-5);
    let a = left.snapshot().unwrap();
    let b = right.snapshot().unwrap();
    for (v, w) in a.parameters().iter().zip(b.parameters()) {
        assert!((v - w).abs() < 1e-5);
    }
}

#[test]
fn reject_invalid_rows_before_modifying_any_weights() {
    let mut model = trainer(7);
    let before = model.snapshot().unwrap();
    assert_eq!(model.update::<[f32; 1]>(&[]), Err(Error::EmptyBatch));
    let try_change = |edit: fn(&mut Sample<[f32; 1]>), model: &mut Trainer| {
        let mut rows = data().iter().cloned().collect::<Vec<_>>();
        edit(&mut rows[0]);
        let samples = replay(rows);
        let seq = samples
            .sequence(0, 1, NonZeroUsize::new(2).unwrap())
            .unwrap();
        model.update(&[&seq]).unwrap_err()
    };
    assert_eq!(try_change(|r| r.action = 3, &mut model), Error::ActionSlot);
    assert_eq!(
        try_change(|r| r.action = 1, &mut model),
        Error::Control(arbolearn::rl::control::Error::IllegalAction)
    );
    assert_eq!(
        try_change(|r| r.observation.state = [f32::INFINITY], &mut model),
        Error::Observation
    );
    assert_eq!(
        try_change(|r| r.next.observation.state = [9.], &mut model),
        Error::Discontinuous { lane: 0, row: 0 }
    );
    assert_eq!(
        try_change(|r| r.info.value = f64::NAN, &mut model),
        Error::ValueTarget
    );
    assert_eq!(
        try_change(|r| r.next.discount = -1., &mut model),
        Error::Returns(arbolearn::rl::returns::Error::InvalidDiscount)
    );
    assert_eq!(
        try_change(|r| r.info.policy = vec![0., 1.], &mut model),
        Error::PolicyTarget
    );
    assert_eq!(
        try_change(|r| r.next.reward = f64::MAX, &mut model),
        Error::Returns(arbolearn::rl::returns::Error::NonFinite)
    );
    assert_eq!(before.parameters(), model.snapshot().unwrap().parameters());
}

#[test]
fn resume_adam_and_continue_from_the_same_sequence() {
    let mut fit = trainer(7);
    let buffer = data();
    let items = [0, 1, 2].map(|i| {
        buffer
            .sequence(i, 1, NonZeroUsize::new(2).unwrap())
            .unwrap()
    });
    let batch = items.iter().collect::<Vec<_>>();
    fit.update(&batch).unwrap();
    let saved = fit.checkpoint().unwrap().to_bytes().unwrap();
    let checkpoint = Checkpoint::from_bytes(saved).unwrap();
    let mut resumed = trainer(10);
    resumed.restore(&checkpoint).unwrap();
    assert_eq!(
        fit.snapshot().unwrap().parameters(),
        resumed.snapshot().unwrap().parameters()
    );
    fit.update(&batch).unwrap();
    resumed.update(&batch).unwrap();
    for (v, w) in fit
        .snapshot()
        .unwrap()
        .parameters()
        .iter()
        .zip(resumed.snapshot().unwrap().parameters())
    {
        assert!((v - w).abs() < 1e-5);
    }
    let mut other = Trainer::new(
        Shape::new(1, 7, 2).unwrap(),
        &crate::default_device(),
        0.01,
        3,
    )
    .unwrap();
    assert!(other.restore(&checkpoint).is_err());
}

#[test]
fn convert_sparse_policy_targets_without_changing_slot_numbers() {
    use arbolearn::root::TrainingTargets;
    let mut row = TrainingTargets {
        policy: vec![(3, 0.75), (1, 0.25)],
        value: Some(1.),
    };
    assert_eq!(
        Target::from_search(usize::MAX, &row),
        Err(Error::Dimensions)
    );
    let label = Target::from_search(4, &row).unwrap();
    assert_eq!(label.policy, vec![0., 0.25, 0., 0.75]);
    assert_eq!(Target::from_search(3, &row), Err(Error::ActionSlot));
    row.policy[0].1 += 2e-8;
    assert!(Target::from_search(4, &row).is_ok());
    row.policy[0].1 += 1e-4;
    assert_eq!(Target::from_search(4, &row), Err(Error::PolicyTarget));
    row.policy[0].1 = 0.75;
    row.policy[1].0 = 3;
    assert_eq!(Target::from_search(4, &row), Err(Error::DuplicateSlot));
    row.value = None;
    assert_eq!(Target::from_search(4, &row), Err(Error::ValueTarget));
}

#[test]
fn units_are_checked_and_part_of_the_checkpoint() {
    let device = crate::default_device();
    let base = trainer(77);
    let make = |scale| {
        Trainer::new_with_units(
            base.shape(),
            &device,
            base.rate,
            77,
            Units {
                reward: scale,
                value: 1.,
            },
        )
    };
    for scale in [0., -1., f32::INFINITY, f32::NAN] {
        assert!(matches!(make(scale), Err(Error::InvalidUnits)));
    }
    let mut normalized = make(0.125).unwrap();
    assert!(normalized.restore(&base.checkpoint().unwrap()).is_err());
    normalized
        .restore(&make(0.125).unwrap().checkpoint().unwrap())
        .unwrap();
}

#[test]
fn exporting_units_changes_only_value_and_reward_columns_including_bias() {
    let shape = Shape::gated(1, 7, 2).unwrap();
    let device = crate::default_device();
    let units = Units {
        reward: 0.125,
        value: 3.,
    };
    let base = Trainer::new(shape, &device, 0.01, 73)
        .unwrap()
        .snapshot()
        .unwrap();
    let scaled = Trainer::new_with_units(shape, &device, 0.01, 73, units)
        .unwrap()
        .snapshot()
        .unwrap();
    let mut expected = base.parameters().to_vec();
    let [(i, o), (j, h), _] = shape.layers();
    let (rows, rest) = expected[(i + 1) * o + (j + 1) * h..].as_chunks_mut::<7>();
    assert!(rest.is_empty());
    assert_eq!(rows.len(), h + 1);
    for row in rows {
        row[2] *= units.value;
        row[3] *= units.reward;
        row[4] *= units.reward;
    }
    assert_eq!(expected, scaled.parameters());
}

#[test]
fn single_player_can_refresh_an_unlabeled_replay() {
    use arbolearn::rl::{
        BatchInput, BatchPolicy, Decision,
        training::{ReplayConfig, ReplayTrainer},
    };
    use std::convert::Infallible;

    struct Teacher;
    impl BatchPolicy<Discrete<[f32; 1], usize>> for Teacher {
        type Action = usize;
        type Info = Target;
        type Error = Infallible;
        fn act_batch(
            &mut self,
            batch: &mut [BatchInput<Discrete<[f32; 1], usize>>],
        ) -> Result<Vec<Decision<usize, Target>>, Infallible> {
            Ok(batch
                .iter()
                .map(|_| Decision {
                    action: 0,
                    info: Target {
                        policy: vec![1., 0.],
                        value: 1.,
                    },
                })
                .collect())
        }
    }

    let mut replay = ReplayTrainer::new(
        ReplayConfig {
            capacity: 4,
            batch_size: 6,
            warmup: 4,
            every: 1,
            updates: 1,
        },
        919,
    )
    .unwrap();
    replay.extend(data().iter().map(|r| Transition {
        observation: r.observation.clone(),
        action: r.action,
        next: r.next.clone(),
        info: (),
    }));
    let mut fit = trainer(910);
    let step = replay
        .update_reanalyzed_sequences(
            1,
            NonZeroUsize::new(2).unwrap(),
            &mut Teacher,
            |row| (22, &row.observation),
            |batch, decisions| {
                let labels = decisions.try_map(|d| Ok::<_, Error>(d.info))?;
                fit.update_reanalyzed(batch, &labels, None)
            },
        )
        .unwrap()
        .unwrap();
    assert!(step.is_finite() && step > 0.);
    assert_eq!(replay.pending(), 0);
}
