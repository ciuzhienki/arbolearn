//! Exercise actor, legality and all utility coordinates through training,
//! history reconstruction, snapshot export and recurrent predictions.

use super::*;
use arbolearn::{
    rl::{Replay, Step},
    root::TrainingTargets,
    utility::{GeneralSum, ZeroSum},
};
use std::num::NonZeroUsize;

type Payoff = GeneralSum<2>;
type Row = TurnSample<[f32; 1], Payoff>;

fn row(player: u8, feature: f32, actions: &[usize]) -> Discrete<Turn<[f32; 1]>, usize> {
    Discrete::new(
        Turn {
            player,
            features: [feature],
        },
        actions.to_vec(),
    )
}

fn rows() -> [Row; 2] {
    let second = row(1, 0.75, &[0, 2]);
    [
        Transition {
            observation: row(0, -0.5, &[0, 1]),
            action: 1,
            info: Target::from_search(
                3,
                &TrainingTargets {
                    policy: vec![(1, 1.)],
                    value: Some(GeneralSum([3., 5.])),
                },
            )
            .unwrap(),
            next: Step::new(second.clone(), GeneralSum([2., -1.])),
        },
        Transition {
            observation: second,
            action: 2,
            info: Target {
                policy: vec![0., 0., 1.],
                value: GeneralSum([1., 6.]),
            },
            next: Step::terminal(row(0, 1., &[]), GeneralSum([1., 6.])),
        },
    ]
}

fn replay(rows: [Row; 2]) -> Replay<Row> {
    let mut result = Replay::new(NonZeroUsize::new(2).unwrap());
    result.extend(rows);
    result
}

fn trainer<U: Utility>(seed: u64) -> Trainer<U> {
    Trainer::new_with_units(
        Shape::gated(1, 12, 3).unwrap().with_utility::<U>().unwrap(),
        &crate::default_device(),
        0.035,
        seed,
        Units {
            reward: 2.,
            value: 4.,
        },
    )
    .unwrap()
}

#[test]
fn train_both_observed_and_imagined_turns_in_fixed_coordinates() {
    let buffer = replay(rows());
    let horizon = NonZeroUsize::new(2).unwrap();
    let both = buffer.sequence(0, 2, horizon).unwrap();
    let last = buffer.sequence(1, 2, horizon).unwrap();
    let batch = [&both, &last];
    let mut fit = trainer(305);
    let first = fit.turn_learner().update(&batch).unwrap();
    for _ in 0..95 {
        fit.update_turns(&batch).unwrap();
    }
    let loss = fit.update_turns(&batch).unwrap();
    assert!(loss < 0.10 * first, "first {first}, last {loss}");
    let model = fit.snapshot().unwrap();
    let start = model
        .encode_turn(
            Turn {
                player: 0,
                features: &[-0.5],
            },
            None,
        )
        .unwrap();
    assert_eq!(start.predicted_actions(), [0, 1]);
    let (reward, discount) = start.outcome(1).unwrap();
    assert!(discount > 0.95);
    for p in 0..2 {
        assert!((reward.of(p) - rows()[0].next.reward.of(p)).abs() < 0.25);
        assert!((start.value().of(p) - rows()[0].info.value.of(p)).abs() < 0.35);
    }
    for child in [
        model.imagine(&start, 1).unwrap(),
        model
            .encode_turn(
                Turn {
                    player: 1,
                    features: &[0.75],
                },
                Some((&start, 1, GeneralSum([2., -1.]))),
            )
            .unwrap(),
    ] {
        assert_eq!(child.player(), 1);
        assert_eq!(child.predicted_actions(), [0, 2]);
        assert!(child.policy(&[0, 2]).unwrap()[1] > 0.95);
        let (payoff, discount) = child.outcome(2).unwrap();
        assert!(discount < 0.05);
        for p in 0..2 {
            let target = rows()[1].info.value.of(p);
            assert!((child.value().of(p) - target).abs() < 0.35);
            assert!((payoff.of(p) - target).abs() < 0.35);
        }
    }
}

#[test]
fn reject_wrong_actor_bad_coordinates_and_cross_utility_restore() {
    let mut fit = trainer::<Payoff>(11);
    let initial = fit.snapshot().unwrap();
    let horizon = NonZeroUsize::new(2).unwrap();
    for (edit, expected) in [
        (0, Error::Discontinuous { lane: 0, row: 0 }),
        (1, Error::Observation),
        (2, Error::ValueTarget),
        (3, Error::Returns(arbolearn::rl::returns::Error::NonFinite)),
    ] {
        let mut bad = rows();
        match edit {
            0 => bad[0].next.observation.state.player = 0,
            1 => bad[1].observation.state.player = 2,
            2 => bad[1].info.value.0[1] = f64::INFINITY,
            _ => bad[1].next.reward.0[1] = f64::NAN,
        }
        let buffer = replay(bad);
        let sequence = buffer.sequence(0, 2, horizon).unwrap();
        assert_eq!(fit.update_turns(&[&sequence]), Err(expected));
    }
    assert_eq!(fit.snapshot().unwrap().parameters(), initial.parameters());
    let buffer = replay(rows());
    let sequence = buffer.sequence(0, 2, horizon).unwrap();
    fit.update_turns(&[&sequence]).unwrap();
    let saved = fit.checkpoint().unwrap();
    let mut other = trainer::<ZeroSum>(77);
    let before = other.snapshot().unwrap();
    assert!(other.restore(&saved).is_err());
    assert_eq!(other.snapshot().unwrap().parameters(), before.parameters());
    let mut resumed = trainer::<Payoff>(129);
    resumed.restore(&saved).unwrap();
    resumed.update_turns(&[&sequence]).unwrap();
    fit.update_turns(&[&sequence]).unwrap();
    for (x, y) in fit
        .snapshot()
        .unwrap()
        .parameters()
        .iter()
        .zip(resumed.snapshot().unwrap().parameters())
    {
        assert!((x - y).abs() < 1e-5);
    }
}

#[test]
fn importance_factors_correct_whole_windows_even_across_replicas() {
    let buffer = replay(rows());
    let horizon = NonZeroUsize::new(2).unwrap();
    let both = buffer.sequence(0, 2, horizon).unwrap();
    let last = buffer.sequence(1, 2, horizon).unwrap();
    let batch = [&both, &last];
    let mut fit = trainer(413);
    let mut expected = trainer(413);
    let initial = fit.snapshot().unwrap();
    for ws in [
        &[1.][..],
        &[0., 0.],
        &[0., -1.],
        &[1., f64::NAN],
        &[f64::MAX, 1.],
        &[f64::from(f32::from_bits(1)), 1.],
    ] {
        assert_eq!(
            fit.update_weighted_turns(&batch, ws),
            Err(Error::SampleWeight)
        );
    }
    assert_eq!(fit.snapshot().unwrap().parameters(), initial.parameters());
    fit.set_replicas(&[crate::default_device()]);
    // The first replica gets weight zero. The second window has one
    // supervised step and includes the first row as real feedback.
    let loss = fit.update_weighted_turns(&batch, &[0., 2.]).unwrap();
    let single = expected.update_turns(&[&last]).unwrap();
    assert!((loss - single).abs() < 1e-5, "{loss} vs {single}");
    for (a, b) in fit
        .snapshot()
        .unwrap()
        .parameters()
        .iter()
        .zip(expected.snapshot().unwrap().parameters())
    {
        assert!((a - b).abs() < 1e-5);
    }
    let mut fresh = trainer(413);
    let halved = fresh.update_weighted_turns(&[&last], &[0.5]).unwrap();
    assert!((halved - single * 0.5).abs() < 1e-5);
}

#[test]
fn fresh_priority_targets_match_recorded_training_across_replicas() {
    use arbolearn::rl::{
        BatchInput, BatchPolicy, Decision,
        training::{PrioritizedTrainer, ReplayConfig},
    };
    use std::{convert::Infallible, num::NonZeroU64};

    // This teacher deliberately chooses a different action from the logs.
    // Only its policy and value are training targets.
    struct Teacher;
    impl BatchPolicy<usize> for Teacher {
        type Action = usize;
        type Info = Target<Payoff>;
        type Error = Infallible;

        fn act_batch(
            &mut self,
            batch: &mut [BatchInput<usize>],
        ) -> Result<Vec<Decision<usize, Self::Info>>, Infallible> {
            assert_eq!(batch.len(), 2);
            let reference = rows();
            Ok(batch
                .iter_mut()
                .map(|input| {
                    let index = *input.parts().0;
                    let mut info = reference[index].info.clone();
                    info.policy = vec![1., 0., 0.];
                    Decision { action: 0, info }
                })
                .collect())
        }
    }
    let mut replay = PrioritizedTrainer::new(
        ReplayConfig {
            capacity: 2,
            batch_size: 12,
            warmup: 2,
            every: 2,
            updates: 2,
        },
        918,
    )
    .unwrap();
    let mut recorded = rows();
    for (index, row) in recorded.iter_mut().enumerate() {
        replay.push(
            Transition {
                observation: row.observation.clone(),
                action: row.action,
                next: row.next.clone(),
                info: index,
            },
            NonZeroU64::new(index as u64 + 1).unwrap(),
        );
        row.info.policy = vec![1., 0., 0.];
    }
    let reference = self::replay(recorded);
    let mut fit = trainer::<Payoff>(413);
    let mut expected = trainer::<Payoff>(413);
    for learner in [&mut fit, &mut expected] {
        learner.set_replicas(&[crate::default_device()]);
    }
    let length = NonZeroUsize::new(2).unwrap();
    let mut teacher = Teacher;
    for _ in 0..2 {
        replay
            .update_reanalyzed_sequences(
                1,
                length,
                &mut teacher,
                |row| (14, &row.info),
                |samples, labels, _| {
                    let batch = samples.iter().map(|s| s.row).collect::<Vec<_>>();
                    let weights = samples.iter().map(|s| s.uniform_weight).collect::<Vec<_>>();
                    let correct = samples
                        .iter()
                        .map(|s| reference.sequence(s.index, 1, length).unwrap())
                        .collect::<Vec<_>>();
                    let actual = labels.try_map(|d| Ok::<_, Error>(d.info))?;
                    let before = fit.snapshot()?;
                    assert_eq!(
                        fit.update_reanalyzed_turns(&batch[1..], &actual, None),
                        Err(Error::Dimensions)
                    );
                    let mut swapped = batch.clone();
                    let other = batch
                        .iter()
                        .position(|s| s.start() != batch[0].start())
                        .unwrap();
                    swapped.swap(0, other);
                    assert_eq!(
                        fit.update_reanalyzed_turns(&swapped, &actual, None),
                        Err(Error::Dimensions)
                    );
                    assert_eq!(fit.snapshot()?.parameters(), before.parameters());
                    let loss = fit.update_reanalyzed_turns(&batch, &actual, Some(&weights))?;
                    let target = expected
                        .update_weighted_turns(&correct.iter().collect::<Vec<_>>(), &weights)?;
                    assert!((loss - target).abs() < 1e-5);
                    Ok::<_, Error>(())
                },
            )
            .unwrap()
            .unwrap();
        for (x, y) in fit
            .snapshot()
            .unwrap()
            .parameters()
            .iter()
            .zip(expected.snapshot().unwrap().parameters())
        {
            assert!((x - y).abs() < 1e-5);
        }
    }
}
