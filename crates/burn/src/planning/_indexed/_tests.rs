use super::*;
use crate::{Mlp, default_device};

#[test]
fn reserve_paired_observations_with_one_set_of_labels() {
    let batch = Encoded::allocate(7, Some(7), 5, 3, 2).unwrap();
    assert!(batch.features.capacity() >= 14 * 5);
    assert_eq!(batch.illegal, [true; 7 * 3]);
    assert!(batch.probabilities.capacity() >= 7 * 3);
    assert!(batch.values.capacity() >= 7 * 2);
    assert!(batch.features.is_empty() && batch.probabilities.is_empty() && batch.values.is_empty());

    for (n, separate, inputs, actions) in [
        (2, Some(1), 5, 3),
        (usize::MAX, Some(usize::MAX), 1, 1),
        (2, Some(2), usize::MAX / 3, 3),
        (2, None, 5, usize::MAX),
    ] {
        assert!(matches!(
            Encoded::allocate(n, separate, inputs, actions, 2),
            Err(Error::Dimensions)
        ));
    }
}

#[test]
fn invalid_slots_values_and_probabilities_leave_model_unchanged() {
    let d = default_device();
    let create = |n| PolicyValue::indexed(Mlp::new(1, 4, 5, &d, 42).unwrap(), n, &d, 0.01);
    for n in [0, 5, 6] {
        assert_eq!(create(n).err(), Some(Error::Dimensions));
    }
    let mut learner = create(2).unwrap();
    learner.set_replicas(std::slice::from_ref(&d));
    let record = Target {
        position: Position {
            features: &[1.0],
            legal: &[1, 2],
        },
        policy: &[0.0, 0.25, 0.75],
        value: &[0.5, -0.5],
    };
    let predict = |m: &PolicyValue<Mlp>| m.evaluator().predict_indexed(&[record.position]).unwrap();
    let before = predict(&learner);
    assert_eq!(learner.update_indexed(&[]), Err(Error::EmptyBatch));
    assert_eq!(
        learner.update_indexed_with_rate(&[&record], f64::NAN),
        Err(Error::InvalidRate)
    );
    for position in [
        Position {
            features: &[],
            ..record.position
        },
        Position {
            features: &[f32::NAN],
            ..record.position
        },
        Position {
            legal: &[],
            ..record.position
        },
        Position {
            legal: &[1, 1],
            ..record.position
        },
        Position {
            legal: &[3],
            ..record.position
        },
    ] {
        let err = learner
            .evaluator()
            .predict_indexed(&[position])
            .unwrap_err();
        assert_eq!(
            learner.update_indexed(&[&record, &Target { position, ..record }]),
            Err(err)
        );
    }
    for policy in [
        &[0.5, 0.5][..],
        &[0.5, 0.5, 0.0],
        &[0.0, 0.3, 0.3],
        &[0.0, -0.1, 1.1],
        &[0.0, f64::NAN, 0.5],
    ] {
        assert_eq!(
            learner.update_indexed(&[&record, &Target { policy, ..record }]),
            Err(Error::PolicyTarget)
        );
    }
    for value in [&[1.0][..], &[f64::NAN, 0.0], &[f64::MAX, 0.0]] {
        assert_eq!(
            learner.update_indexed(&[&record, &Target { value, ..record }]),
            Err(Error::ValueTarget)
        );
    }
    assert_eq!(predict(&learner), before);
}

#[test]
fn independent_value_inputs_match_the_loss_on_their_own_rows() {
    let d = default_device();
    let create = || PolicyValue::indexed(Mlp::new(1, 8, 3, &d, 5).unwrap(), 1, &d, 0.01).unwrap();
    let mut model = create();
    let start = Position {
        features: &[0.25],
        legal: &[0, 1],
    };
    let end = Position {
        features: &[-0.75],
        ..start
    };
    let pred = model.evaluator().predict_indexed(&[start, end]).unwrap();
    let record = Target {
        position: start,
        policy: &[1., 0.],
        value: &[0.8],
    };
    assert_eq!(
        model.update_indexed_pairs(&[&record], &[]),
        Err(Error::Dimensions)
    );
    assert_eq!(
        model.update_indexed_pairs(&[&record], &[&[f32::NAN]]),
        Err(Error::Observation)
    );
    assert_eq!(
        model.update_indexed_pairs(&[&record], &[&[0., 1.]]),
        Err(Error::Observation)
    );
    let loss = model
        .update_indexed_pairs(&[&record], &[end.features])
        .unwrap();
    let expected = -pred[0].policy[0].ln() + (pred[1].value[0] - 0.8).powi(2);
    assert!((f64::from(loss) - expected).abs() < 2e-5);
    let mut joint = create();
    let mut paired = create();
    let a = joint.update_indexed(&[&record]).unwrap();
    let b = paired
        .update_indexed_pairs(&[&record], &[start.features])
        .unwrap();
    assert!((a - b).abs() < 2e-5);
    let a = joint.model().export().unwrap();
    let b = paired.model().export().unwrap();
    assert!(
        a.data
            .into_iter()
            .zip(b.data)
            .all(|(x, y)| (x - y).abs() < 1e-5)
    );
}

#[test]
fn fixed_batch_splits_and_repeats_only_real_inputs() {
    let d = default_device();
    let model = Mlp::new(2, 4, 3, &d, 11).unwrap();
    let agent = PolicyValue::indexed(model, 1, &d, 0.01).unwrap();
    for size in [0, i32::MAX as usize / 3 + 1, usize::MAX] {
        assert_eq!(
            agent.evaluator().with_batch_size(size).err(),
            Some(Error::Dimensions)
        );
    }
    let mut eval = agent.evaluator().with_batch_size(3).unwrap();
    eval.head.infer = |_, x, _| {
        assert_eq!(x.len(), 6);
        let (pairs, _) = x.as_chunks::<2>();
        assert!(pairs.iter().all(|[a, b]| *a >= 1. && *b == -*a));
        Ok(pairs.iter().flat_map(|&[a, b]| [a, b, a]).collect())
    };
    let inputs = (1..=8).map(|i| [i as f32, -(i as f32)]).collect::<Vec<_>>();
    let rows = inputs
        .iter()
        .map(|features| Position {
            features,
            legal: &[1, 0],
        })
        .collect::<Vec<_>>();
    for n in 0..=rows.len() {
        let result = eval.predict_indexed(&rows[..n]).unwrap();
        assert_eq!(result.len(), n);
        for (i, y) in result.iter().enumerate() {
            assert_eq!(y.value, [1. + i as f64]);
            assert!(y.policy[0] > y.policy[1]);
        }
    }
    eval.head.infer = |_, _, _| Ok(vec![0.; 8]);
    assert_eq!(eval.predict_indexed(&rows[..1]), Err(Error::Output));
}

#[test]
fn prepared_sequences_validate_before_update_and_discard_nonfinite_trials() {
    let device = default_device();
    let make = |players| {
        let model = Mlp::new(1, 8, 5, &device, 71).unwrap();
        PolicyValue::indexed(model, players, &device, 0.01).unwrap()
    };
    let mut a = make(2);
    let mut b = make(2);
    let row = Target {
        position: Position {
            features: &[1.],
            legal: &[1, 2],
        },
        policy: &[0., 0.4, 0.6],
        value: &[0.25, 0.5],
    };
    let extreme = Target {
        value: &[f64::from(f32::MAX), 0.],
        ..row
    };
    assert_eq!(a.prepare_indexed(&[], None).err(), Some(Error::EmptyBatch));
    assert_eq!(
        a.prepare_indexed(&[&row], Some(&[])).err(),
        Some(Error::Dimensions)
    );
    let pair = a.prepare_indexed(&[&row], Some(&[&[0.2]])).unwrap();
    let normal = a.prepare_indexed(&[&row], None).unwrap();
    let bad = a.prepare_indexed(&[&extreme], None).unwrap();
    assert_eq!(make(1).update_prepared(&pair), Err(Error::Dimensions));
    for _ in 0..2 {
        let first = a.update_prepared(&pair).unwrap();
        let expected = b.update_indexed_pairs(&[&row], &[&[0.2]]).unwrap();
        assert!((first - expected).abs() < 1e-6);
        let unchanged = a.model().export().unwrap();
        assert_eq!(a.fit_prepared([&normal, &bad]), Err(Error::NonFiniteLoss));
        assert_eq!(a.model().export().unwrap(), unchanged);
        let actual = a.fit_prepared([&normal]).unwrap();
        assert!((actual[0] - b.update_indexed(&[&row]).unwrap()).abs() < 1e-6);
        assert_eq!(a.model().export().unwrap(), b.model().export().unwrap());
    }
}
