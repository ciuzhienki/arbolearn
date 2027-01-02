use super::*;
use arbolearn::rl::{control::Recorded, training::Learner};

#[test]
fn borrowed_and_exploratory_labels_preserve_the_supervised_optimizer_step() {
    let row = row();
    let mut recorded = Transition {
        observation: row.observation.clone(),
        action: 2,
        next: row.next.clone(),
        info: Recorded {
            targets: row.info.clone(),
            probability: 0.08,
        },
    };
    let borrowed = (&row.observation, &row.info);
    let mut original = agent();
    let mut collect = agent();
    let mut labels = agent();
    for _ in 0..3 {
        let a = original.update(&[&row]).unwrap();
        let b = Learner::update(&mut collect, &[&recorded]).unwrap();
        let c = labels.update_targets(&[borrowed], None).unwrap();
        assert!((a - b).abs() < 1e-6);
        assert!((a - c).abs() < 1e-6);
    }
    recorded.action = 0;
    assert!(matches!(
        collect.update_recorded(&[&recorded]),
        Err(Error::Control(arbolearn::rl::control::Error::IllegalAction))
    ));
    for check in [collect, labels] {
        let predict =
            |m: &PolicyValue<Scores, Code>| m.evaluator().predict(&[&Turn::Decision]).unwrap();
        let a = predict(&original);
        let b = predict(&check);
        assert_eq!(a[0].priors, b[0].priors);
        assert_eq!(a[0].value, b[0].value);
    }
}

#[test]
fn separate_values_replace_absent_root_labels_only_when_aligned() {
    let row = row();
    let mut targets = row.info;
    targets.value = None;
    let mut student = agent();
    let batch = [(&row.observation, &targets)];
    assert_eq!(
        student.update_targets(&batch, None),
        Err(Error::ValueTarget)
    );
    assert_eq!(
        student.update_targets(&batch, Some(&[])),
        Err(Error::Dimensions)
    );
    let values = [(&Turn::Decision, ZeroSum(1.))];
    assert!(
        student
            .update_targets(&batch, Some(&values))
            .unwrap()
            .is_finite()
    );
    targets.policy = vec![(0, 1.)];
    assert_eq!(
        student.update_targets(&[(&row.observation, &targets)], Some(&values)),
        Err(Error::PolicyTarget)
    );
}

#[test]
fn prepared_targets_include_uneven_replica_partitions_and_reuse_optimizer_state() {
    for replicated in [false, true] {
        let mut reference = agent();
        let mut trained = agent();
        if replicated {
            for model in [&mut reference, &mut trained] {
                model.set_replicas(&[default_device()]);
            }
        }
        let sample = row();
        let mut other = row();
        other.info.policy = vec![(2, 1.)];
        let a = (&sample.observation, &sample.info);
        let b = (&other.observation, &other.info);
        let policy = [a, a, b];
        let values = [
            (&Turn::Decision, ZeroSum(1.)),
            (&Turn::First, ZeroSum(0.)),
            (&Turn::Decision, ZeroSum(-1.)),
        ];
        let batch = reference.prepare_targets(&policy, Some(&values)).unwrap();
        assert_eq!(batch.rows(), 3);
        assert_eq!(
            trained.prepare_targets(&[], None).err(),
            Some(Error::EmptyBatch)
        );
        assert_eq!(
            trained.prepare_targets(&policy, Some(&[])).err(),
            Some(Error::Dimensions)
        );
        assert_eq!(trained.fit_prepared([]), Err(Error::EmptyBatch));
        assert_eq!(
            trained.update_prepared_with_rate(&batch, 0.),
            Err(Error::InvalidRate)
        );
        let before = trained.evaluator();
        for _ in 0..2 {
            let single = trained.update_prepared(&batch).unwrap();
            let expected = reference.update_targets(&policy, Some(&values)).unwrap();
            assert!((expected - single).abs() < 2e-6);
            let results = trained.fit_prepared([&batch, &batch]).unwrap();
            assert_eq!(results.len(), 2);
            for loss in results {
                let expected = reference.update_targets(&policy, Some(&values)).unwrap();
                assert!((expected - loss).abs() < 2e-6);
            }
        }
        let positions = [&Turn::Decision, &Turn::First];
        let after = trained.evaluator().predict(&positions).unwrap();
        assert_eq!(after, reference.evaluator().predict(&positions).unwrap());
        assert_ne!(after, before.predict(&positions).unwrap());
        if replicated {
            trained.set_replicas(&[]);
            assert_eq!(trained.update_prepared(&batch), Err(Error::Dimensions));
        }
    }
}
