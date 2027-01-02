use super::*;

#[test]
fn mover_head_changes_coordinates_only_when_the_actor_changes() {
    let d = default_device();
    let make = || Scores {
        weights: Param::from_tensor(Tensor::from_data(
            [[1000.0, 0.0, 3.0f32.ln(), 0.0, 0.25]],
            &d,
        )),
    };
    let mut agent = PolicyValue::for_mover(make(), Code, &d, 0.01).unwrap();
    let network = agent.evaluator();
    let mut extra = Turn::Again;
    extra.play(2);
    let batch = network
        .predict(&[
            &Turn::First,
            &Turn::Again,
            &extra,
            &Turn::Chance,
            &Turn::Terminal,
        ])
        .unwrap();
    assert_eq!(
        batch.iter().map(|e| e.value.0).collect::<Vec<_>>(),
        [0.25, -0.25, -0.25, 0.25, -1.0]
    );
    assert_eq!(batch[3].priors, [0.8, 0.2]);
    assert_eq!(
        network.predict(&[&Turn::BadPlayer]).err(),
        Some(Error::Observation)
    );
    let mut first = row();
    first.observation.state = Turn::First;
    first.info.value = Some(ZeroSum(0.25));
    let mut other = row();
    other.info.value = Some(ZeroSum(-0.25));
    let loss = agent.update(&[&first, &other]).unwrap();
    let expected = -0.6 * 0.25_f32.ln() - 0.4 * 0.75_f32.ln();
    assert!((loss - expected).abs() < 1e-5);
    let bytes = agent.checkpoint().unwrap().to_bytes().unwrap();
    let record = crate::Checkpoint::from_bytes(bytes).unwrap();
    // Both heads have four logits and one value. Only the coordinate
    // convention distinguishes these learners in the checkpoint.
    let mut fixed = PolicyValue::indexed(make(), 1, &d, 0.01).unwrap();
    assert!(fixed.restore(&record).is_err());
    let mut restored = PolicyValue::for_mover(make(), Code, &d, 0.01).unwrap();
    let fixed_bytes = fixed.checkpoint().unwrap().to_bytes().unwrap();
    let fixed_record = crate::Checkpoint::from_bytes(fixed_bytes).unwrap();
    assert!(restored.restore(&fixed_record).is_err());
    restored.restore(&record).unwrap();
    let value = restored.evaluator().predict(&[&Turn::Decision]).unwrap()[0].value;
    assert!((value.0 + 0.25).abs() < 1e-6);

    // Change both targets so a fresh optimizer gives a different step.
    first.info.policy = vec![(2, 1.)];
    first.info.value = Some(ZeroSum(-0.5));
    assert_eq!(
        agent.update(&[&first]).unwrap(),
        restored.update(&[&first]).unwrap()
    );
    assert_eq!(
        agent.model().weights.val().into_data(),
        restored.model().weights.val().into_data()
    );
}

#[test]
fn a_separate_value_uses_its_own_actor_and_features() {
    let d = default_device();
    let build = || {
        let network = Scores {
            weights: Param::from_tensor(Tensor::from_data([[0., 0., 0., 0., 0.25]], &d)),
        };
        PolicyValue::for_mover(network, Code, &d, 0.01).unwrap()
    };
    let mut agent = build();
    let mut example = row();
    example.info.value = None;
    let obs = [&example.observation];
    let decisions = [arbolearn::rl::Decision {
        action: example.action,
        info: example.info,
    }];
    let update = |agent: &mut PolicyValue<Scores, Code>, samples: &[ValueSample<'_, Turn>]| {
        agent.update_decisions_with_values(&obs, &decisions, samples)
    };
    assert_eq!(update(&mut agent, &[]), Err(Error::Dimensions));
    for s in [Turn::BadPlayer, Turn::Terminal, Turn::Chance] {
        assert_eq!(
            update(&mut agent, &[(&s, ZeroSum(0.))]),
            Err(Error::ValueTarget)
        );
    }
    assert_eq!(
        update(&mut agent, &[(&Turn::BadInput, ZeroSum(0.))]),
        Err(Error::Observation)
    );
    assert_eq!(
        update(&mut agent, &[(&Turn::First, ZeroSum(f64::NAN))]),
        Err(Error::ValueTarget)
    );
    for (state, error) in [(Turn::First, 0.), (Turn::Decision, 0.25)] {
        let loss = update(&mut build(), &[(&state, ZeroSum(0.25))]).unwrap();
        assert!((loss - 2_f32.ln() - error).abs() < 1e-5);
    }
}

#[cfg(feature = "cpu-fast")]
#[test]
fn packed_model_keeps_the_actor_chance_distribution_and_terminal_payoff() {
    use crate::{ResidualConfig, ResidualNet};
    let device = Device::flex();
    let config = ResidualConfig {
        image: [1; 3],
        width: 3,
        blocks: 1,
        actions: 3,
        values: 1,
    };
    let model = ResidualNet::new(config, &device, 89).unwrap();
    let learner = PolicyValue::for_mover(model, Code, &device, 0.002).unwrap();
    let states = [&Turn::First, &Turn::Chance, &Turn::Terminal, &Turn::Again];
    let snapshot = learner.evaluator();
    let expected = snapshot.predict(&states).unwrap();
    let mut packed = snapshot.prepare_cpu().unwrap();
    let mut actual = Vec::new();
    packed.evaluate(&states, &mut actual);
    assert_eq!(packed.last_error(), None);
    assert_eq!(actual.len(), states.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.actions, b.actions);
        assert_eq!(a.priors.len(), b.priors.len());
        assert!(
            a.priors
                .iter()
                .zip(b.priors)
                .all(|(x, y)| (*x - y).abs() < 2e-5)
        );
        assert!((a.value.0 - b.value.0).abs() < 2e-5);
    }
    assert_eq!(actual[0].value.0, -actual[3].value.0);
    assert_eq!(actual[1].priors, vec![0.8, 0.2]);
    assert_eq!(actual[2].value, ZeroSum(-1.));
}

#[test]
fn fixed_batch_keeps_terminal_chance_and_decision_order() {
    let eval = agent().evaluator().with_batch_size(2).unwrap();
    let test = [
        &Turn::Terminal,
        &Turn::Chance,
        &Turn::Decision,
        &Turn::Terminal,
        &Turn::Decision,
    ];
    let result = eval.predict(&test).unwrap();
    assert_eq!(result.len(), test.len());
    assert_eq!(result[0].value, ZeroSum(-1.));
    assert_eq!(result[1].priors, [0.8, 0.2]);
    assert_eq!(result[2].actions, [2, 1]);
    assert_eq!(result[3].value, ZeroSum(-1.));
    assert_eq!(result[4].priors, result[2].priors);
    assert_eq!(
        eval.predict(&[&Turn::BadInput]).err(),
        Some(Error::Observation)
    );
}

#[test]
fn mixed_search_values_use_each_observations_mover() {
    let d = default_device();
    let network = Scores {
        weights: Param::from_tensor(Tensor::from_data([[1000., 0., 0., 0., 0.25]], &d)),
    };
    let mut agent = PolicyValue::for_mover(network, Code, &d, 0.01).unwrap();
    let mut sample = row();
    sample.info.value = Some(ZeroSum(0.5));
    let rows = [(&sample.observation, &sample.info)];
    let values = [(&Turn::First, ZeroSum(0.5))];
    let encoded = agent.mixed_targets(&rows, &values, 0.75).unwrap();
    assert_eq!(encoded.root_values.unwrap().labels, [-0.5]);
    assert_eq!(encoded.values, [0.5]);
    let batch = agent.prepare_mixed_targets(&rows, &values, 0.75).unwrap();
    let expected = 2_f32.ln() + 0.75 * 0.75 * 0.75 + 0.25 * 0.25 * 0.25;
    assert!((agent.update_prepared(&batch).unwrap() - expected).abs() < 2e-6);

    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    {
        let config = crate::ResidualConfig {
            image: [1; 3],
            width: 2,
            blocks: 1,
            actions: 3,
            values: 1,
        };
        let model = crate::ResidualNet::new(config, &d, 77).unwrap();
        let packed = PolicyValue::for_mover(model, Code, &d, 0.01).unwrap();
        let mut plan = packed.distillation();
        plan.push_mixed_targets(&rows, &values, 0.75).unwrap();
        assert!(plan.push_mixed_targets(&rows, &[], 0.75).is_err());
        assert_eq!(plan.steps(), 1);
    }
    sample.info.value = None;
    let missing = [(&sample.observation, &sample.info)];
    assert!(matches!(
        agent.prepare_mixed_targets(&missing, &values, 0.75),
        Err(Error::ValueTarget)
    ));
    // Purely separate supervision continues to ignore absent root values.
    assert!(agent.prepare_targets(&missing, Some(&values)).is_ok());
}
