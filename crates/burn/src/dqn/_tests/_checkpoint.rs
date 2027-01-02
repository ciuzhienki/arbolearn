use super::*;

#[test]
fn restored_model_adam_and_target_network_continue_on_the_same_step() {
    for rule in [Rule::Dqn, Rule::Double] {
        check_resume(rule);
    }
}

fn check_resume(rule: Rule) {
    let d = device();
    let config = DqnConfig {
        rule,
        sync_every: 3,
        learning_rate: 0.01,
        ..DqnConfig::default()
    };
    let create = |seed| Dqn::new(Mlp::new(1, 8, 3, &d, seed).unwrap(), &d, config).unwrap();
    let mut source = create(17);
    let mut resumed = create(3);
    source.update(&[&row()]).unwrap();
    let directory = std::env::temp_dir().join(format!("arbolearn-learner-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("checkpoint");
    source.checkpoint().unwrap().save(&path).unwrap();
    source.update(&[&row()]).unwrap();
    let original = source.checkpoint().unwrap();
    original.save(&path).unwrap();
    let saved = crate::Checkpoint::load(&path).unwrap();
    let copy = saved.clone();
    let size = path.metadata().unwrap().len();
    let bytes = burn_pack::Bytes::from_file(&path, size, 0);
    let from_buffer = crate::Checkpoint::from_bytes(bytes).unwrap();

    // Rotate the same path before any tensor in the loaded record is used.
    // A different model at the same step can look perfectly compatible.
    let mut replacement = create(42);
    replacement.update(&[&row()]).unwrap();
    replacement.update(&[&row()]).unwrap();
    replacement.checkpoint().unwrap().save(&path).unwrap();
    let result = resumed.restore(&saved);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
    result.unwrap();
    let expected = original.to_bytes().unwrap();
    assert_eq!(copy.to_bytes().unwrap(), expected);
    assert_eq!(from_buffer.to_bytes().unwrap(), expected);
    assert_eq!(resumed.updates(), 2);
    let observation = row().observation;
    let predict = |a: &Dqn<Mlp>| {
        a.policy(EpsilonGreedy::GREEDY)
            .values(&[&observation])
            .unwrap()
    };
    assert_eq!(predict(&source), predict(&resumed));
    assert_eq!(
        resumed.targets(&[&row()]).unwrap(),
        source.targets(&[&row()]).unwrap()
    );
    for reward in [-1.5, 1.0, 3.0] {
        let mut item = row();
        item.next.reward = reward;
        let result = source.update(&[&item]).unwrap();
        assert_eq!(result, resumed.update(&[&item]).unwrap());
        assert_eq!(result.synced, result.step == 3);
        assert_eq!(predict(&source), predict(&resumed));
    }
}

#[cfg(feature = "cpu")]
#[test]
fn reject_an_unrestorable_adam_precision_before_saving() -> Result<(), Box<dyn std::error::Error>> {
    use burn::backend::DType;

    #[derive(Module, Debug)]
    struct Mixed {
        weights: Param<Tensor<2>>,
    }
    impl Network for Mixed {
        fn inputs(&self) -> usize {
            1
        }
        fn outputs(&self) -> usize {
            3
        }
        fn forward(&self, x: Tensor<2>) -> Tensor<2> {
            x * self.weights.val().cast(DType::F32)
        }
    }

    let d = device();
    for dtype in [DType::F16, DType::F64] {
        let weights = Tensor::<2>::from_data([[1_f32, 2., 3.]], &d).cast(dtype);
        let model = Mixed {
            weights: Param::from_tensor(weights),
        };
        let mut source = Dqn::new(model, &d, DqnConfig::default())?;
        // The initial record has no moments. Only trained slots need to
        // match the default precision used by Burn's optimizer reader.
        let fresh = source.checkpoint()?;
        source.restore(&fresh)?;
        source.update(&[&row()])?;
        assert!(matches!(
            source.checkpoint(),
            Err(crate::RecordError::Validation(_))
        ));
        assert_eq!(source.updates(), 1);
    }
    Ok(())
}

#[test]
fn fresh_weights_round_trip_and_incompatible_settings_never_partially_restore() {
    let d = device();
    let init = |hidden, seed, config| {
        Dqn::new(Mlp::new(1, hidden, 3, &d, seed).unwrap(), &d, config).unwrap()
    };
    let config = DqnConfig::default();
    let source = init(8, 72, config);
    let bytes = source.checkpoint().unwrap().to_bytes().unwrap();
    let checkpoint = crate::Checkpoint::from_bytes(bytes.clone()).unwrap();
    let mut resumed = init(8, 42, config);
    resumed.restore(&checkpoint).unwrap();
    let predict = |agent: &Dqn<Mlp>| {
        agent
            .policy(EpsilonGreedy::GREEDY)
            .values(&[&row().observation])
            .unwrap()
    };
    assert_eq!(predict(&source), predict(&resumed));
    for mut bad in [
        init(9, 10, config),
        init(
            8,
            9,
            DqnConfig {
                gamma: 0.3,
                ..config
            },
        ),
        init(
            8,
            9,
            DqnConfig {
                rule: Rule::Dqn,
                ..config
            },
        ),
        init(
            8,
            9,
            DqnConfig {
                learning_rate: 0.05,
                ..config
            },
        ),
        init(
            8,
            9,
            DqnConfig {
                sync_every: 3,
                ..config
            },
        ),
    ] {
        let before = predict(&bad);
        assert!(bad.restore(&checkpoint).is_err());
        assert_eq!(predict(&bad), before);
    }
    for cut in [0, 4, bytes.len() / 2] {
        let short = burn_pack::Bytes::from_bytes_vec(bytes[..cut].to_vec());
        assert!(crate::Checkpoint::from_bytes(short).is_err());
    }
}
