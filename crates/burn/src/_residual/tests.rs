mod heads;

use super::*;
use crate::planning::{Position, Target};
use crate::{Checkpoint, PolicyValue, default_device};

#[test]
fn nvrtc_preserves_the_original_single_precision_coefficients() {
    let source = cuda_training_source();
    for (name, literal) in [
        ("ADAM_BETA1", "0.9f"),
        ("ADAM_BETA2", "0.999f"),
        ("RESIDUAL_SCALE", "0.5f"),
    ] {
        let define = format!("#define {name} {literal}");
        assert_eq!(source.lines().filter(|&line| line == define).count(), 1);
    }
}

fn config() -> ResidualConfig {
    ResidualConfig {
        image: [2, 3, 2],
        width: 2,
        blocks: 1,
        actions: 3,
        values: 1,
    }
}

#[test]
fn a_shift_and_a_channel_swap_use_the_expected_pixels() {
    let device = default_device();
    let c = config();
    assert_eq!(c.parameters(), Ok(156));
    let mut weights = vec![0.; 156];
    // Channel 0 sees the neighbor to the right in channel 1, with zeros at the edge. Channel 1 sees the current pixel in channel 0.
    weights[9 + 5] = 1.;
    weights[18 + 4] = 1.;
    // First convolution is the identity. The second swaps the channels and negates the second output.
    weights[36 + 4] = 1.;
    weights[36 + 27 + 4] = 1.;
    weights[72 + 9 + 4] = 1.;
    weights[72 + 18 + 4] = -1.;
    weights[108] = 1.;
    weights[108 + 3 * 3 + 1] = 1.;
    weights[108 + 8 * 3 + 2] = 1.;
    weights[155] = 0.0625;
    let net = ResidualNet::from_weights(c, &weights, &device).unwrap();
    assert_eq!(net.config(), c);
    assert_eq!(net.export().unwrap(), weights);
    let mut pixels = vec![1., 2., 3., 4., -1., 0., 5., 6., 7., 8., 9., 10.];
    pixels.extend([0.; 12]);
    let input = crate::_network::matrix(pixels, net.inputs(), &device);
    let output = read(net.forward(input.clone())).unwrap();
    let explicit = read(net.with_reduction_heads().forward(input)).unwrap();
    assert!(
        explicit
            .iter()
            .zip(&output)
            .all(|(a, b)| (a - b).abs() < 2e-6)
    );
    assert_eq!(&output[..3], &[4.5, 3., 13.5]);
    assert!((output[3] - (9_f32 / 16.).tanh()).abs() < 2e-6);
    assert_eq!(&output[4..], &[0.; 4]);
}

#[test]
fn check_shape_before_loading_a_device_buffer() {
    let c = config();
    let device = default_device();
    for bad in [
        ResidualConfig {
            width: usize::MAX,
            ..c
        },
        ResidualConfig {
            blocks: usize::MAX,
            ..c
        },
        ResidualConfig {
            image: [u16::MAX as usize; 3],
            ..c
        },
        ResidualConfig { values: 0, ..c },
        ResidualConfig { actions: 0, ..c },
    ] {
        assert_eq!(bad.parameters(), Err(Error::Dimensions));
        assert_eq!(
            ResidualNet::new(bad, &device, 1).unwrap_err(),
            Error::Dimensions
        );
    }
    assert_eq!(
        ResidualNet::from_weights(c, &[0.], &device).unwrap_err(),
        Error::Dimensions
    );
    assert_eq!(
        ResidualNet::from_weights(c, &[f32::NAN; 156], &device).unwrap_err(),
        Error::Output
    );
    let simple = ResidualConfig { blocks: 0, ..c };
    assert_eq!(simple.parameters(), Ok(84));
    let a = ResidualNet::new(simple, &device, 42).unwrap();
    let b = ResidualNet::new(simple, &device, 42).unwrap();
    assert_eq!(a.export().unwrap(), b.export().unwrap());
    // Misreading a policy logit as a second value would pass all flat dimension checks.
    assert!(matches!(
        PolicyValue::indexed(a, 2, &device, 0.001),
        Err(Error::Dimensions)
    ));
}

#[test]
fn update_restore_and_detect_an_equal_width_layout_mismatch() {
    let config = ResidualConfig {
        width: 4,
        ..config()
    };
    let device = default_device();
    let build = |c, seed| {
        let model = ResidualNet::new(c, &device, seed).unwrap();
        PolicyValue::indexed(model, 1, &device, 0.001).unwrap()
    };
    let mut learner = build(config, 12);
    let input = Position {
        features: &[1., 0., 1., 0., 0., 1., 0., 1., 1., 0., 1., 0.],
        legal: &[2, 0],
    };
    let target = Target {
        position: input,
        policy: &[0., 0., 1.],
        value: &[0.42],
    };
    let before = learner.model().export().unwrap();
    let loss = learner.update_indexed(&[&target, &target]).unwrap();
    assert!(loss.is_finite());
    let after = learner.model().export().unwrap();
    // A change to the stem demonstrates that gradients reached the convolution layers.
    assert_ne!(&before[..72], &after[..72]);
    let est = learner.evaluator().predict_indexed(&[input]).unwrap();
    assert_eq!(est[0].policy[1], 0.);
    assert!(est[0].value[0].abs() <= 1.);
    let bytes = learner.checkpoint().unwrap().to_bytes().unwrap();
    let record = Checkpoint::from_bytes(bytes).unwrap();
    let mut other = build(
        ResidualConfig {
            image: [3, 2, 2],
            ..config
        },
        17,
    );
    let initial = other.model().export().unwrap();
    assert!(other.restore(&record).is_err());
    assert_eq!(initial, other.model().export().unwrap());
    let mut resumed = build(config, 17);
    resumed.restore(&record).unwrap();
    assert_eq!(after, resumed.model().export().unwrap());
    for agent in [&mut learner, &mut resumed] {
        agent.update_indexed(&[&target]).unwrap();
    }
    let a = learner.model().export().unwrap();
    let b = resumed.model().export().unwrap();
    assert!(a.iter().zip(b).all(|(x, y)| (*x - y).abs() < 1e-5));
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
#[test]
fn prepared_filters_match_convolution_on_partial_tiles_and_multiple_batches() {
    let device = default_device();
    for (image, width, blocks, n) in [
        ([1, 1, 1], 1, 0, 1),
        ([3, 4, 3], 3, 2, 7),
        ([2, 3, 2], 4, 1, 4),
        ([3, 5, 2], 8, 2, 7),
        ([7, 9, 16], 16, 1, 19),
        ([8, 8, 2], 64, 2, 2),
        ([1, 5, 4], 3, 1, 3),
    ] {
        let c = ResidualConfig {
            image,
            width,
            blocks,
            values: 3,
            ..config()
        };
        let net = ResidualNet::new(c, &device, 35)
            .unwrap()
            .with_reduction_heads();
        let input = (0..n * net.inputs())
            .map(|i| (i as f32 * 0.15).sin())
            .collect::<Vec<_>>();
        let expected = read(net.forward(crate::_network::matrix(
            input.clone(),
            net.inputs(),
            &device,
        )))
        .unwrap();
        type Predict<'a> = dyn Fn(&[f32]) -> Result<Vec<f32>, Error> + 'a;
        let check = |predict: &Predict<'_>| {
            let result = predict(&input).unwrap();
            assert_eq!(result.len(), expected.len());
            for (x, y) in result.iter().zip(&expected) {
                assert!((*x - y).abs() < 2e-5, "{c:?}, {x} vs {y}");
            }
            let single = predict(&input[..net.inputs()]).unwrap();
            for (x, y) in single.iter().zip(&result) {
                assert!((*x - y).abs() < 2e-5);
            }
            assert_eq!(predict(&input).unwrap(), result);
            assert_eq!(predict(&[]).unwrap(), Vec::<f32>::new());
            assert_eq!(predict(&[f32::NAN]), Err(Error::Observation));
            if net.inputs() > 1 {
                assert_eq!(predict(&[1.]), Err(Error::Observation));
            }
        };
        #[cfg(feature = "cpu-fast")]
        {
            let packed = net.prepare_cpu().unwrap();
            check(&|x| packed.predict(x));
            assert!(CpuResidual::from_weights(c, &[]).is_err());
            assert!(
                CpuResidual::from_weights(c, &vec![f32::NAN; c.parameters().unwrap()]).is_err()
            );
        }
        #[cfg(feature = "cuda-fast")]
        {
            let packed = net.prepare_cuda(0).unwrap();
            check(&|x| packed.predict(x));
            assert!(CudaResidual::from_weights(c, &[], 0).is_err());
            assert!(
                CudaResidual::from_weights(c, &vec![f32::NAN; c.parameters().unwrap()], 0).is_err()
            );
            assert!(matches!(
                net.prepare_cuda(usize::MAX),
                Err(Error::Dimensions)
            ));
        }
    }
}

#[test]
fn reduction_heads_support_learning_and_distinct_checkpoints() {
    let device = default_device();
    let plain = ResidualNet::new(config(), &device, 32).unwrap();
    let mut learner =
        PolicyValue::indexed(plain.clone().with_reduction_heads(), 1, &device, 0.002).unwrap();
    let mut other = PolicyValue::indexed(plain, 1, &device, 0.002).unwrap();
    let initial = learner.model().export().unwrap();
    let row = Target {
        position: Position {
            features: &[1.; 12],
            legal: &[0, 1, 2],
        },
        policy: &[1., 0., 0.],
        value: &[0.55],
    };
    assert!(learner.update_indexed(&[&row, &row]).unwrap().is_finite());
    let updated = learner.model().export().unwrap();
    assert_ne!(&initial[108..144], &updated[108..144]);
    assert_ne!(&initial[144..], &updated[144..]);
    let record = learner.checkpoint().unwrap();
    assert!(other.restore(&record).is_err());
    learner.restore(&record).unwrap();
    assert_eq!(updated, learner.model().export().unwrap());
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
#[test]
fn packed_evaluator_remains_frozen_and_preserves_indexed_masks() {
    let device = default_device();
    let model = ResidualNet::new(config(), &device, 42)
        .unwrap()
        .with_reduction_heads();
    let mut learner = PolicyValue::indexed(model, 1, &device, 0.01).unwrap();
    let row = Target {
        position: Position {
            features: &[1.; 12],
            legal: &[2, 0],
        },
        policy: &[0., 0., 1.],
        value: &[0.3],
    };
    let positions = [
        row.position,
        Position {
            features: &[0.; 12],
            legal: &[1],
        },
    ];
    let expected = learner.evaluator().predict_indexed(&positions).unwrap();
    #[cfg(feature = "cpu-fast")]
    let packed = learner.evaluator().prepare_cpu().unwrap();
    #[cfg(not(feature = "cpu-fast"))]
    let packed = learner.evaluator().prepare_cuda(0).unwrap();
    let estimates = packed.predict_indexed(&positions).unwrap();
    assert_eq!(estimates[0].policy[1], 0.);
    assert_eq!(estimates[1].policy, [0., 1., 0.]);
    for (a, b) in estimates.iter().zip(&expected) {
        assert!((a.policy[0] - b.policy[0]).abs() < 2e-5);
        assert!((a.value[0] - b.value[0]).abs() < 2e-5);
    }
    learner.update_indexed(&[&row]).unwrap();
    assert_ne!(
        expected,
        learner.evaluator().predict_indexed(&positions).unwrap()
    );
    assert_eq!(
        packed.clone().predict_indexed(&positions).unwrap(),
        estimates
    );
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
#[test]
fn packed_updates_reject_overflow_even_in_masked_logits_and_before_tanh() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [1; 3],
        width: 1,
        blocks: 0,
        actions: 2,
        values: 1,
    };
    let device = default_device();
    let agent = PolicyValue::indexed(ResidualNet::new(c, &device, 17)?, 1, &device, 0.001)?;
    let mut schedule = agent.distillation();
    let sample = Target {
        position: Position {
            features: &[1.],
            legal: &[0],
        },
        policy: &[1., 0.],
        value: &[0.],
    };
    schedule.push_indexed(&[&sample], None)?;
    let mut weights = vec![0.; c.parameters()?];
    weights[4] = 1e20;
    #[cfg(feature = "cuda-fast")]
    let mut fit = schedule.prepare_cuda(0)?;
    for index in [10, 11] {
        weights[index] = 1e20;
        #[cfg(feature = "cpu-fast")]
        assert_eq!(
            schedule.fit_cpu(&weights).unwrap_err(),
            Error::NonFiniteLoss
        );
        #[cfg(feature = "cuda-fast")]
        assert_eq!(fit.fit(&weights).unwrap_err(), Error::NonFiniteLoss);
        weights[index] = 0.;
        #[cfg(feature = "cpu-fast")]
        assert_eq!(schedule.fit_cpu(&weights)?.losses, [0.]);
        #[cfg(feature = "cuda-fast")]
        {
            assert_eq!(fit.fit(&weights)?.losses, [0.]);
            fit.capture()?;
        }
    }
    Ok(())
}
