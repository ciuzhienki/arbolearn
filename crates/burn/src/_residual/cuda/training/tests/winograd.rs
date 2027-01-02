//! Check transforms, gradients and recovery for the Winograd kernels.

use super::*;
use crate::_residual::cuda::pack_kernel;

// Independent transpose for inspecting internal activation gradients.
fn transpose_features(src: &[f32], inner: usize, outputs: usize) -> Vec<f32> {
    let mut result = Vec::with_capacity(src.len());
    for i in 0..inner {
        for row in src.chunks_exact(outputs).skip(i).step_by(inner) {
            result.extend_from_slice(row);
        }
    }
    result
}

#[test]
fn winograd_preserves_public_layout_and_matches_each_gradient() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [5, 7, 3],
        width: 16,
        blocks: 2,
        actions: 5,
        values: 2,
    };
    let initial = ResidualNet::new(c, &default_device(), 29)?.export()?;
    for paired in [false, true] {
        let n = 9;
        let inputs = 5 * 7 * 3;
        let batch = [Encoded {
            n,
            inputs,
            features: (0..n * inputs * (1 + usize::from(paired)))
                .map(|i| ((i * 17 + i / 3) % 127) as f32 / 63. - 1.)
                .collect(),
            illegal: [false, true, false, true, false].repeat(n),
            probabilities: [0.3, 0., 0.1, 0., 0.6].repeat(n),
            values: [0.7, -0.3].repeat(n),
            root_values: None,
        }];
        let mut standard = CudaDistillation::build(
            c,
            &batch,
            &[0.001],
            0,
            CudaFitPlan::default(),
            Default::default(),
        )?;
        let mut planar = CudaDistillation::build(
            c,
            &batch,
            &[0.001],
            0,
            CudaFitPlan::Winograd,
            Default::default(),
        )?;
        assert!(!planar.uses_tiled_gradients());
        data::upload(&mut planar.model, &initial)?;
        assert_eq!(data::export(&planar.model)?, initial);
        let baseline = standard.fit(&initial)?;
        let direct = planar.fit(&initial)?;
        close(&direct.losses, &baseline.losses, 1e-4);

        // Compare before Adam amplifies small differences near zero.
        let read = |fit: &CudaDistillation, moments: &Moments| {
            fit.model.stream.clone_dtoh(&moments.grad).unwrap()
        };
        for (i, (a, b)) in standard.layers.iter().zip(&planar.layers).enumerate() {
            let channels = if i == 0 { c.image[2] } else { c.width };
            let expected = read(&standard, &a.moments);
            let packed = pack_kernel(&read(&planar, &b.moments), channels)?;
            close(&packed, &expected, 1e-4);
        }
        let grad = read(&planar, &planar.heads.moments);
        let packed = transpose_features(&grad, 5 * 7, c.actions + c.values);
        close(&packed, &read(&standard, &standard.heads.moments), 1e-4);
        planar.capture()?;
        for _ in 0..2 {
            let captured = planar.fit(&initial)?;
            close(&captured.losses, &direct.losses, 1e-5);
            close(&captured.weights, &direct.weights, 1e-5);
        }
    }
    Ok(())
}

// The two packed backends share the residual backward pass. Check every raw
// derivative against a separate Burn graph before Adam can obscure its size.
#[test]
fn both_packed_layouts_match_autodiff_through_two_skip_connections() -> Result<(), Error> {
    use crate::_network::{read, train};
    let device = default_device();
    for (width, paired) in [(16, false), (64, true)] {
        let c = ResidualConfig {
            image: [5, 4, 3],
            width,
            blocks: 2,
            actions: 5,
            values: 2,
        };
        let model = ResidualNet::new(c, &device, 317)?.with_reduction_heads();
        let weights = model.export()?;
        let model = train(model, &device)?;
        let batch = || {
            let n = 9;
            let inputs = 5 * 4 * 3;
            Encoded {
                n,
                inputs,
                features: (0..n * inputs * (1 + usize::from(paired)))
                    .map(|i| ((17 * i + i / 7) % 97) as f32 / 64. - 0.7)
                    .collect(),
                illegal: [false, true, false, true, false].repeat(n),
                probabilities: [0.2, 0., 0.3, 0., 0.5].repeat(n),
                values: [0.6, -0.4].repeat(n),
                root_values: None,
            }
        };
        let loss = batch().tensors(&device).loss(&model)?;
        let grads = loss.backward();
        let params = std::iter::once(&model.stem)
            .chain(model.blocks.iter().flat_map(|b| [&b.first, &b.second]));
        let filters = params
            .map(|layer| read(layer.weight.val().grad(&grads).unwrap()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut head = read(model.policy.weight.val().grad(&grads).unwrap())?;
        head.extend(read(model.value.weight.val().grad(&grads).unwrap())?);

        for mut fit in [
            CudaDistillation::build(
                c,
                &[batch()],
                &[0.001],
                0,
                CudaFitPlan::default(),
                Default::default(),
            )?,
            CudaDistillation::build(
                c,
                &[batch()],
                &[0.001],
                0,
                CudaFitPlan::Winograd,
                Default::default(),
            )?,
        ] {
            let result = fit.fit(&weights)?;
            close(&result.losses, &read(loss.clone())?, 2e-4);
            let derivative =
                |moments: &Moments| fit.model.stream.clone_dtoh(&moments.grad).unwrap();
            assert_eq!(fit.layers.len(), filters.len());
            for (i, (state, expected)) in fit.layers.iter().zip(&filters).enumerate() {
                let channels = if i == 0 { c.image[2] } else { c.width };
                let packed = fit.model.mode.kernel(expected, channels)?;
                close(&derivative(&state.moments), &packed, 1e-4);
            }
            let packed = fit.model.mode.head(c, &head)?;
            close(&derivative(&fit.heads.moments), &packed, 1e-4);
        }
    }
    Ok(())
}

#[test]
fn winograd_rejects_overflowing_activations_and_can_restart() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [8, 8, 2],
        width: 64,
        blocks: 2,
        actions: 2,
        values: 1,
    };
    let n = 17;
    let batch = [Encoded {
        n,
        inputs: 128,
        features: vec![2.; n * 128],
        illegal: vec![false; n * 2],
        probabilities: [1., 0.].repeat(n),
        values: vec![0.; n],
        root_values: None,
    }];
    let mut fit = CudaDistillation::build(
        c,
        &batch,
        &[0.001],
        0,
        CudaFitPlan::Winograd,
        Default::default(),
    )?;
    for capture in [false, true] {
        if capture {
            fit.capture()?;
        }
        assert_eq!(
            fit.fit(&vec![1e15; c.parameters()?]).unwrap_err(),
            Error::NonFiniteLoss
        );
        let recovered = fit.fit(&vec![0.; c.parameters()?])?;
        close(&recovered.losses, &[std::f32::consts::LN_2], 1e-5);
    }
    Ok(())
}

#[test]
fn planar_stem_matches_every_spatial_derivative() -> Result<(), Error> {
    for (width, channels, n) in [
        (16, 1, 32),
        (32, 3, 64),
        (64, 2, 128),
        (16, 8, 128),
        (64, 2, 32),
    ] {
        let c = ResidualConfig {
            image: [8, 8, channels],
            width,
            blocks: 1,
            actions: 2,
            values: 1,
        };
        let model = CudaResidual::load(c, &vec![0.; c.parameters()?], 0, Mode::Winograd)?;
        let stream = &model.stream;
        assert!(rows::Grid::new(c, n - 1).is_err());
        let grid = rows::Grid::new(c, n)?;
        let (_, Compiled::Rows(stem)) = Kernels::compile(stream, Custom::Rows(grid))? else {
            return Err(Error::Dimensions);
        };
        // Integer products keep the independent spatial sum exact for
        // either supported batch size. Deliberately vary edges and planes.
        let data = |planes: usize, k: usize| {
            (0..n * 64 * planes)
                .map(|j| ((j * k + j / 5 + j / 64) % 17) as f32 - 8.)
                .collect::<Vec<_>>()
        };
        let x = data(channels, 7);
        let dy = data(width, 11);
        let input = stream.clone_htod(&x).unwrap();
        let delta = stream.clone_htod(&dy).unwrap();
        let mut dw = allocate(stream, 9 * width * channels)?;
        assert_eq!(stem.run(&delta, &input, &mut dw), Err(Error::Dimensions));
        stem.run(&input, &delta, &mut dw)?;
        let actual = stream.clone_dtoh(&dw).unwrap();
        for (j, &got) in actual.iter().enumerate() {
            let (o, i, tap) = (j / (channels * 9), j / 9 % channels, j % 9);
            let mut expected = 0.;
            for b in 0..n {
                for p in 0..64 {
                    let r = p / 8 + tap / 3;
                    let s = p % 8 + tap % 3;
                    if (1..=8).contains(&r) && (1..=8).contains(&s) {
                        let q = (r - 1) * 8 + s - 1;
                        expected += x[(b * channels + i) * 64 + q] * dy[(b * width + o) * 64 + p];
                    }
                }
            }
            assert_eq!(got, expected, "width {width}, gradient {j}");
        }
    }
    Ok(())
}
