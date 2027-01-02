//! Check the fused hidden convolution independently of the optimizer.

use super::*;

const C: ResidualConfig = ResidualConfig {
    image: [8, 8, 3],
    width: 16,
    blocks: 2,
    actions: 5,
    values: 2,
};

#[test]
fn board_requires_matching_hidden_layers() {
    use super::super::board::Grid;
    for changed in [
        ResidualConfig {
            image: [7, 8, 3],
            ..C
        },
        ResidualConfig {
            image: [8, 8, 9],
            ..C
        },
        ResidualConfig { width: 32, ..C },
        ResidualConfig { blocks: 0, ..C },
    ] {
        assert!(Grid::new(changed, 64).is_err());
    }
    for n in [0, 16, 31, 63, 127, 129, usize::MAX] {
        assert!(Grid::new(C, n).is_err());
    }
}

#[test]
fn board_plans_count_both_images_but_reject_incomplete_pairs() {
    let mut batch = Encoded {
        n: 16,
        inputs: 8 * 8 * 3,
        features: vec![0.; 32 * 8 * 8 * 3],
        illegal: vec![],
        probabilities: vec![],
        values: vec![],
        root_values: None,
    };
    let pick = |c, b: &Encoded| CudaFitPlan::for_boards(c, std::slice::from_ref(b));
    for n in [16, 32, 64] {
        batch.n = n;
        batch.features.resize(2 * n * batch.inputs, 0.);
        assert_eq!(pick(C, &batch).unwrap(), CudaFitPlan::Board);
        for (width, blocks, plan) in [
            (32, 0, CudaFitPlan::WinogradRows),
            (32, 1, CudaFitPlan::WinogradTiles),
            (32, 2, CudaFitPlan::WinogradTiles),
            (64, 2, CudaFitPlan::WinogradRows),
        ] {
            assert_eq!(
                pick(ResidualConfig { width, blocks, ..C }, &batch).unwrap(),
                plan
            );
        }
        assert!(pick(ResidualConfig { width: 128, ..C }, &batch).is_err());
        batch.features.pop();
        assert!(pick(C, &batch).is_err());
        batch.features.truncate(n * batch.inputs);
        assert_eq!(pick(C, &batch).is_ok(), n >= 32);
    }
    batch.n = usize::MAX;
    assert!(pick(C, &batch).is_err());
    assert!(matches!(
        CudaFitPlan::for_boards(C, &[]),
        Err(Error::EmptyBatch)
    ));
}

// Scatter each edge into both a forward correlation and its adjoint.
// Every product and partial sum here is a small integer.
fn spatial<const H: usize, const PLANAR: bool>(
    x: &[f32],
    w: &[f32],
    delta: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let index = |cell: usize, channel: usize| {
        if PLANAR {
            (cell / 64 * H + channel) * 64 + cell % 64
        } else {
            cell * H + channel
        }
    };
    let mut y = vec![0.; x.len()];
    let mut dx = vec![0.; x.len()];
    for cell in 0..x.len() / H {
        let row = cell / 8 % 8;
        let col = cell % 8;
        for tap in 0..9 {
            let a = (row + tap / 3).wrapping_sub(1);
            let b = (col + tap % 3).wrapping_sub(1);
            if a >= 8 || b >= 8 {
                continue;
            }
            let pixel = cell / 64 * 64 + a * 8 + b;
            for oc in 0..H {
                let to = index(cell, oc);
                for ic in 0..H {
                    let from = index(pixel, ic);
                    let weight = if PLANAR {
                        w[(oc * H + ic) * 9 + tap]
                    } else {
                        w[(oc * 9 + tap) * H + ic]
                    };
                    y[to] += x[from] * weight;
                    dx[from] += delta[to] * weight;
                }
            }
        }
    }
    (y, dx)
}

#[test]
fn board_matches_spatial_sums_and_their_transpose_at_every_pixel() -> Result<(), Error> {
    let model = CudaResidual::load(C, &vec![0.; C.parameters()?], 0, Mode::Training)?;
    let s = &model.stream;
    let data = |len: usize, k: usize| {
        (0..len)
            .map(|i| ((i * k + i / 13 + i / 193) % 17) as f32 - 8.)
            .collect::<Vec<_>>()
    };
    for n in [32, 64, 128] {
        let grid = super::super::board::Grid::new(C, n)?;
        let (_, Compiled::Board(pair)) = Kernels::compile(s, Custom::Board(grid))? else {
            return Err(Error::Dimensions);
        };
        let len = n * 64 * 16;
        let (x, w, r) = (data(len, 3), data(9 * 16 * 16, 7), data(len, 11));
        let (y, dx) = spatial::<16, false>(&x, &w, &r);
        let input = s.clone_htod(&x).unwrap();
        let weights = s.clone_htod(&w).unwrap();
        let residual = s.clone_htod(&r).unwrap();
        let mut out = allocate(s, len)?;
        assert_eq!(
            pair.forward(&weights, &input, &mut out, Source::Hidden),
            Err(Error::Dimensions)
        );
        assert_eq!(
            pair.reverse(&weights, &input, &mut out, 1.),
            Err(Error::Dimensions)
        );
        for (source, scale) in [(Source::Hidden, 1.), (Source::Residual(&residual), 0.5)] {
            pair.forward(&input, &weights, &mut out, source)?;
            let actual = s.clone_dtoh(&out).unwrap();
            for ((a, b), extra) in actual.into_iter().zip(&y).zip(&r) {
                let expected = if scale == 1. { *b } else { b * scale + extra };
                assert_eq!(a, expected.max(0.));
            }
            pair.reverse(&residual, &weights, &mut out, scale)?;
            let actual = s.clone_dtoh(&out).unwrap();
            for (a, b) in actual.into_iter().zip(&dx) {
                assert_eq!(a, b * scale);
            }
        }
    }
    Ok(())
}

#[test]
fn board_uses_the_same_layout_and_replays_a_complete_backward_pass() -> Result<(), Error> {
    backward(C, CudaFitPlan::default(), CudaFitPlan::Board)
}

#[test]
fn tiles_require_32_hidden_channels_planar_layout_and_full_boards() {
    let plan = CudaFitPlan::WinogradTiles;
    let c = ResidualConfig { width: 32, ..C };
    assert!(plan.grid(c, 32).is_ok());
    for changed in [
        C,
        ResidualConfig { width: 64, ..C },
        ResidualConfig { blocks: 0, ..c },
        ResidualConfig {
            image: [8, 7, 3],
            ..c
        },
        ResidualConfig {
            image: [8, 8, 9],
            ..c
        },
    ] {
        assert!(plan.grid(changed, 32).is_err());
    }
    for rows in [0, 1, 31, 33, 127, 256, usize::MAX] {
        assert!(plan.grid(c, rows).is_err());
    }
}

#[test]
fn tiles_match_integer_convolutions_and_adjoint_on_every_channel() -> Result<(), Error> {
    let c = ResidualConfig { width: 32, ..C };
    let model = CudaResidual::load(c, &vec![0.; c.parameters()?], 0, Mode::Winograd)?;
    let s = &model.stream;
    let data = |len: usize, k: usize| {
        (0..len)
            .map(|i| ((i * k + i / 7 + i / 467) % 17) as f32 - 8.)
            .collect::<Vec<_>>()
    };
    for n in [32, 64, 128] {
        let grid = CudaFitPlan::WinogradTiles.grid(c, n)?;
        let (_, Compiled::Tiles(_, mut pair)) = Kernels::compile(s, grid)? else {
            return Err(Error::Dimensions);
        };
        let len = n * 64 * 32;
        let (x, w, r) = (data(len, 3), data(9 * 32 * 32, 7), data(len, 11));
        let (y, dx) = spatial::<32, true>(&x, &w, &r);
        let input = s.clone_htod(&x).unwrap();
        let weights = s.clone_htod(&w).unwrap();
        let residual = s.clone_htod(&r).unwrap();
        let mut out = allocate(s, len)?;
        assert_eq!(
            pair.forward(&weights, &input, &mut out, Source::Hidden),
            Err(Error::Dimensions)
        );
        assert_eq!(
            pair.reverse(&weights, &input, &mut out, 1.),
            Err(Error::Dimensions)
        );
        for (source, scale) in [(Source::Hidden, 1.), (Source::Residual(&residual), 0.5)] {
            pair.forward(&input, &weights, &mut out, source)?;
            for ((a, b), extra) in s.clone_dtoh(&out).unwrap().into_iter().zip(&y).zip(&r) {
                let expected = if scale == 1. { *b } else { b * scale + extra };
                assert_eq!(a, expected.max(0.));
            }
            pair.reverse(&residual, &weights, &mut out, scale)?;
            for (a, b) in s.clone_dtoh(&out).unwrap().into_iter().zip(&dx) {
                assert_eq!(a, b * scale);
            }
        }
    }
    Ok(())
}

#[test]
fn tiles_backpropagate_and_replay_with_and_without_paired_values() -> Result<(), Error> {
    backward(
        ResidualConfig { width: 32, ..C },
        CudaFitPlan::WinogradRows,
        CudaFitPlan::WinogradTiles,
    )
}

fn backward(c: ResidualConfig, baseline: CudaFitPlan, custom: CudaFitPlan) -> Result<(), Error> {
    let initial = ResidualNet::new(c, &default_device(), 417)?.export()?;
    for paired in [false, true] {
        let n = 32;
        let inputs = 8 * 8 * 3;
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
        let mut ordinary =
            CudaDistillation::build(c, &batch, &[0.001], 0, baseline, Default::default())?;
        let mut fused =
            CudaDistillation::build(c, &batch, &[0.001], 0, custom, Default::default())?;
        assert_eq!(ordinary.plan(), baseline);
        assert_eq!(fused.plan(), custom);
        assert_eq!(fused.uses_tiled_gradients(), custom == CudaFitPlan::Board);
        let baseline = ordinary.fit(&initial)?;
        let fit = fused.fit(&initial)?;
        close(&fit.losses, &baseline.losses, 1e-5);
        // Compare the raw gradients before Adam rescales small entries.
        let all = |fit: &CudaDistillation| {
            fit.layers
                .iter()
                .map(|layer| &layer.moments)
                .chain([&fit.heads.moments])
                .map(|moments| fit.model.stream.clone_dtoh(&moments.grad).unwrap())
                .collect::<Vec<_>>()
        };
        let reference = all(&ordinary);
        for (actual, expected) in all(&fused).iter().zip(&reference) {
            close(actual, expected, 1e-4);
        }
        fused.capture()?;
        let repeat = fused.fit(&initial)?;
        assert_eq!(fit.losses, repeat.losses);
        assert_eq!(fit.weights, repeat.weights);
    }
    Ok(())
}
