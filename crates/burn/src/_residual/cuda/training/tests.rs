//! Check an exact scalar update, multiple layers, mixed schedules and reuse of device buffers after a failed fit.
#![allow(clippy::indexing_slicing, clippy::unwrap_used)]

use super::*;
use crate::{
    PolicyValue, ResidualNet, default_device,
    planning::{Position, Target},
};

fn close(a: &[f32], b: &[f32], eps: f32) {
    assert_eq!(a.len(), b.len());
    for (index, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= eps,
            "index {index}: {x} vs {y} with tolerance {eps}"
        );
    }
}

#[test]
fn one_update_matches_an_independent_gradient_across_warp_boundaries() -> Result<(), Error> {
    // Only slots 1 and 34 are legal. Policy features are 1, value features are 2. The single active filter coefficient is the center of the padded 3 by 3 stem.
    let c = ResidualConfig {
        image: [1; 3],
        width: 1,
        blocks: 0,
        actions: 35,
        values: 2,
    };
    let mut weights = vec![0.; c.parameters()?];
    weights[4] = 0.5;
    weights[10] = 1.;
    weights[9 + 34] = -1.;
    weights[9 + 35] = 0.25;
    weights[9 + 36] = -0.5;
    let mut policy = vec![0.; 35];
    policy[1] = 0.25;
    policy[34] = 0.75;
    let mut illegal = vec![true; 35];
    illegal[1] = false;
    illegal[34] = false;
    let batch = Encoded {
        n: 1,
        inputs: 1,
        features: vec![1., 2.],
        illegal,
        probabilities: policy,
        values: vec![-0.2, 0.7],
        root_values: None,
    };
    let rate = 0.003;
    let mut trainer = CudaDistillation::build(
        c,
        &[batch],
        &[rate],
        0,
        CudaFitPlan::default(),
        Default::default(),
    )?;
    let initial = trainer.fit(&weights)?;
    let p = 1. / (1. + (-1f32).exp());
    let a = 0.25f32.tanh();
    let b = (-0.5f32).tanh();
    let loss =
        -0.25 * p.ln() - 0.75 * (1. - p).ln() + 0.5 * ((a + 0.2).powi(2) + (b - 0.7).powi(2));
    let da = (a + 0.2) * (1. - a * a);
    let db = (b - 0.7) * (1. - b * b);
    let mut grad = vec![0f32; weights.len()];
    grad[10] = 0.5 * (p - 0.25);
    grad[9 + 34] = -grad[10];
    grad[9 + 35] = da;
    grad[9 + 36] = db;
    grad[4] = 2. * (p - 0.25) + 2. * (0.25 * da - 0.5 * db);
    let expected = weights
        .iter()
        .zip(grad)
        .map(|(&x, g)| x - rate * g / (g.abs() + 1e-5))
        .collect::<Vec<_>>();
    close(&initial.losses, &[loss], 1e-6);
    close(&initial.weights, &expected, 1e-6);
    trainer.capture()?;
    trainer.capture()?;
    assert!(trainer.fit(&[]).is_err());
    let zero = vec![0.; weights.len()];
    let flat = trainer.fit(&zero)?;
    close(&flat.weights, &zero, 0.);
    let captured = trainer.fit(&weights)?;
    close(&captured.losses, &[loss], 1e-6);
    close(&captured.weights, &expected, 1e-6);
    Ok(())
}

#[test]
fn captured_and_direct_steps_preserve_losses_and_reset_all_moments() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [3, 5, 2],
        width: 4,
        blocks: 2,
        actions: 4,
        values: 1,
    };
    let device = default_device();
    let model = ResidualNet::new(c, &device, 37)?.with_reduction_heads();
    let weights = model.export()?;
    let mut agent = PolicyValue::indexed(model, 1, &device, 0.001)?;
    let mut schedule = agent.distillation();
    assert!(matches!(schedule.prepare_cuda(0), Err(Error::EmptyBatch)));
    let a = Target {
        position: Position {
            features: &[0.3; 30],
            legal: &[1, 0, 3],
        },
        policy: &[0.75, 0.25, 0., 0.],
        value: &[0.7],
    };
    let b = Target {
        position: Position {
            features: &[0.9; 30],
            legal: &[2, 1],
        },
        policy: &[0., 0.1, 0.9, 0.],
        value: &[-0.2],
    };
    let order = [[&a, &a, &b], [&b, &a, &b], [&b, &b, &b]];
    schedule.push_indexed(&order[0], None)?;
    let first = schedule.prepare_cuda(0)?.fit(&weights)?;
    for rows in &order[1..] {
        schedule.push_indexed(rows, None)?;
    }
    let rates = [0.001, 0.00041, 0.00005];
    schedule.set_learning_rates(&rates)?;
    let mut fit = schedule.prepare_cuda(0)?;
    // A previous upload must be independent from later edits.
    schedule.set_learning_rates(&[0.001; 3])?;
    let constant = schedule.prepare_cuda(0)?.fit(&weights)?;
    schedule.push_indexed(&[&a, &b, &a], Some(&[&[0.; 30][..]; 3]))?;
    assert!(matches!(schedule.prepare_cuda(0), Err(Error::Dimensions)));
    let direct = fit.fit(&weights)?;
    assert_ne!(constant.weights, direct.weights);
    let losses = order
        .iter()
        .zip(rates)
        .map(|(rows, rate)| agent.update_indexed_with_rate(rows, rate))
        .collect::<Result<Vec<_>, _>>()?;
    close(&direct.losses, &losses, 3e-4);
    close(&direct.weights, &agent.model().export()?, 3e-4);
    fit.capture()?;
    assert!(fit.average.is_none());
    assert!(matches!(
        fit.fit_averaged(&weights, TailAverage::new(3, 2)?),
        Err(Error::InvalidInterval)
    ));
    assert!(fit.average.is_none());
    let average = fit.fit_averaged(&weights, TailAverage::new(2, 2)?)?;
    close(&average.losses, &direct.losses, 2e-5);
    let expected = first
        .weights
        .iter()
        .zip(&direct.weights)
        .map(|(&a, &b)| ((f64::from(a) + f64::from(b)) * 0.5) as f32)
        .collect::<Vec<_>>();
    close(&average.weights, &expected, 2e-5);
    for _ in 0..2 {
        let result = fit.fit(&weights)?;
        close(&result.losses, &direct.losses, 2e-5);
        close(&result.weights, &direct.weights, 2e-5);
    }
    Ok(())
}

#[test]
fn fitting_rejects_nonfinite_trials_and_mismatched_dimensions() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [1; 3],
        width: 1,
        blocks: 0,
        actions: 1,
        values: 1,
    };
    let row = |target: f32| Encoded {
        n: 1,
        inputs: 1,
        features: vec![1.],
        illegal: vec![false],
        probabilities: vec![1.],
        values: vec![target],
        root_values: None,
    };
    let mut other = row(0.);
    other.n = 2;
    assert!(matches!(
        CudaDistillation::build(
            c,
            &[row(1.), other],
            &[0.01; 2],
            0,
            CudaFitPlan::default(),
            Default::default()
        ),
        Err(Error::Dimensions)
    ));
    let mut trainer = CudaDistillation::build(
        c,
        &[row(0.), row(f32::MAX)],
        &[0.01; 2],
        0,
        CudaFitPlan::default(),
        Default::default(),
    )?;
    trainer.capture()?;
    let mut weights = vec![0.1; c.parameters()?];
    assert_eq!(trainer.fit(&weights).unwrap_err(), Error::NonFiniteLoss);
    weights[2] = f32::NAN;
    assert_eq!(trainer.fit(&weights).unwrap_err(), Error::Output);
    Ok(())
}

#[test]
fn fixed_convolutions_reproduce_every_parameter_across_captured_fits() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [8, 8, 2],
        width: 16,
        blocks: 1,
        actions: 65,
        values: 1,
    };
    let device = default_device();
    let model = ResidualNet::new(c, &device, 13)?;
    let initial = model.export()?;
    let agent = PolicyValue::indexed(model, 1, &device, 0.001)?;
    let mut schedule = agent.distillation();
    let mut labels = [0.; 65];
    labels[18] = 1.;
    let sample = Target {
        position: Position {
            features: &[0.75; 128],
            legal: &[18, 42, 64],
        },
        policy: &labels,
        value: &[0.9],
    };
    for _ in 0..6 {
        schedule.push_indexed(&[&sample; 32], Some(&[&[-0.5; 128][..]; 32]))?;
    }
    for allow_tf32 in [false, true] {
        let options = CudaFitOptions {
            allow_tf32,
            ..Default::default()
        };
        assert!(options.deterministic);
        let mut trainer = schedule.prepare_cuda_with(0, options)?;
        assert_eq!(trainer.uses_tiled_gradients(), !allow_tf32);
        trainer.capture()?;
        let baseline = trainer.fit(&initial)?;
        assert_ne!(baseline.weights, initial);
        assert!(trainer.average.is_none());
        let plan = TailAverage::new(3, 2)?;
        let mean = trainer.fit_averaged(&initial, plan)?;
        assert_eq!(mean.losses, baseline.losses);
        assert_eq!(trainer.average.as_ref().unwrap().len(), initial.len());
        assert_ne!(mean.weights, baseline.weights);
        let repeat = trainer.fit_averaged(&initial, plan)?;
        assert_eq!(mean.weights, repeat.weights);
        assert_eq!(mean.losses, repeat.losses);
        for _ in 0..2 {
            let next = trainer.fit(&initial)?;
            assert_eq!(next.losses, baseline.losses);
            assert_eq!(next.weights, baseline.weights);
        }
    }
    Ok(())
}

#[test]
fn filter_tiles_match_independent_spatial_derivatives() -> Result<(), Error> {
    for (image, width, n) in [
        ([4, 4, 1], 16, 8),
        ([6, 7, 3], 32, 9),
        ([8, 8, 2], 64, 64),
        ([5, 9, 3], 64, 33),
        ([7, 6, 7], 64, 8),
        ([12, 12, 8], 64, 128),
        ([11, 5, 7], 16, 17),
    ] {
        let [rows, cols, channels] = image;
        let c = ResidualConfig {
            image,
            width,
            blocks: 1,
            actions: 2,
            values: 1,
        };
        let model = CudaResidual::load(c, &vec![0.; c.parameters()?], 0, Mode::Training)?;
        let stream = &model.stream;
        let _kernels = Kernels::new(stream)?;
        for count in [0, 7, 129] {
            assert!(filter::Fixed::new(&model, count, CudaFitOptions::default())?.is_none());
        }
        let mut fixed = filter::Fixed::new(&model, n, CudaFitOptions::default())?.unwrap();
        let pixels = rows * cols;
        // Integer products with different spatial periods keep every sum exactly representable, even for the largest batch.
        let samples = |len, seed| {
            (0..len)
                .map(|i| (((i * seed) ^ (i >> 3)) % 17) as f32 - 8.)
                .collect::<Vec<_>>()
        };
        let dy = samples(n * pixels * width, 11);
        let delta = stream.clone_htod(&dy).unwrap();
        for inputs in [channels, width] {
            let x = samples(n * pixels * inputs, 7);
            let input = stream.clone_htod(&x).unwrap();
            let mut output = allocate(stream, width * 9 * inputs)?;
            let scale = 0.125;
            fixed.run(&input, &delta, &mut output, scale)?;
            let gradient = stream.clone_dtoh(&output).unwrap();
            stream.synchronize().unwrap();
            for o in 0..width {
                for tap in 0..9 {
                    for i in 0..inputs {
                        if n > 16 && i != 0 && i != inputs - 1 && i != (o + tap) % inputs {
                            continue;
                        }
                        let mut sum = 0.;
                        for r in 0..rows {
                            for s in 0..cols {
                                let y = r + tap / 3;
                                let z = s + tap % 3;
                                if !(1..=rows).contains(&y) || !(1..=cols).contains(&z) {
                                    continue;
                                }
                                let a = (y - 1) * cols + z - 1;
                                let b = r * cols + s;
                                for board in 0..n {
                                    let p = board * pixels;
                                    sum += x[(p + a) * inputs + i] * dy[(p + b) * width + o];
                                }
                            }
                        }
                        let k = (o * 9 + tap) * inputs + i;
                        assert_eq!(
                            gradient[k],
                            sum * scale,
                            "{image:?} n={n} input={i} out={o} tap={tap}"
                        );
                    }
                }
            }
            let mut short = allocate(stream, output.len() - 1)?;
            assert!(matches!(
                fixed.run(&input, &delta, &mut short, scale),
                Err(Error::Dimensions)
            ));
        }
    }
    Ok(())
}

mod hidden;
mod winograd;
