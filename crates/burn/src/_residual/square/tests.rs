//! Check the group action, inference and constrained optimization independently.

use super::*;
use crate::{
    Network, PolicyValue, ResidualNet, default_device,
    planning::{Position, TailAverage, Target},
};

fn config() -> ResidualConfig {
    ResidualConfig {
        image: [3, 3, 2],
        width: 8,
        blocks: 1,
        actions: 10,
        values: 2,
    }
}

#[test]
fn checked_permutations_and_invalid_shapes() -> Result<(), Error> {
    for outer in 0..VIEWS {
        for inner in 0..VIEWS {
            let composed = View(View(outer).compose(inner));
            for cell in 0..26 {
                assert_eq!(
                    composed.cell(cell, 5),
                    View(outer).cell(View(inner).cell(cell, 5), 5)
                );
            }
        }
    }
    for bad in [0, 1, 7, 8, 9, 16] {
        assert!(Orbits::new(bad, |_, _| 0).is_err());
    }
    assert!(Orbits::new(8, |g, _| g.0 + 1).is_err());
    let c = config();
    for bad in [
        ResidualConfig {
            image: [3, 2, 2],
            ..c
        },
        ResidualConfig { width: 12, ..c },
        ResidualConfig { actions: 8, ..c },
    ] {
        let mut weights = vec![0.1; bad.parameters()?];
        assert_eq!(bad.tie_square(&mut weights), Err(Error::Dimensions));
        assert!(weights.iter().all(|&w| w == 0.1));
    }
    let mut w = vec![0.2; c.parameters()?];
    w[123] = f32::NAN;
    assert_eq!(c.tie_square(&mut w), Err(Error::Output));
    Ok(())
}

#[test]
fn logits_rotate_with_the_grid_while_global_outputs_are_fixed() -> Result<(), Error> {
    let device = default_device();
    for (side, width, blocks) in [(1, 8, 0), (3, 16, 2), (4, 8, 1)] {
        let cells = side * side;
        let c = ResidualConfig {
            image: [side, side, 2],
            width,
            blocks,
            actions: cells + 2,
            values: 2,
        };
        let mut weights = ResidualNet::new(c, &device, 43)?.export()?;
        c.tie_square(&mut weights)?;
        let mut twice = weights.clone();
        c.tie_square(&mut twice)?;
        assert_eq!(weights, twice);
        let model = ResidualNet::from_weights(c, &weights, &device)?;
        let mut views = vec![0.; cells * 2 * VIEWS];
        for g in 0..VIEWS {
            for p in 0..cells {
                let offset = 2 * (g * cells + View(g).cell(p, side));
                views[offset] = p as f32 / cells as f32;
                views[offset + 1] = ((p * 3 + 1) % 11) as f32 * 0.25 - 0.5;
            }
        }
        let x = crate::_network::matrix(views, model.inputs(), &device);
        let y = crate::_network::read(model.forward(x))?;
        for g in 0..VIEWS {
            for i in 0..model.outputs() {
                let a = y[i];
                let b = y[g * model.outputs() + View(g).cell(i, side)];
                assert!(
                    (a - b).abs() < 3e-5 * a.abs().max(1.),
                    "{g} slot {i} {a} vs {b}"
                );
            }
        }
    }
    Ok(())
}

// A scalar f64 reference. Positive inputs and convolution kernels keep
// all activations in the linear part of ReLU for centered differences.
fn objective(c: ResidualConfig, w: &[f64], row: &Target<'_>) -> f64 {
    let mut cursor = 0;
    let width = c.width;
    let mut layer = |x: &[f64], inputs: usize| {
        let mut out = vec![0.; 9 * width];
        for k in 0..width {
            for input in 0..inputs {
                for tap in 0..9 {
                    for p in 0usize..9 {
                        let y = (p / 3 + tap / 3).wrapping_sub(1);
                        let x0 = (p % 3 + tap % 3).wrapping_sub(1);
                        if y < 3 && x0 < 3 {
                            out[p * width + k] += w[cursor] * x[(3 * y + x0) * inputs + input];
                        }
                    }
                    cursor += 1;
                }
            }
        }
        out
    };
    let input = row
        .position
        .features
        .iter()
        .copied()
        .map(f64::from)
        .collect::<Vec<_>>();
    let mut features = layer(&input, 2);
    for _ in 0..c.blocks {
        let a = layer(&features, width);
        let b = layer(&a, width);
        for (x, residual) in features.iter_mut().zip(b) {
            *x += 0.5 * residual;
        }
    }
    let score = |column: usize, columns: usize, base: usize| {
        features
            .iter()
            .enumerate()
            .map(|(i, &x)| x * w[base + i * columns + column])
            .sum::<f64>()
    };
    let mut z = 0.;
    let mut loss = 0.;
    for &i in row.position.legal {
        let logit = score(i, c.actions, cursor);
        z += logit.exp();
        loss -= row.policy[i] * logit;
    }
    for (i, &target) in row.value.iter().enumerate() {
        let y = score(i, c.values, cursor + features.len() * c.actions).tanh();
        loss += (y - target).powi(2) / c.values as f64;
    }
    z.ln() + loss
}

fn derivative(w: &mut [f64], group: [usize; VIEWS], loss: impl Fn(&[f64]) -> f64) -> f64 {
    let saved = w[group[0]];
    let mut trial = |delta: f64| {
        for i in group {
            w[i] = saved + delta;
        }
        loss(w)
    };
    let eps = 1e-6;
    let g = (trial(eps) - trial(-eps)) / (2. * eps);
    for i in group {
        w[i] = saved;
    }
    g
}

#[test]
fn summed_gradient_and_adam_match_numerical_orbit_derivatives() -> Result<(), Error> {
    let c = config();
    let device = default_device();
    let x = (0..18)
        .map(|i| ((i * 5 + 8) % 23 + 1) as f32 / 24.)
        .collect::<Vec<_>>();
    let row = Target {
        position: Position {
            features: &x,
            legal: &[0, 5, 9],
        },
        policy: &[0.25, 0., 0., 0., 0., 0., 0., 0., 0., 0.75],
        value: &[0.5, -0.25],
    };
    let weights = (0..c.parameters()?)
        .map(|i| ((i * 71 + 13) % 103 + 1) as f32 * 0.00025)
        .collect::<Vec<_>>();
    let agent = PolicyValue::indexed(
        ResidualNet::from_weights(c, &weights, &device)?,
        2,
        &device,
        0.001,
    )?;
    let mut fit = agent.distillation();
    fit.push_indexed(&[&row], None)?;
    fit.tie_square()?;
    let mut initial = weights.clone();
    c.tie_square(&mut initial)?;
    let mut w = initial.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    let loss = objective(c, &w, &row);
    let mut expected = initial;
    for group in Square::new(c)?.flat()?.groups(c.blocks) {
        let saved = w[group[0]];
        let g = derivative(&mut w, group, |w| objective(c, w, &row));
        for i in group {
            expected[i] = (saved - 0.001 * g / (g.abs() + 1e-5)) as f32;
        }
    }
    let check = |out: crate::planning::ResidualFit| -> Result<(), Error> {
        assert!((f64::from(out.losses[0]) - loss).abs() < 5e-6);
        assert_eq!(out.weights.len(), expected.len());
        for (i, (&actual, &want)) in out.weights.iter().zip(&expected).enumerate() {
            assert!(
                (actual - want).abs() < 2e-6,
                "parameter {i} {actual} vs {want}"
            );
        }
        let mut tied = out.weights.clone();
        c.tie_square(&mut tied)?;
        assert_eq!(out.weights, tied);
        Ok(())
    };
    #[cfg(feature = "cpu-fast")]
    check(fit.fit_cpu(&weights)?)?;
    #[cfg(feature = "cuda-fast")]
    for mut cuda in [fit.prepare_cuda(0)?, fit.prepare_cuda_winograd(0)?] {
        check(cuda.fit(&weights)?)?;
        cuda.capture()?;
        check(cuda.fit(&weights)?)?;
    }
    fit.push_indexed(&[&row], None)?;
    let plan = TailAverage::new(2, 1)?;
    let tied_mean = |mut mean: Vec<f32>| -> Result<(), Error> {
        let original = mean.clone();
        c.tie_square(&mut mean)?;
        assert_eq!(mean, original);
        assert_ne!(mean, expected);
        Ok(())
    };
    #[cfg(feature = "cpu-fast")]
    tied_mean(fit.fit_cpu_averaged(&weights, plan)?.weights)?;
    #[cfg(feature = "cuda-fast")]
    {
        let mut cuda = fit.prepare_cuda_winograd(0)?;
        cuda.capture()?;
        let result = cuda.fit_averaged(&weights, plan)?.weights;
        assert_eq!(result, cuda.fit_averaged(&weights, plan)?.weights);
        tied_mean(result)?;
    }
    Ok(())
}

// The first Adam update is almost independent of the gradient magnitude.
// Exercise two groups of orientations, four hidden convolutions and a
// changing mask, target and step size. Sample coefficients throughout the
// parameter array, including the last column in the value head.
#[test]
fn moments_follow_the_shared_derivatives_across_batches() -> Result<(), Error> {
    for decay in [0., 12.] {
        check_moments(decay)?;
    }
    Ok(())
}

fn check_moments(decay: f64) -> Result<(), Error> {
    let c = ResidualConfig {
        width: 16,
        blocks: 2,
        ..config()
    };
    let device = default_device();
    let weights = (0..c.parameters()?)
        .map(|i| 0.0025 + ((i * 41 + 29) % 113) as f32 * 0.00007)
        .collect::<Vec<_>>();
    let agent = PolicyValue::indexed(
        ResidualNet::from_weights(c, &weights, &device)?,
        2,
        &device,
        0.001,
    )?;
    let mut fit = agent.distillation();
    fit.tie_square()?;
    fit.set_policy_decay(decay)?;
    let features = c.width * 9;
    let end = weights.len() - features * c.values;
    let policy_range = end - features * c.actions..end;
    let groups = Square::new(c)?.flat()?.groups(c.blocks).collect::<Vec<_>>();
    let mut probes = groups
        .iter()
        .step_by(31)
        .copied()
        .chain(groups.last().copied())
        .map(|orbit| (orbit, 0., 0.))
        .collect::<Vec<_>>();
    let mut previous = weights.clone();
    c.tie_square(&mut previous)?;
    let rates = [0.0007, 0.0003, 0.00055];
    for (step, &rate) in rates.iter().enumerate() {
        let x =
            std::array::from_fn::<_, 18, _>(|i| ((i * 23 + step * 11 + 5) % 29 + 1) as f32 / 30.);
        let legal = [[2, 7, 9], [0, 1, 8], [3, 4, 9]][step];
        let mut policy = [0.; 10];
        policy[legal[0]] = 0.25;
        policy[legal[2]] = 0.75;
        let row = Target {
            position: Position {
                features: &x,
                legal: &legal,
            },
            policy: &policy,
            value: &[[0.5, -0.25], [-1., 0.75], [0.25, 1.]][step],
        };
        fit.push_indexed(&[&row], None)?;
        fit.set_learning_rates(&rates[..=step])?;
        let mut w = previous.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
        let loss = |w: &[f64]| objective(c, w, &row);
        let expected_loss = loss(&w);
        let mut expected = Vec::new();
        for (group, m, v) in &mut probes {
            let g = derivative(&mut w, *group, loss);
            *m = 0.9 * *m + 0.1 * g;
            *v = 0.999 * *v + 0.001 * g * g;
            let t = step as i32 + 1;
            let mean = *m / (1. - 0.9_f64.powi(t));
            let variance = *v / (1. - 0.999_f64.powi(t));
            let old = w[group[0]];
            let mut next = old - rate * mean / (variance.sqrt() + 1e-5);
            if policy_range.contains(&group[0]) {
                next -= rate * decay * old;
            }
            expected.push((*group, next));
        }
        let check = |out: &crate::planning::ResidualFit| {
            assert_eq!(out.losses.len(), step + 1);
            assert!((f64::from(out.losses[step]) - expected_loss).abs() < 6e-6);
            for &(group, value) in &expected {
                for i in group {
                    let got = f64::from(out.weights[i]);
                    assert!(
                        (got - value).abs() < 2e-6,
                        "step {step} parameter {i} {got} vs {value}"
                    );
                }
            }
        };
        #[cfg(feature = "cpu-fast")]
        {
            let out = fit.fit_cpu(&weights)?;
            check(&out);
            previous = out.weights;
        }
        #[cfg(feature = "cuda-fast")]
        for mut cuda in [fit.prepare_cuda(0)?, fit.prepare_cuda_winograd(0)?] {
            let out = cuda.fit(&weights)?;
            check(&out);
            cuda.capture()?;
            check(&cuda.fit(&weights)?);
            #[cfg(not(feature = "cpu-fast"))]
            {
                previous = out.weights;
            }
        }
    }
    Ok(())
}

// With zero features the bias-free network has zero parameter gradients.
// This isolates each decay factor, including its place in the average.
#[test]
fn only_policy_weights_decay_before_each_sample() -> Result<(), Error> {
    let c = config();
    let device = default_device();
    let initial: Vec<_> = (0..c.parameters()?)
        .map(|i| ((i % 31) as f32 - 15.) / 32.)
        .collect();
    let agent = PolicyValue::indexed(
        ResidualNet::from_weights(c, &initial, &device)?,
        c.values,
        &device,
        0.25,
    )?;
    let mut fit = agent.distillation();
    let row = Target {
        position: Position {
            features: &[0.; 18],
            legal: &[0, 9],
        },
        policy: &[1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
        value: &[0.5, -0.25],
    };
    for _ in 0..2 {
        fit.push_indexed(&[&row], None)?;
    }
    let average = TailAverage::new(2, 1)?;
    fit.set_learning_rates(&[0.125, 0.0625])?;
    fit.set_policy_decay(4.)?;
    for d in [-1., f64::NAN, f64::INFINITY, f64::MAX, 1e-100, 9.] {
        assert_eq!(fit.set_policy_decay(d), Err(Error::InvalidDecay));
    }
    assert_eq!(
        fit.set_learning_rates(&[0.25, 0.26]),
        Err(Error::InvalidDecay)
    );
    let check = |result: crate::planning::ResidualFit| {
        let end = initial.len() - 9 * c.width * c.values;
        let policy = end - 9 * c.width * c.actions..end;
        assert_eq!(result.weights.len(), initial.len());
        for (i, &w) in result.weights.iter().enumerate() {
            // After the first update one half remains. The next leaves 3/8.
            let factor = if policy.contains(&i) { 7. / 16. } else { 1. };
            assert_eq!(w, initial[i] * factor, "index {i}");
        }
    };
    #[cfg(feature = "cpu-fast")]
    check(fit.fit_cpu_averaged(&initial, average)?);
    #[cfg(feature = "cuda-fast")]
    let backends = [fit.prepare_cuda(0)?, fit.prepare_cuda_winograd(0)?];
    fit.set_policy_decay(0.)?;
    #[cfg(feature = "cpu-fast")]
    assert_eq!(fit.fit_cpu(&initial)?.weights, initial);
    #[cfg(feature = "cuda-fast")]
    for mut trainer in backends {
        trainer.capture()?;
        check(trainer.fit_averaged(&initial, average)?);
    }
    fit.set_policy_decay(5.)?;
    assert_eq!(fit.push_indexed(&[&row], None), Err(Error::InvalidDecay));
    assert_eq!(fit.steps(), 2);
    Ok(())
}
