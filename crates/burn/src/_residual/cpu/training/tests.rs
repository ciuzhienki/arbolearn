//! Cross-check gradients and complete training runs.

use super::*;
use crate::{
    PolicyValue, default_device,
    planning::{Position, Target},
};

fn observations(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 37 % 19) + 1) as f32 / 20.).collect()
}

#[test]
fn derivatives_match_centered_differences_on_every_coefficient() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [3, 5, 2],
        width: 2,
        blocks: 1,
        actions: 3,
        values: 2,
    };
    let mut weights = observations(c.parameters()?);
    for x in &mut weights {
        *x *= 0.06;
    }
    // Strictly positive filters and observations keep all activations away from the kink.
    let batch = Encoded {
        n: 1,
        inputs: 30,
        features: observations(60),
        illegal: vec![false, true, false],
        probabilities: vec![0.25, 0., 0.75],
        values: vec![-0.4, 0.6],
        root_values: None,
    };
    let mut worker = Worker::new(c, 2)?;
    let (trunk, heads) = Trunk::pack(c, &weights)?;
    worker.run(&trunk, heads, &batch, 0, Layout::Features)?;
    let loss = |w: &[f32]| -> Result<f64, Error> {
        let y = CpuResidual::from_weights(c, w)?.predict(&batch.features)?;
        let log_z = (f64::from(y[0]).exp() + f64::from(y[2]).exp()).ln();
        let ce = log_z - 0.25 * f64::from(y[0]) - 0.75 * f64::from(y[2]);
        let mse = ((f64::from(y[8]) + 0.4).powi(2) + (f64::from(y[9]) - 0.6).powi(2)) * 0.5;
        Ok(ce + mse)
    };
    assert!((loss(&weights)? - f64::from(worker.loss)).abs() < 1e-6);
    for i in 0..weights.len() {
        let saved = weights[i];
        let eps = 0.001;
        weights[i] = saved + eps;
        let a = loss(&weights)?;
        weights[i] = saved - eps;
        let b = loss(&weights)?;
        weights[i] = saved;
        let numeric = ((a - b) / f64::from(2. * eps)) as f32;
        assert!(
            (worker.grad[i] - numeric).abs() < 0.00025,
            "weight {i}: {} vs {numeric}",
            worker.grad[i]
        );
    }
    Ok(())
}

#[test]
fn losses_and_updates_follow_burn_for_uneven_joint_and_paired_batches() -> Result<(), Error> {
    let device = default_device();
    for (shape, width, blocks) in [([1, 1, 1], 1, 0), ([3, 5, 3], 3, 2), ([5, 4, 2], 16, 1)] {
        let c = ResidualConfig {
            image: shape,
            width,
            blocks,
            actions: 3,
            values: 2,
        };
        let net = ResidualNet::new(c, &device, 148)?;
        let initial = net.export()?;
        let mut agent = PolicyValue::indexed(net, 2, &device, 0.001)?;
        let k = shape.iter().product::<usize>();
        let data = observations(k * 10);
        let cases = data
            .chunks_exact(k)
            .enumerate()
            .map(|(i, features)| Target {
                position: Position {
                    features,
                    legal: &[2, 0],
                },
                policy: if i % 2 == 0 {
                    &[0.9, 0., 0.1]
                } else {
                    &[0., 0., 1.]
                },
                value: &[0.75, -0.3],
            })
            .collect::<Vec<_>>();
        let rows = cases.iter().collect::<Vec<_>>();
        let features = rows
            .iter()
            .rev()
            .map(|t| t.position.features)
            .collect::<Vec<_>>();
        let mut schedule = agent.distillation();
        assert_eq!(schedule.fit_cpu(&initial).unwrap_err(), Error::EmptyBatch);
        assert!(schedule.push_indexed(&[], None).is_err());
        assert!(schedule.push_indexed(&rows, Some(&features[..1])).is_err());
        assert_eq!(schedule.steps(), 0);
        let mut prefix = None;
        for i in 0..2 {
            schedule.push_indexed(&rows[..3], None)?;
            schedule.push_indexed(&rows[..5], Some(&features[..5]))?;
            if i == 0 {
                prefix = Some(schedule.fit_cpu(&initial)?);
            }
        }
        assert!(schedule.fit_cpu(&[]).is_err());
        assert_eq!(schedule.steps(), 4);
        let packed = schedule.fit_cpu(&initial)?;
        let averaged = schedule.fit_cpu_averaged(&initial, TailAverage::new(2, 2)?)?;
        assert_eq!(averaged.losses, packed.losses);
        for ((a, b), actual) in prefix
            .ok_or(Error::EmptyBatch)?
            .weights
            .iter()
            .zip(&packed.weights)
            .zip(&averaged.weights)
        {
            assert_eq!(*actual, ((f64::from(*a) + f64::from(*b)) * 0.5) as f32);
        }
        assert_eq!(
            schedule
                .fit_cpu_averaged(&initial, TailAverage::new(3, 2)?)
                .unwrap_err(),
            Error::InvalidInterval,
        );
        let repeat = schedule.fit_cpu(&initial)?;
        assert_eq!(packed.weights, repeat.weights);
        assert_eq!(packed.losses, repeat.losses);
        // Rates apply to the optimizer update, after measuring this
        // batch's loss. Changing only the last rate preserves all losses.
        schedule.set_learning_rates(&[0.001, 0.001, 0.001, 0.0001])?;
        let decayed = schedule.fit_cpu(&initial)?;
        assert_eq!(decayed.losses, packed.losses);
        assert_ne!(decayed.weights, packed.weights);
        assert_eq!(
            schedule.set_learning_rates(&[1.; 3]),
            Err(Error::Dimensions)
        );
        for bad in [f64::INFINITY, f64::NAN, f64::MAX, 1e-300, 0., -1.] {
            assert_eq!(
                schedule.set_learning_rates(&[1., 1., bad, 1.]),
                Err(Error::InvalidRate)
            );
        }
        assert_eq!(schedule.fit_cpu(&initial)?.weights, decayed.weights);
        schedule.set_learning_rates(&[0.001; 4])?;
        assert_eq!(schedule.fit_cpu(&initial)?.weights, packed.weights);
        assert_eq!(initial, agent.model().export()?);
        let mut expected = vec![];
        for _ in 0..2 {
            expected.push(agent.update_indexed(&rows[..3])?);
            expected.push(agent.update_indexed_pairs(&rows[..5], &features[..5])?);
        }
        let reference = agent.model().export()?;
        let diff = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max)
        };
        assert!(
            diff(&packed.losses, &expected) < 1e-4,
            "{shape:?} {:?} {expected:?}",
            packed.losses
        );
        assert!(
            diff(&packed.weights, &reference) < 1e-4,
            "{shape:?} {}",
            diff(&packed.weights, &reference)
        );
    }
    Ok(())
}

#[test]
fn failures_do_not_publish_partial_fits() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [1; 3],
        width: 1,
        blocks: 0,
        actions: 1,
        values: 1,
    };
    let agent = PolicyValue::indexed(
        ResidualNet::new(c, &default_device(), 0)?,
        1,
        &default_device(),
        0.001,
    )?;
    let mut schedule = agent.distillation();
    let mut row = Target {
        position: Position {
            features: &[0.5],
            legal: &[0],
        },
        policy: &[1.],
        value: &[1.],
    };
    let weights = agent.model().export()?;
    schedule.push_indexed(&[&row], None)?;
    let overflow = [f64::from(f32::MAX)];
    row.value = &overflow;
    schedule.push_indexed(&[&row], None)?;
    assert_eq!(
        schedule.fit_cpu(&weights).unwrap_err(),
        Error::NonFiniteLoss
    );
    assert_eq!(weights, agent.model().export()?);
    Ok(())
}

#[test]
fn bounded_worker_scratch_preserves_gradients_when_a_chunk_crosses_the_pair_boundary()
-> Result<(), Error> {
    let c = ResidualConfig {
        image: [2, 3, 1],
        width: 3,
        blocks: 1,
        actions: 2,
        values: 1,
    };
    let n = 51;
    let weights = ResidualNet::new(c, &default_device(), 99)?.export()?;
    let batch = Encoded {
        n,
        inputs: 6,
        features: observations(12 * n),
        illegal: vec![false; 2 * n],
        probabilities: [0.25, 0.75].repeat(n),
        values: vec![0.5; n],
        root_values: None,
    };
    let (model, head) = Trunk::pack(c, &weights)?;
    let mut full = Worker::new(c, 2 * n)?;
    full.run(&model, head, &batch, 0, Layout::Features)?;
    for threads in [1, 2, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut workers = vec![];
        let mut grad = vec![0.; weights.len()];
        for _ in 0..2 {
            let loss = pool.install(|| {
                accumulate(
                    &model,
                    head,
                    &mut workers,
                    &batch,
                    &mut grad,
                    Layout::Features,
                )
            })?;
            assert!(workers.len() <= threads && workers.iter().all(|w| w.n <= 16));
            assert!((loss - full.loss).abs() < 1e-5);
            for (x, y) in grad.iter().zip(&full.grad) {
                assert!((x - y).abs() < 1e-5, "{x} vs {y}");
            }
        }
    }
    Ok(())
}

#[test]
fn gated_gradients_preserve_open_lanes_and_clear_closed_lanes() {
    let values = [f32::NAN, -0., 0., 1., f32::INFINITY, -1., f32::NEG_INFINITY];
    let mut grad = Vec::new();
    let mut outputs = Vec::new();
    let mut expected = Vec::new();
    for g in values {
        for y in values {
            grad.push(g);
            outputs.push(y);
            expected.push(if y <= 0. { 0 } else { g.to_bits() });
        }
    }
    super::gate(&mut grad, &outputs);
    assert!(grad.iter().map(|v| v.to_bits()).eq(expected));
}

#[test]
fn sparse_heads_keep_public_order_and_both_adjoints() -> Result<(), Error> {
    // One full chunk, with masks differing across rows, including a
    // single legal action, a never-legal column and an extra pass slot.
    for (inputs, slots) in [(128, 32), (257, 65), (1024, 65), (2048, 128)] {
        let c = ResidualConfig {
            image: [1, inputs, 1],
            width: 1,
            blocks: 0,
            actions: slots,
            values: 2,
        };
        let n = 16;
        let size = inputs * slots;
        let mut batch = Encoded {
            n,
            inputs,
            features: observations(inputs * n),
            illegal: vec![true; n * slots],
            probabilities: vec![0.; n * slots],
            values: observations(n * c.values),
            root_values: None,
        };
        for i in 0..n {
            let best = (i * 11 + slots - 1) % slots;
            batch.probabilities[i * slots + best] = 1.;
            for j in 0..=i % 6 {
                batch.illegal[i * slots + (best + j) % slots] = false;
            }
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let choose =
            |b: &Encoded, tied| pool.install(|| Layout::choose(c, std::slice::from_ref(b), tied));
        let expected = if cfg!(target_arch = "aarch64") {
            Layout::Actions
        } else {
            Layout::Features
        };
        assert_eq!(choose(&batch, false), expected);
        assert_eq!(choose(&batch, true), Layout::Features);

        let mut weights = observations(size + c.values * inputs);
        for v in &mut weights {
            *v = (*v - 0.5) * 0.013;
        }
        let run = |data: &[f32], layout| -> Result<_, Error> {
            let mut grad = vec![f32::NAN; weights.len()];
            let mut dx = vec![f32::NAN; n * inputs];
            let loss = objective::Heads {
                c,
                layout,
                weights: data,
                grad: &mut grad,
                scores: &mut vec![0.; n * slots],
            }
            .backward(&batch.features, &mut dx, &batch, 0)?;
            Ok((loss, grad, dx))
        };
        let (loss, grad, dx) = run(&weights, Layout::Features)?;
        let mut reordered = weights.clone();
        let mut scratch = vec![0.; size];
        policy::transpose(&mut reordered[..size], &mut scratch, slots);
        let (new_loss, mut dw, new_dx) = run(&reordered, Layout::Actions)?;
        policy::transpose(&mut dw[..size], &mut scratch, inputs);
        policy::transpose(&mut reordered[..size], &mut scratch, inputs);
        assert_eq!(reordered, weights);
        for (&x, &y) in grad
            .iter()
            .zip(&dw)
            .chain(dx.iter().zip(&new_dx))
            .chain(std::iter::once((&loss, &new_loss)))
        {
            if cfg!(target_arch = "aarch64") {
                assert_eq!(x.to_bits(), y.to_bits());
            } else {
                assert!((x - y).abs() <= 1e-5 * (1. + x.abs()));
            }
        }
        batch.illegal.fill(false);
        assert_eq!(choose(&batch, false), Layout::Features);
    }
    Ok(())
}

#[test]
fn sparse_fit_restores_public_order_after_decay_and_averaging() -> Result<(), Error> {
    // Odd action count, a separate critic and three different supervision
    // patterns. The pass slot is always masked, but participates in decay.
    let c = ResidualConfig {
        image: [8, 8, 1],
        width: 2,
        blocks: 1,
        actions: 65,
        values: 2,
    };
    let n = 16;
    let inputs = 64;
    let initial = ResidualNet::new(c, &default_device(), 221)?.export()?;
    let mut batches = Vec::new();
    for i in 0..3 {
        let mut illegal = vec![true; n * c.actions];
        let mut probabilities = vec![0.; illegal.len()];
        for j in 0..n {
            let k = j * c.actions + (j * 13 + i) % 62;
            illegal[k..k + 3].fill(false);
            probabilities[k + i] = 1.;
        }
        batches.push(Encoded {
            n,
            inputs,
            features: observations(inputs * n * if i == 0 { 1 } else { 2 }),
            illegal,
            probabilities,
            values: [0.5, -0.5].repeat(n),
            root_values: (i == 2).then(|| crate::planning::RootValues {
                labels: [-0.8, 0.8].repeat(n),
                weight: 0.2,
            }),
        });
    }
    let plan = TailAverage::new(2, 1)?;
    let rates = [0.0032, 0.0024, 0.0016];
    let regularization = crate::_residual::Regularization {
        policy_decay: 1.5,
        square: None,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let fit = |layout| fit_checked(c, &initial, &batches, &rates, plan, regularization, layout);
        let dense = fit(Layout::Features)?;
        let sparse = fit(Layout::Actions)?;
        let actual = fit_cpu(c, &initial, &batches, &rates, plan, regularization)?;
        assert_ne!(dense.weights, initial);
        assert_eq!(actual.weights, dense.weights);
        assert_eq!(actual.losses, dense.losses);
        for (&a, &b) in dense
            .weights
            .iter()
            .zip(&sparse.weights)
            .chain(dense.losses.iter().zip(&sparse.losses))
        {
            if cfg!(target_arch = "aarch64") {
                assert_eq!(a.to_bits(), b.to_bits());
            } else {
                assert!((a - b).abs() < 5e-5 * (1. + a.abs()), "{a} != {b}");
            }
        }
        Ok(())
    })
}

#[test]
fn sparse_fit_still_checks_masked_logits() -> Result<(), Error> {
    let c = ResidualConfig {
        image: [1, 128, 1],
        width: 1,
        blocks: 0,
        actions: 32,
        values: 1,
    };
    let mut initial = vec![0.; c.parameters()?];
    initial[4] = 1e20;
    initial[9 + 31] = 1e20;
    let n = 16;
    let mut batch = Encoded {
        n,
        inputs: 128,
        features: vec![1.; 128 * n],
        illegal: vec![true; n * c.actions],
        probabilities: vec![0.; n * c.actions],
        values: vec![0.; n],
        root_values: None,
    };
    for i in 0..n {
        batch.illegal[i * c.actions] = false;
        batch.probabilities[i * c.actions] = 1.;
    }
    let result = fit_checked(
        c,
        &initial,
        &[batch],
        &[0.01],
        TailAverage::new(1, 1)?,
        Default::default(),
        Layout::Actions,
    );
    assert_eq!(result.unwrap_err(), Error::NonFiniteLoss);
    Ok(())
}
