//! Verify the two losses independently, then compare updates across trainers.

use super::*;
use crate::{Mlp, default_device, planning::Position};

#[test]
fn value_examples_keep_separate_labels_and_coordinates() -> Result<(), Error> {
    let device = default_device();
    let mut agent = PolicyValue::indexed(Mlp::new(1, 8, 3, &device, 5)?, 1, &device, 0.01)?;
    let root = Position {
        features: &[0.13],
        legal: &[0, 1],
    };
    let child = Position {
        features: &[-0.4],
        legal: &[0, 1],
    };
    let target = Target {
        position: root,
        policy: &[1., 0.],
        value: &[-0.75],
    };
    let examples: &[(&[f32], &[f64])] = &[(child.features, &[0.8])];
    let predictions = agent.model().export()?;
    for w in [-0., -0.3, 1., 2., f32::NAN, f32::INFINITY] {
        assert!(matches!(
            agent.prepare_mixed_indexed(&[&target], examples, w),
            Err(Error::ValueWeight)
        ));
    }
    assert!(matches!(
        agent.prepare_mixed_indexed(&[&target], &[], 0.25),
        Err(Error::Dimensions)
    ));
    for v in [&[f64::NAN][..], &[f64::MAX][..], &[][..], &[0., 0.][..]] {
        assert!(matches!(
            agent.prepare_mixed_indexed(&[&target], &[(child.features, v)], 0.25),
            Err(Error::ValueTarget)
        ));
        assert!(matches!(
            agent.prepare_mixed_indexed(&[&Target { value: v, ..target }], examples, 0.25),
            Err(Error::ValueTarget)
        ));
    }
    assert_eq!(agent.model().export()?.data, predictions.data);
    let batch = agent.prepare_mixed_indexed(&[&target], examples, 0.25)?;
    let pred = agent.evaluator().predict_indexed(&[root, child])?;
    let [r, c] = pred.as_slice() else {
        return Err(Error::Dimensions);
    };
    let expected = -r.policy.first().ok_or(Error::Output)?.ln()
        + 0.25 * (r.value.first().ok_or(Error::Output)? + 0.75).powi(2)
        + 0.75 * (c.value.first().ok_or(Error::Output)? - 0.8).powi(2);
    let loss = agent.update_prepared(&batch)?;
    assert!(
        (f64::from(loss) - expected).abs() < 2e-5,
        "{loss} {expected}"
    );
    Ok(())
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
#[test]
fn combined_gradient_matches_burn_across_a_pair_boundary() -> Result<(), Error> {
    // One worker packs 34 forward rows into chunks of 16, crossing
    // the root boundary in the second chunk.
    #[cfg(feature = "cpu-fast")]
    {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(|_| Error::Dimensions)?;
        pool.install(compare_trainers)
    }
    #[cfg(not(feature = "cpu-fast"))]
    compare_trainers()
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
#[allow(clippy::indexing_slicing)]
fn compare_trainers() -> Result<(), Error> {
    use crate::{ResidualConfig, ResidualNet};
    let c = ResidualConfig {
        image: [1; 3],
        width: 1,
        blocks: 0,
        actions: 2,
        values: 2,
    };
    let mut weights = vec![0.; c.parameters()?];
    weights[4] = 0.5;
    weights[9..].copy_from_slice(&[1., -1., 0.25, -0.5]);
    let device = default_device();
    let mut agent = PolicyValue::indexed(
        ResidualNet::from_weights(c, &weights, &device)?,
        2,
        &device,
        0.003,
    )?;
    // An uneven batch with independent features and labels exposes
    // a repeated first row or an offset relative to the wrong shard.
    let data: Vec<_> = (0..17)
        .map(|i| {
            let u = i as f32 / 17.;
            let t = f64::from(u);
            (
                [0.5 + u],
                [2. - u * 0.7],
                [0.85 - t, -0.8 + t * 0.6],
                [-0.2 + t * 0.8, 0.7 - t],
            )
        })
        .collect();
    let roots: Vec<_> = data
        .iter()
        .map(|(x, _, y, _)| Target {
            position: Position {
                features: x,
                legal: &[0, 1],
            },
            policy: &[0.25, 0.75],
            value: y,
        })
        .collect();
    let rows: Vec<_> = roots.iter().collect();
    let values: Vec<_> = data
        .iter()
        .map(|(_, x, _, y)| (x.as_slice(), y.as_slice()))
        .collect();
    let targets: Vec<_> = roots
        .iter()
        .zip(&values)
        .map(|(&row, &(_, v))| Target { value: v, ..row })
        .collect();
    let children: Vec<_> = targets.iter().collect();
    let features: Vec<_> = values.iter().map(|&(x, _)| x).collect();
    let mut plan = agent.distillation();
    assert_eq!(
        plan.push_mixed_indexed(&rows, &values, 1.),
        Err(Error::ValueWeight)
    );
    assert_eq!(
        plan.push_mixed_indexed(&rows, &values[..3], 0.25),
        Err(Error::Dimensions)
    );
    assert_eq!(plan.steps(), 0);
    plan.push_mixed_indexed(&rows, &values, 0.8)?;
    plan.push_indexed(&children, Some(&features))?;
    plan.push_mixed_indexed(&rows, &values, 0.2)?;
    let fits = [
        #[cfg(feature = "cpu-fast")]
        plan.fit_cpu(&weights)?,
        #[cfg(feature = "cuda-fast")]
        {
            let mut trainer = plan.prepare_cuda(0)?;
            let direct = trainer.fit(&weights)?;
            trainer.capture()?;
            let graph = trainer.fit(&weights)?;
            assert_eq!(direct.losses, graph.losses);
            assert_eq!(direct.weights, graph.weights);
            graph
        },
    ];
    let mut expected = Vec::new();
    for w in [Some(0.8), None, Some(0.2)] {
        let batch = if let Some(w) = w {
            agent.prepare_mixed_indexed(&rows, &values, w)?
        } else {
            agent.prepare_indexed(&children, Some(&features))?
        };
        expected.push(agent.update_prepared(&batch)?);
    }
    let trained = agent.model().export()?;
    for fit in fits {
        assert_eq!(fit.weights.len(), trained.len());
        assert_eq!(fit.losses.len(), expected.len());
        for (x, y) in fit
            .losses
            .iter()
            .zip(&expected)
            .chain(fit.weights.iter().zip(&trained))
        {
            assert!((x - y).abs() < 3e-5, "{x} != {y}");
        }
    }
    Ok(())
}
