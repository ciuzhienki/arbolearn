//! Time complete graph replays with different input gradient kernels.
//! Only a private, uncaptured trainer can change its algorithm.

use super::*;
use crate::{ResidualNet, default_device};
use std::time::Instant;

fn configure(fit: &mut CudaDistillation, dx: Delta) -> Result<bool, Error> {
    assert!(fit.graph.is_none());
    let m = &fit.model;
    let (layer, _) = m.weights.blocks.first().ok_or(Error::Dimensions)?;
    let conv = &mut fit.conv;
    let op = ConvBackwardData {
        conv: &m.conv,
        dx: &conv.plan.hidden,
        w: &layer.desc,
        dy: &conv.plan.hidden,
    };
    let Ok(bytes) = op.get_workspace_size(dx) else {
        return Ok(false);
    };
    if bytes > conv.scratch.len() {
        conv.scratch = m
            .stream
            .alloc_zeros(bytes)
            .map_err(|_| Error::Cuda("input gradient workspace"))?;
    }
    conv.block = Some(InputGradient::Library(dx));
    Ok(true)
}

fn grid(n: usize, i: usize) -> Encoded {
    let inputs = 8 * 8 * 2;
    let mut probabilities = vec![0.; n * 65];
    for (j, policy) in probabilities.as_chunks_mut::<65>().0.iter_mut().enumerate() {
        if let Some(action) = policy.get_mut((j * 29 + i) % 65) {
            *action = 1.;
        }
    }
    Encoded {
        n,
        inputs,
        features: (0..n * inputs)
            .map(|j| ((j * 17 + j / 3 + i * 7) % 127) as f32 / 63. - 1.)
            .collect(),
        illegal: vec![false; n * 65],
        probabilities,
        root_values: None,
        values: (0..n)
            .map(|j| ((j * 7 + i) % 31) as f32 / 16. - 1.)
            .collect(),
    }
}

#[test]
#[ignore = "compare full CUDA fits for different hidden input gradients"]
fn compare_input_gradients() -> Result<(), Error> {
    const STEPS: usize = 48;
    for (n, width) in [(256, 16), (256, 32), (256, 64), (256, 96), (64, 64)] {
        let c = ResidualConfig {
            image: [8, 8, 2],
            width,
            blocks: 2,
            actions: 65,
            values: 1,
        };
        let weights = ResidualNet::new(c, &default_device(), 29)?.export()?;
        let batches: Vec<_> = (0..STEPS).map(|i| grid(n, i)).collect();
        let mut variants = Vec::new();
        for (kind, dx) in [
            (
                "nonfused",
                Delta::CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED,
            ),
            ("fused", Delta::CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD),
            ("one", Delta::CUDNN_CONVOLUTION_BWD_DATA_ALGO_1),
        ] {
            let mut fit = CudaDistillation::build(
                c,
                &batches,
                &[0.0005; STEPS],
                0,
                CudaFitPlan::Winograd,
                Default::default(),
            )?;
            if !configure(&mut fit, dx)? {
                eprintln!("gradient n={n} width={width} kernel={kind} unsupported");
                continue;
            }
            fit.capture()?;
            let first = fit.fit(&weights)?;
            variants.push((kind, fit, first, Vec::new()));
        }
        // The first optimizer update can only affect the second loss.
        // Check that loss against the existing Winograd algorithm.
        let reference = variants.first().ok_or(Error::Dimensions)?.2.losses.clone();
        for (_, _, first, _) in &variants {
            assert_eq!(first.losses.len(), STEPS);
            for (&a, &b) in reference.iter().zip(&first.losses).take(2) {
                assert!((a - b).abs() < 2e-4);
            }
        }
        for _ in 0..21 {
            for (kind, fit, first, times) in &mut variants {
                let start = Instant::now();
                let actual = fit.fit(&weights)?;
                times.push(start.elapsed().as_secs_f64() * 1000.);
                assert!(
                    actual.losses == first.losses && actual.weights == first.weights,
                    "nonrepeatable {kind}"
                );
            }
            variants.rotate_left(1);
        }
        for (kind, fit, first, mut times) in variants {
            times.sort_unstable_by(f64::total_cmp);
            let med = times.get(10).ok_or(Error::Dimensions)?;
            let p95 = times.get(19).ok_or(Error::Dimensions)?;
            let loss = first.losses.last().ok_or(Error::Dimensions)?;
            eprintln!(
                "gradient n={n} width={width} kernel={kind} median={med:.3} p95={p95:.3} loss={loss:.7} scratch={}",
                fit.conv.scratch.len()
            );
        }
    }
    Ok(())
}
