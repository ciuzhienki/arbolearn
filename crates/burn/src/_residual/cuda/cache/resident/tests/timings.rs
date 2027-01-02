//! Compare float32 convolution plans on the actual device. Include
//! the boundary fences, layout conversion and both heads in every call.

use super::{super::super::ConvForward, *};
use std::time::Instant;

fn measure(batch: &mut CudaResidualBatch<'_>, expected: &[f32]) -> Result<(), Error> {
    batch.capture()?;
    let actual = batch.run()?.read().unwrap();
    assert_eq!(expected.len(), actual.len());
    let mut error = 0_f32;
    for (&x, &y) in expected.iter().zip(&actual) {
        let diff = (x - y).abs();
        assert!(
            diff.is_finite() && diff < 0.0001 * x.abs().max(1.),
            "{x} vs {y}"
        );
        error = error.max(diff);
    }
    let mut times = [0.; 41];
    for t in &mut times {
        let now = Instant::now();
        batch.run()?;
        *t = now.elapsed().as_secs_f64() * 1e6;
    }
    times.sort_unstable_by(f64::total_cmp);
    let p = &batch.ready()?.plan;
    println!(
        "rows={} nchw={} stem={} block={} bytes={} median_us={:.2} p95_us={:.2} max_abs={error:.3e}",
        p.n,
        batch.model.mode == Mode::Winograd,
        p.stem as i32,
        p.block as i32,
        batch.workspace_bytes(),
        times[20],
        times[38]
    );
    Ok(())
}

fn benchmark(model: &CudaResidual, rows: usize) -> Result<(), Error> {
    use cudarc::cudnn::sys::cudnnConvolutionFwdAlgo_t::*;
    let grid = CudaMatrix::from_rows(128, vec![0.; rows * 128], 0).unwrap();
    super::write(&grid, 3);
    let mut batch = model.prepare_resident(grid)?;
    let expected = batch.run()?.read().unwrap();
    let initial = (batch.ready()?.plan.stem, batch.ready()?.plan.block);
    measure(&mut batch, &expected)?;
    let mut plans = vec![initial];
    for block in [
        initial.1,
        CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD,
        CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED,
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
    ] {
        for stem in [
            initial.0,
            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
        ] {
            if plans.contains(&(stem, block)) {
                continue;
            }
            plans.push((stem, block));
            let plan = &batch.ready()?.plan;
            let size = |x, layer: &crate::_residual::cuda::Layer, algo| {
                ConvForward {
                    conv: &model.conv,
                    x,
                    w: &layer.desc,
                    y: &plan.hidden,
                }
                .get_workspace_size(algo)
                .ok()
            };
            let Some(first) = size(&plan.input, &model.weights.stem, stem) else {
                continue;
            };
            let Some(hidden) = size(&plan.hidden, &model.weights.blocks[0].0, block) else {
                continue;
            };
            let bytes = first.max(hidden).max(1);
            if bytes > 256 << 20 {
                continue;
            }
            let active = batch.active.as_deref_mut().ok_or(Error::Dimensions)?;
            active.graph = None;
            active.plan.stem = stem;
            active.plan.block = block;
            active.plan.bytes = bytes;
            batch.bytes = active.plan.resident_bytes()?;
            active.workspace = model
                .stream
                .alloc_zeros(bytes)
                .map_err(|_| Error::Cuda("workspace"))?;
            if let Err(error) = measure(&mut batch, &expected) {
                eprintln!("stem={stem:?} block={block:?} unavailable ({error:?})");
                // A synchronous rejection of an unsupported plan leaves
                // the exchange intact. Stop on actual stream failures.
                batch.observations()?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, NVRTC and cuDNN with Winograd support"]
fn profile_resident_convolutions() -> Result<(), Error> {
    let config = ResidualConfig {
        image: [8, 8, 2],
        width: 64,
        blocks: 2,
        actions: 65,
        values: 1,
    };
    let weights = (0..config.parameters()?)
        .map(|i| ((i * 91 % 701) as f32 - 350.) / 12000.)
        .collect::<Vec<_>>();
    for mode in [Mode::Inference, Mode::Winograd] {
        let model = CudaResidual::load(config, &weights, 0, mode)?;
        for n in [32, 128, 256, 512, 1024] {
            benchmark(&model, n)?;
        }
    }
    Ok(())
}
