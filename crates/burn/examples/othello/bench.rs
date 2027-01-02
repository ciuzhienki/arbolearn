//! Send frozen parameters and outputs to the independent JAX check.

#[path = "../../bench/metadata.rs"]
mod metadata;

use super::*;
use arbolearn_burn::{Device, Network};
use burn::tensor::{Tensor, TensorData};
use serde_json::json;
use std::time::Instant;

// Each variant must complete the same host read before stopping its timer.
fn predictions(
    repeats: usize,
    elements: usize,
    mut run: impl FnMut() -> Result<Vec<f32>>,
) -> Result<(Vec<f64>, Vec<f32>)> {
    let mut times = Vec::new();
    let mut first = None;
    for _ in 0..=repeats {
        let start = Instant::now();
        let output = run()?;
        times.push(start.elapsed().as_secs_f64() * 1000.);
        if output.len() != elements || output.iter().any(|x| !x.is_finite()) {
            return Err("invalid prediction".into());
        }
        if first.get_or_insert_with(|| output.clone()) != &output {
            return Err("inconsistent repeated prediction".into());
        }
    }
    Ok((times, first.ok_or("missing prediction")?))
}

pub(super) fn measure(
    model: ResidualNet,
    cases: &[Case],
    device: &Device,
    reduce: bool,
    repeats: usize,
) -> Result<()> {
    let model = if reduce {
        model.with_reduction_heads()
    } else {
        model
    };
    let config = model.config();
    let weights = model.export()?;
    let prepare = Instant::now();
    #[cfg(feature = "cpu-fast")]
    let (prepared, backend) = (model.prepare_cpu()?, "Winograd");
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu")))]
    let (prepared, backend) = (model.prepare_cuda(0)?, "cuDNN");
    let packed_setup_ms = if cfg!(any(
        feature = "cpu-fast",
        all(feature = "cuda-fast", not(feature = "cpu"))
    )) {
        device.sync()?;
        Some(prepare.elapsed().as_secs_f64() * 1000.)
    } else {
        None
    };
    let mut batches = Vec::new();
    for n in [1, 32, 128] {
        let batch = cases.get(..n).ok_or("short batch")?;
        let pixels = batch
            .iter()
            .flat_map(|case| Planes.features(&case.root.state))
            .collect::<Vec<_>>();
        let moves = batch
            .iter()
            .map(|case| &case.root.actions)
            .collect::<Vec<_>>();
        let input =
            Tensor::<2>::from_data(TensorData::new(pixels.clone(), [n, model.inputs()]), device);
        // Synchronize input construction. Each timed call also reads the complete output back to the CPU.
        device.sync()?;
        let elements = n * model.outputs();
        let (times, first) = predictions(repeats, elements, || {
            model
                .forward(input.clone())
                .try_into_data()?
                .try_into_vec::<f32>()
                .map_err(|_| "unreadable prediction".into())
        })?;

        #[cfg_attr(
            not(any(feature = "cpu-fast", all(feature = "cuda-fast", not(feature = "cpu")))),
            allow(unused_mut)
        )]
        let mut row =
            json!({"rows": n, "features": pixels, "actions": moves, "ms": times, "output": first});
        #[cfg(any(feature = "cpu-fast", all(feature = "cuda-fast", not(feature = "cpu"))))]
        {
            let (mut times, packed) =
                predictions(repeats, elements, || Ok(prepared.predict(&pixels)?))?;
            let worst = packed
                .iter()
                .zip(&first)
                .map(|(a, b)| (a - b).abs())
                .fold(0_f32, f32::max);
            row.as_object_mut().ok_or("missing row")?.insert(
                "packed".into(),
                json!({"name":backend,"ms":times,"output":packed,
                "upload":cfg!(not(feature="cpu"))}),
            );
            let cold = times.remove(0);
            times.sort_by(f64::total_cmp);
            let at = |i| times.get(i).copied().ok_or("short timing run");
            let median = f64::midpoint(at((repeats - 1) / 2)?, at(repeats / 2)?);
            let p95 = at(repeats - 1 - repeats / 20)?;
            eprintln!(
                "{backend}, width {}, batch {n}, first {cold:.4}, median {median:.4}, p95 {p95:.4}, max error {worst:e}",
                config.width
            );
            if worst > 2e-5 && (reduce || cfg!(feature = "cpu-fast")) {
                return Err("different forward pass".into());
            }
        }
        #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
        {
            let start = Instant::now();
            let mut graph = arbolearn_burn::profile::Predictor::residual(
                config,
                &weights,
                reduce,
                TensorData::new(pixels, [n, model.inputs()]),
            )?;
            let setup_ms = start.elapsed().as_secs_f64() * 1000.;
            let (times, output) = predictions(repeats, elements, || Ok(graph.predict(None)?))?;
            if !output
                .iter()
                .zip(&first)
                .all(|(a, b)| (a - b).abs() <= 2e-5 * (1. + b.abs()))
            {
                return Err("graph differs from the Burn forward pass".into());
            }
            row.as_object_mut().ok_or("missing row")?.insert(
                "graph".into(),
                json!({"name":"Burn CUDA Graph","ms":times,"output":output,"setup_ms":setup_ms}),
            );
        }
        batches.push(row);
    }
    let data = json!({
        "backend": metadata::backend(), "build":metadata::build(device),
        "packed_setup_ms": packed_setup_ms,
        "reduce": reduce, "width": config.width, "blocks": config.blocks,
        "weights": weights, "batches": batches
    });
    println!("{data}");
    Ok(())
}

// Alternate the same roots and weights, including the tree, encoding, masks, and all model calls. Build the packed snapshot once before the trial.
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
pub(super) fn compare<M: Clone>(
    tensor: &Frozen,
    packed: &Prediction<M, Planes>,
    cases: &[Case],
) -> Result<()> {
    for visits in [8, 32, 128] {
        let mut results = [None, None];
        let mut times = [Vec::new(), Vec::new()];
        for i in 0..6 {
            for side in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                let moves = if side == 0 {
                    search(tensor, cases, visits)?
                } else {
                    search(packed, cases, visits)?
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                let sample = times.get_mut(side).ok_or("timer")?;
                let result = results.get_mut(side).ok_or("results")?;
                if i > 0 {
                    sample.push(elapsed);
                }
                if result.get_or_insert_with(|| moves.clone()) != &moves {
                    return Err("inconsistent repeated recommendations".into());
                }
            }
        }
        let [Some(left), Some(right)] = results else {
            return Err("missing results".into());
        };
        let different = left.iter().zip(&right).filter(|(a, b)| a != b).count();
        score(cases, left, "Tensor")?;
        score(cases, right, "Packed")?;
        let [a, b] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().ok_or("empty timings")
        });
        eprintln!(
            "{visits} visits, tensor {:.4} ms, packed {:.4} ms, changed {different}/{}",
            a?,
            b?,
            cases.len()
        );
    }
    Ok(())
}
