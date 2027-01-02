//! Rotate fresh encoding, device-resident mini-batches and grouped loss reads. Every trial starts from the same network with empty Adam moments.

use super::*;
use arbolearn_burn::planning::PreparedBatch;

pub(super) fn difference(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() || b.iter().chain(a).any(|x| !x.is_finite()) {
        return Err("invalid training result".into());
    }
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max))
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
fn measure(
    fit: impl FnOnce() -> std::result::Result<
        arbolearn_burn::planning::ResidualFit,
        arbolearn_burn::Error,
    >,
) -> Result<(Vec<f32>, Vec<f32>, f64)> {
    let start = Instant::now();
    let fitted = fit()?;
    Ok((
        fitted.losses,
        fitted.weights,
        start.elapsed().as_secs_f64() * 1000.,
    ))
}

fn train(
    agent: &mut Agent,
    cases: &[Case],
    schedule: &Schedule,
    batches: &[PreparedBatch],
    method: &str,
) -> Result<Vec<f32>> {
    Ok(match method {
        "fresh" => (0..batches.len())
            .map(|i| schedule.step(agent, cases, i))
            .collect::<Result<_>>()?,
        "prepared" => batches
            .iter()
            .map(|b| agent.update_prepared(b))
            .collect::<std::result::Result<_, _>>()?,
        "grouped" => agent.fit_prepared(batches)?,
        _ => return Err("unknown training method".into()),
    })
}

pub(super) fn compare(
    initialize: impl Fn() -> Result<Agent>,
    device: &Device,
    cases: &[Case],
    schedule: &Schedule,
    repeats: usize,
) -> Result<()> {
    let setup = initialize()?;
    sync(device)?;
    let start = Instant::now();
    let batches = (0..schedule.policy.len())
        .map(|i| {
            schedule.with_labels(cases, i, |labels| {
                Ok(setup.prepare_targets(&labels.policy, labels.values.as_deref())?)
            })
        })
        .collect::<Result<Vec<_>>>()?;
    sync(device)?;
    println!(
        "steps={} prepare_ms={:.4}",
        batches.len(),
        start.elapsed().as_secs_f64() * 1000.
    );
    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    let (packed, initial) = {
        let start = Instant::now();
        let plan = schedule.pack(&setup, cases, batches.len(), None)?;
        println!(
            "packed_prepare_ms={:.4}",
            start.elapsed().as_secs_f64() * 1000.
        );
        (plan, setup.model().export()?)
    };
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
    let (mut immediate, mut captured) = {
        let start = Instant::now();
        let immediate = packed.prepare_cuda(0)?;
        let first = start.elapsed();
        let mut captured = packed.prepare_cuda(0)?;
        let second = start.elapsed();
        captured.capture()?;
        println!(
            "cudnn_ms={:.4} cudnn_repeat_ms={:.4} capture_ms={:.4}",
            first.as_secs_f64() * 1000.,
            (second - first).as_secs_f64() * 1000.,
            (start.elapsed() - second).as_secs_f64() * 1000.,
        );
        (immediate, captured)
    };
    let batches = batches.as_slice();
    let mut reference = None;
    #[cfg(feature = "cpu-fast")]
    let mut order = ["fresh", "prepared", "grouped", "packed"];
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
    let mut order = ["fresh", "prepared", "grouped", "immediate", "graph"];
    #[cfg(not(any(feature = "cpu-fast", feature = "cuda-fast")))]
    let mut order = ["fresh", "prepared", "grouped"];
    for trial in 0..=repeats {
        for method in order {
            let mut agent = initialize()?;
            sync(device)?;
            let mut ordinary = move || -> Result<_> {
                let start = Instant::now();
                let losses = train(&mut agent, cases, schedule, batches, method)?;
                sync(device)?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                Ok((losses, agent.model().export()?, ms))
            };
            let (losses, weights, ms) = match method {
                #[cfg(feature = "cpu-fast")]
                "packed" => measure(|| packed.fit_cpu(&initial))?,
                #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
                "immediate" => measure(|| immediate.fit(&initial))?,
                #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
                "graph" => measure(|| captured.fit(&initial))?,
                _ => ordinary()?,
            };
            let (initial, params) =
                reference.get_or_insert_with(|| (losses.clone(), weights.clone()));
            let loss = difference(initial, &losses)?;
            let delta = difference(params, &weights)?;
            println!(
                "method={method} trial={trial} ms={ms:.4} max_loss_delta={loss:.6e} max_weight_delta={delta:.6e}"
            );
        }
        order.rotate_left(1);
    }
    Ok(())
}
