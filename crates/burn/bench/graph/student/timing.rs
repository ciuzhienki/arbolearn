//! Within-process fit comparison for crates/bench/compare/cubecl/gradient_clocks.py.
//! Each timing covers a reset, twelve updates, all losses and a final fence.

use super::{
    Device, Error, Mlp, PolicyValue, PreparedBatch, ResidualNet, Snapshot, eager_cuda, residual,
    targets,
};
use crate::{MlpWeights, planning::profile::Student};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const STEPS: usize = 12;
const PAIRS: usize = 6;
const FITS: usize = 64;
const RATE: f64 = 0.002;
// Warm both arms for the same wall time before each block. A short
// warmup can leave the GPU changing clocks during the measured fits.
const WARMUP: Duration = Duration::from_millis(2200);

struct Case {
    model: &'static str,
    rows: usize,
    width: usize,
    separate: bool,
}

fn unix_ns() -> Result<u128, Error> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .map_err(|_| Error::Output)
}

fn deviation(kind: &str, actual: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(actual.len(), reference.len());
    let mut peak = 0.0f32;
    for (i, (x, y)) in actual.iter().zip(reference).enumerate() {
        let error = (x - y).abs();
        assert!(error < 2e-5 * (1. + y.abs()), "{kind} {i}, {x} vs {y}");
        peak = peak.max(error);
    }
    peak
}

struct Block {
    recorded: bool,
    first_call: Option<u128>,
    warmups: usize,
    start: u128,
    end: u128,
    times: Vec<u128>,
    loss_peak: f32,
}

impl Block {
    fn new(recorded: bool) -> Self {
        Self {
            recorded,
            first_call: None,
            warmups: 0,
            start: 0,
            end: 0,
            times: Vec::with_capacity(FITS),
            loss_peak: 0.,
        }
    }
}

// Long separate blocks can settle at very different SM clocks. The
// interleaved diagnostic alternates *synchronized* fits in one window.
// It measures a mixed workload. It cannot establish sustained throughput
// for either learner in isolation.
fn window(
    blocks: &mut [Block],
    mut run: impl FnMut(bool) -> Result<(u128, f32), Error>,
) -> Result<(), Error> {
    let prime = Instant::now();
    loop {
        for block in &mut *blocks {
            let (elapsed, error) = run(block.recorded)?;
            block.loss_peak = block.loss_peak.max(error);
            block.first_call.get_or_insert(elapsed);
            block.warmups += 1;
        }
        if prime.elapsed() >= WARMUP {
            break;
        }
    }
    let start = unix_ns()?;
    for _ in 0..FITS {
        for block in &mut *blocks {
            let (elapsed, error) = run(block.recorded)?;
            block.loss_peak = block.loss_peak.max(error);
            block.times.push(elapsed);
        }
    }
    let end = unix_ns()?;
    for block in blocks {
        block.start = start;
        block.end = end;
    }
    Ok(())
}

fn measure<M: Snapshot, G>(
    case: Case,
    make: impl FnOnce(&Device) -> Result<M, Error>,
    record: impl Fn(&PolicyValue<M>, &[PreparedBatch], usize) -> Result<G, Error>,
    fit: impl Fn(&mut G) -> Result<Vec<f32>, Error>,
    export: impl Fn(&M) -> Result<Vec<f32>, Error>,
    weights: impl Fn(&G) -> Result<Vec<f32>, Error>,
) -> Result<(), Error> {
    let interleaved = match std::env::var_os("ARBOLEARN_BURN_FIT_INTERLEAVE") {
        None => false,
        Some(flag) if flag == "1" => true,
        Some(_) => return Err(Error::Dimensions),
    };
    let device = Device::cuda(0);
    if !eager_cuda(&device) {
        return Err(Error::Dimensions);
    }
    let wait = || {
        device
            .sync()
            .map_err(|_| Error::Cuda("waiting for policy fit"))
    };
    wait()?;
    let start = Instant::now();
    let mut learner = PolicyValue::indexed(make(&device)?, 2, &device, RATE)?;
    let batches = (0..STEPS)
        .map(|i| {
            targets(
                &learner,
                case.rows,
                i,
                case.separate,
                case.separate.then_some(0.375),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Clone the resident parameters and empty Adam state. Reconstructing the
    // learner on each call would repeat validation and can cause host reads.
    let initial = learner.network.clone();
    let empty = learner.optimizer.clone();
    let reset = |agent: &mut PolicyValue<M>| {
        agent.network = initial.clone();
        agent.optimizer = empty.clone();
    };
    wait()?;
    let shared = start.elapsed().as_nanos();
    let start = Instant::now();
    reset(&mut learner);
    let losses = learner.fit_prepared(&batches)?;
    wait()?;
    let eager_first = start.elapsed().as_nanos();
    assert_eq!(losses.len(), STEPS);
    let expected = export(learner.model())?;
    let original = export(&initial)?;
    assert_ne!(expected, original);

    // Use one live graph at a time. The eager peer always submits one
    // complete fit. It does not need to observe losses between groups.
    for (phase, width) in [3, STEPS].into_iter().enumerate() {
        reset(&mut learner);
        wait()?;
        let start = Instant::now();
        let mut graph = record(&learner, &batches, width)?;
        wait()?;
        let capture = start.elapsed().as_nanos();
        let mut graph_first = None;
        for pair in 0..PAIRS {
            let first = (pair + phase).is_multiple_of(2);
            let mut blocks = [Block::new(first), Block::new(!first)];
            let mut sample = |recorded| {
                let start = Instant::now();
                let actual = if recorded {
                    fit(&mut graph)?
                } else {
                    reset(&mut learner);
                    learner.fit_prepared(&batches)?
                };
                wait()?;
                let elapsed = start.elapsed().as_nanos();
                Ok((elapsed, deviation("loss", &actual, &losses)))
            };
            for chunk in blocks.chunks_mut(if interleaved { 2 } else { 1 }) {
                window(chunk, &mut sample)?;
            }
            for (order, block) in blocks.into_iter().enumerate() {
                let recorded = block.recorded;
                let first_fit = if recorded {
                    *graph_first.get_or_insert(block.first_call.ok_or(Error::Output)?)
                } else {
                    eager_first
                };
                let actual = if recorded {
                    weights(&graph)?
                } else {
                    export(learner.model())?
                };
                let weight_peak = deviation("weight", &actual, &expected);
                let capture_ns = if recorded { capture } else { 0 };
                let mut row = serde_json::json!({
                    "operation": "fit", "model": case.model, "width": case.width,
                    "rows": case.rows, "separate": case.separate, "rate": RATE,
                    "steps": STEPS, "group_steps": width, "loss_reads": 1, "warmup_ms": WARMUP.as_millis(),
                    "round": phase * PAIRS + pair, "order": order, "recorded": recorded,
                    "setup_ns": shared + capture_ns, "shared_setup_ns": shared,
                    "capture_ns": capture_ns, "first_fit_ns": first_fit, "warmups": block.warmups,
                    "times_ns": block.times, "start_unix_ns": block.start, "end_unix_ns": block.end,
                    "loss_max_abs": block.loss_peak, "weight_max_abs": weight_peak,
                });
                if interleaved {
                    row.as_object_mut()
                        .ok_or(Error::Output)?
                        .insert("interleaved".into(), true.into());
                }
                println!("gradient_timing {row}");
            }
        }
        assert_eq!(export(&initial)?, original);
    }
    Ok(())
}

fn mlp(rows: usize, width: usize, separate: bool) -> Result<(), Error> {
    let values = |w: MlpWeights| w.data.into_iter().map(|v| v as f32).collect::<Vec<_>>();
    measure(
        Case {
            model: "mlp",
            rows,
            width,
            separate,
        },
        |device| Mlp::new(18, width, 5, device, 5),
        Student::<Mlp>::record,
        Student::<Mlp>::fit,
        |m| m.export().map(values),
        |g| g.weights().map(values),
    )
}

#[test]
#[ignore = "Paired CUDA training blocks with one resident row"]
fn measure_grouped_supervised_fits_single() -> Result<(), Error> {
    mlp(1, 7, false)
}

#[test]
#[ignore = "Paired CUDA training blocks with separate value inputs"]
fn measure_grouped_supervised_fits_irregular() -> Result<(), Error> {
    mlp(17, 31, true)
}

#[test]
#[ignore = "Paired CUDA training blocks with shared value inputs"]
fn measure_grouped_supervised_fits_dense() -> Result<(), Error> {
    mlp(32, 64, false)
}

#[test]
#[ignore = "Paired CUDA training blocks with convolution filters"]
fn measure_grouped_supervised_fits_residual() -> Result<(), Error> {
    measure(
        Case {
            model: "residual",
            rows: 17,
            width: 4,
            separate: true,
        },
        residual,
        Student::<ResidualNet>::record,
        Student::<ResidualNet>::fit,
        ResidualNet::export,
        Student::<ResidualNet>::weights,
    )
}
