//! Run each ignored test in a fresh process. VmHWM includes setup.
//! The timed loop includes any root cleanup done by the public update.
use super::{
    CudaUpdate, Device, Error, Mlp, PolicyValue, PrepareCudaUpdate, PreparedBatch, ResidualNet,
    Snapshot, eager_cuda, residual, targets,
};
use burn::{
    module::{ModuleVisitor, Param},
    optim::GradientsParams,
    tensor::Tensor,
};
use burn_pack::Reader;
use serde_json::json;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const RATE: f64 = 0.0003;
const WARMUP: usize = 16;
const ROWS: usize = 7;

struct Probe<'a> {
    name: &'a str,
    recorded: bool,
    device: &'a Device,
}

impl Probe<'_> {
    fn sample(
        &self,
        phase: &str,
        updates: usize,
        calls: usize,
        elapsed: Duration,
        loss: f32,
    ) -> Result<()> {
        let status = std::fs::read_to_string("/proc/self/status")?;
        let kib = |key: &str| -> Result<u64> {
            Ok(status
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .and_then(|s| s.split_whitespace().next())
                .ok_or(Error::Output)?
                .parse()?)
        };
        let pool = self.device.memory_pool_usage().map(|u| {
            json!({
                "allocations": u.number_allocs, "live_bytes": u.bytes_in_use,
                "padding_bytes": u.bytes_padding, "reserved_bytes": u.bytes_reserved
            })
        });
        let record = json!({
            "model": self.name, "recorded": self.recorded, "phase": phase,
            "rows": ROWS, "rate": RATE, "measured_updates": updates - 2 * WARMUP,
            "updates": updates, "calls": calls, "elapsed_ns": elapsed.as_nanos(),
            "loss": loss, "rss_kib": kib("VmRSS:")?, "hwm_kib": kib("VmHWM:")?,
            "allocator": pool
        });
        println!("gradient_lifetime {record}");
        Ok(())
    }
}

// PolicyValue has no global clock. Check every parameter's Adam counter
// and its actual gradient on a new batch, after the last memory sample.
struct Check<'a> {
    record: &'a Reader,
    updates: usize,
    grads: &'a GradientsParams,
    visited: usize,
    nonzero: bool,
}

impl ModuleVisitor for Check<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        assert!(param.val().is_require_grad());
        let clock = format!("{}.momentum.time", param.id.val());
        let count = self
            .record
            .scalars()
            .get(&clock)
            .and_then(|n| usize::try_from(*n).ok());
        assert_eq!(count, Some(self.updates), "{clock}");
        let gradient = self
            .grads
            .get::<D>(param.id)
            .and_then(|g| g.try_into_vec_as::<f32>().ok());
        assert!(
            gradient
                .as_ref()
                .is_some_and(|g| g.iter().all(|v| v.is_finite()))
        );
        self.nonzero |= gradient.is_some_and(|g| g.iter().any(|&v| v != 0.));
        self.visited += 1;
    }
}

fn run<M: Snapshot>(
    name: &str,
    template: M,
    device: &Device,
    recorded: bool,
    weights: impl Fn(&M) -> std::result::Result<Vec<f32>, Error>,
) -> Result<()> {
    if !eager_cuda(device) {
        return Err(Error::Dimensions.into());
    }
    let probe = Probe {
        name,
        recorded,
        device,
    };
    let mut agent = PolicyValue::indexed(template, 2, device, RATE)?;
    let batches = (0..7)
        .map(|i| targets(&agent, ROWS, i, false, None))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut stream = batches.iter().cycle();
    let mut batch = || stream.next().ok_or(Error::EmptyBatch);
    // Warm the ordinary backward before capture, so the first eager step
    // after replay measures the transition without paying for compilation.
    for _ in 0..WARMUP {
        agent.update_prepared(batch()?)?;
    }
    let mut graph = if recorded {
        Some(agent.prepare_cuda_update(batches.first().ok_or(Error::EmptyBatch)?)?)
    } else {
        None
    };
    let mut selected = |agent: &mut PolicyValue<M>, data: &PreparedBatch| match &mut graph {
        Some(graph) => graph.update(agent, data, RATE),
        None => agent.update_prepared(data),
    };
    let mut loss = 0.;
    for _ in 0..WARMUP {
        loss = selected(&mut agent, batch()?)?;
    }
    let mut updates = 2 * WARMUP;
    device.sync()?;
    probe.sample("baseline", updates, 0, Duration::ZERO, loss)?;
    let mut previous = 0;
    for end in [1024, 4096, 16_384] {
        let start = Instant::now();
        for _ in previous..end {
            loss = selected(&mut agent, batch()?)?;
        }
        device.sync()?;
        let elapsed = start.elapsed();
        let calls = end - previous;
        updates += calls;
        probe.sample("train", updates, calls, elapsed, loss)?;
        previous = end;
    }
    // Keep the graph alive while timing the return to ordinary training.
    // The probe adds no checkpoint or validation backward before this step.
    for (phase, calls) in [("first_eager", 1), ("next_eager", 16)] {
        let start = Instant::now();
        for _ in 0..calls {
            loss = agent.update_prepared(batch()?)?;
        }
        device.sync()?;
        let elapsed = start.elapsed();
        updates += calls;
        probe.sample(phase, updates, calls, elapsed, loss)?;
    }

    // Re-enter the original path with a fresh batch. An eager learner
    // restored at the same boundary must take the same next Adam step.
    let fresh = targets(&agent, ROWS, 19, false, None)?;
    let mut reference = PolicyValue::indexed(agent.model().clone(), 2, device, RATE)?;
    reference.restore(&agent.checkpoint()?)?;
    let actual = selected(&mut agent, &fresh)?;
    let expected = reference.update_prepared(&fresh)?;
    assert!(
        (actual - expected).abs() < 2e-5,
        "{name} continuation loss {actual} vs {expected}"
    );
    let x = weights(agent.model())?;
    let y = weights(reference.model())?;
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter().zip(y) {
        assert!(
            (a - b).abs() < 2e-5,
            "{name} continuation weight {a} vs {b}"
        );
    }

    let data = fresh.data.single().ok_or(Error::Dimensions)?;
    let objective = data.clone().loss(agent.model())?;
    let (_, grads, _) = crate::_adam::backward(agent.model(), objective)?;
    let record = Reader::from_bytes(agent.optimizer.into_bytes()?)?;
    let mut check = Check {
        record: &record,
        updates: updates + 1,
        grads: &grads,
        visited: 0,
        nonzero: false,
    };
    agent.model().visit(&mut check);
    assert_eq!(check.visited, grads.len());
    assert!(check.nonzero);
    Ok(())
}

fn mlp(recorded: bool) -> Result<()> {
    let device = Device::cuda(0);
    run(
        "mlp",
        Mlp::new(18, 31, 5, &device, 5)?,
        &device,
        recorded,
        |m| Ok(m.export()?.data.into_iter().map(|x| x as f32).collect()),
    )
}

fn spatial(recorded: bool) -> Result<()> {
    let device = Device::cuda(0);
    run(
        "residual",
        residual(&device)?,
        &device,
        recorded,
        ResidualNet::export,
    )
}

#[test]
#[ignore = "Continuous MLP graph updates on CUDA"]
fn mlp_graph() -> Result<()> {
    mlp(true)
}

#[test]
#[ignore = "Continuous MLP eager updates on CUDA"]
fn mlp_eager() -> Result<()> {
    mlp(false)
}

#[test]
#[ignore = "Continuous residual graph updates on CUDA"]
fn residual_graph() -> Result<()> {
    spatial(true)
}

#[test]
#[ignore = "Continuous residual eager updates on CUDA"]
fn residual_eager() -> Result<()> {
    spatial(false)
}
