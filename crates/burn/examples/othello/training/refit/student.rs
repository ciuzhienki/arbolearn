//! Measure a complete fit from the archived parameters and solver labels.
//! The recorded learner owns its reset, optimizer state and final loss read.

use super::*;
use arbolearn_burn::{planning::profile::Student, profile::eager_cuda};
use std::io::{BufWriter, Write, stdin, stdout};
use std::num::NonZeroUsize;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const USAGE: &str = concat!(
    "usage: --student-training RECORD GROUP [REPEAT] [--warmup-ms N] [--observe | --profile]",
    " or --student-training RECORD GROUP [1] --trace"
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Instrument {
    #[default]
    None,
    Observe,
    Profile,
    Trace,
}

struct Request<'a> {
    file: &'a str,
    group: usize,
    repeats: usize,
    warmup_ms: u64,
    instrument: Instrument,
}

impl<'a> Request<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let (args, instrument) = match args {
            [args @ .., flag] if flag == "--observe" => (args, Instrument::Observe),
            [args @ .., flag] if flag == "--profile" => (args, Instrument::Profile),
            [args @ .., flag] if flag == "--trace" => (args, Instrument::Trace),
            _ => (args, Instrument::None),
        };
        let (args, warmup_ms) = match args {
            [args @ .., flag, n] if flag == "--warmup-ms" && instrument != Instrument::Trace => {
                (args, n.parse()?)
            }
            _ => (args, 0),
        };
        let (file, group, repeats) = match args {
            [file, group] => (file, group, 1),
            [file, group, repeat] => (file, group, repeat.parse::<NonZeroUsize>()?.get()),
            _ => return Err(USAGE.into()),
        };
        if instrument == Instrument::Trace && repeats != 1 {
            return Err("a student trace records exactly one fit".into());
        }
        Ok(Self {
            file,
            group: group.parse::<NonZeroUsize>()?.get(),
            repeats,
            warmup_ms,
            instrument,
        })
    }

    fn groups(&self, steps: usize) -> Result<usize> {
        if steps == 0 || !steps.is_multiple_of(self.group) {
            return Err("GROUP must evenly divide the positive number of training steps".into());
        }
        Ok(steps / self.group)
    }
}

fn unix_ns() -> Result<u128> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos())
}

// The archive reader also serves diagnostics which ignore extra fields.
// A paired fit must not silently substitute solver labels for another target.
fn solver_record(metadata: &Value) -> Result<()> {
    for (name, value) in metadata.as_object().ok_or("missing archive metadata")? {
        let supported = match name.as_str() {
            "beta1" => value.as_f64() == Some(0.9),
            "beta2" => value.as_f64() == Some(0.999),
            "policy_decay" | "weight_decay" => value.as_f64() == Some(0.),
            "amsgrad" => value.as_bool() == Some(false),
            "trainer" => matches!(value.as_str(), Some("Burn" | "Winograd" | "cuDNN")),
            "augmentation"
            | "epsilon"
            | "filter_gradient"
            | "init_seed"
            | "math"
            | "ms"
            | "policy_batches"
            | "preparation_ms"
            | "rate"
            | "repeat_weights_max_spread"
            | "shuffle_seed"
            | "source"
            | "value_batches"
            | "value_labels"
            | "value_order" => true,
            _ => false,
        };
        if !supported {
            return Err(format!("unsupported {name} in a solver training record").into());
        }
    }
    Ok(())
}

#[derive(serde::Serialize)]
struct Times {
    first_fit_ns: u128,
    warmup_ms: u64,
    warmup_ns: u128,
    warmups: usize,
    times_ns: Vec<u128>,
    start_unix_ns: u128,
    end_unix_ns: u128,
    repeat_loss_max_spread: f32,
}

// End every sample after all losses are on the host and the device is
// synchronized. Keep validation and the comparison to the cold run outside.
fn measure(
    request: &Request<'_>,
    steps: usize,
    mut fit: impl FnMut() -> Result<Vec<f32>>,
) -> Result<(Times, Vec<f32>)> {
    let mut times_ns = Vec::new();
    times_ns.try_reserve_exact(request.repeats)?;
    let mut sample = || -> Result<_> {
        let start = Instant::now();
        let losses = fit()?;
        let ns = start.elapsed().as_nanos();
        check("student losses", &losses, steps)?;
        Ok((ns, losses))
    };
    let (first_fit_ns, cold) = sample()?;
    let mut spread = 0.0f32;
    let mut repeat = || -> Result<_> {
        let (ns, losses) = sample()?;
        spread = spread.max(profile::difference(&cold, &losses)?);
        Ok((ns, losses))
    };
    let minimum = Duration::from_millis(request.warmup_ms);
    let start = Instant::now();
    let mut warmups = 0;
    while !minimum.is_zero() && (warmups == 0 || start.elapsed() < minimum) {
        repeat()?;
        warmups += 1;
    }
    let warmup_ns = if warmups == 0 {
        0
    } else {
        start.elapsed().as_nanos()
    };
    let profile = (request.instrument == Instrument::Profile)
        .then(|| -> Result<_> {
            let context = cudarc::driver::CudaContext::new(0)?;
            context.bind_to_thread()?;
            cudarc::driver::profiler_start()?;
            Ok(context)
        })
        .transpose()?;
    let timed = (|| -> Result<_> {
        let mut losses = Vec::new();
        let start = unix_ns()?;
        for _ in 0..request.repeats {
            let (ns, current) = repeat()?;
            times_ns.push(ns);
            losses = current;
        }
        Ok((start, unix_ns()?, losses))
    })();
    if let Some(context) = profile {
        context.bind_to_thread()?;
        cudarc::driver::profiler_stop()?;
    }
    let (start_unix_ns, end_unix_ns, losses) = timed?;
    if !spread.is_finite() || end_unix_ns <= start_unix_ns {
        return Err("invalid training spread or clock window".into());
    }
    Ok((
        Times {
            first_fit_ns,
            warmup_ms: request.warmup_ms,
            warmup_ns,
            warmups,
            times_ns,
            start_unix_ns,
            end_unix_ns,
            repeat_loss_max_spread: spread,
        },
        losses,
    ))
}

#[derive(serde::Serialize)]
struct Training {
    trainer: &'static str,
    width: usize,
    blocks: usize,
    batch: usize,
    steps: usize,
    group_steps: usize,
    groups: usize,
    separate_values: bool,
    augmentation: Option<&'static str>,
    rate: f64,
    epsilon: f64,
}

// Stream parameter arrays directly using the training archive's precision.
#[derive(serde::Serialize)]
struct Report<P> {
    #[serde(flatten)]
    training: Training,
    repeats: usize,
    loss_reads: usize,
    load_ns: u128,
    shared_setup_ns: u128,
    capture_ns: u128,
    setup_ns: u128,
    #[serde(flatten)]
    times: Times,
    first_step_loss: f64,
    first: P,
    #[serde(rename = "final")]
    weights: P,
    losses: P,
}

#[derive(serde::Serialize)]
struct Frame<'a, P> {
    #[serde(flatten)]
    training: &'a Training,
    step: usize,
    losses: P,
    weights: P,
}

impl Training {
    fn write_group(
        &self,
        out: &mut impl Write,
        step: usize,
        losses: &[f32],
        weights: &[f32],
        parameters: usize,
    ) -> Result<()> {
        check("student group losses", losses, self.group_steps)?;
        check("student group parameters", weights, parameters)?;
        serde_json::to_writer(
            &mut *out,
            &Frame {
                training: self,
                step,
                losses: export::parameters(losses),
                weights: export::parameters(weights),
            },
        )?;
        writeln!(out)?;
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn student_training(args: &[String]) -> Result<()> {
    let request = Request::parse(args)?;
    let start = Instant::now();
    // Inputs checks the Adam convention, split, orders, features and labels.
    // Its job starts at "weights". The archived "final" is a reference only.
    let archive: FitArchive = serde_json::from_reader(input(request.file)?)?;
    solver_record(&archive.metadata)?;
    let inputs = Inputs::parse(archive)?;
    let job = inputs.job();
    let steps = job.schedule.policy.len();
    let groups = request.groups(steps)?;
    let load_ns = start.elapsed().as_nanos();

    let start = Instant::now();
    let device = Device::cuda(0);
    if !eager_cuda(&device) {
        return Err("student training requires the eager CUDA backend without fusion".into());
    }
    let agent = job.initialize(&device)?;
    let mut batches = Vec::with_capacity(steps);
    let separate_values = job.schedule.source() != "roots";
    for i in 0..steps {
        job.schedule.with_labels(job.cases, i, |batch| {
            if batch.values.is_some() != separate_values {
                return Err("unexpected value batch layout".into());
            }
            batches.push(agent.prepare_targets(&batch.policy, batch.values.as_deref())?);
            Ok(())
        })?;
    }
    sync(&device)?;
    let shared_setup_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut graph = Student::<ResidualNet>::record(&agent, &batches, request.group)?;
    sync(&device)?;
    let capture_ns = start.elapsed().as_nanos();
    let training = Training {
        trainer: "Student",
        width: job.config.width,
        blocks: job.config.blocks,
        batch: BATCH,
        steps,
        group_steps: request.group,
        groups,
        separate_values,
        augmentation: job.schedule.augment.name(),
        rate: RATE,
        epsilon: 1e-5,
    };
    if request.instrument == Instrument::Trace {
        // A single fit with bounded host storage. Never time its checkpoint reads.
        let mut out = BufWriter::with_capacity(64 * 1024, stdout().lock());
        return graph.trace(|step, losses, weights| {
            training.write_group(&mut out, step, losses, weights, job.weights.len())
        });
    }
    let (times, losses) = measure(&request, steps, || {
        let losses = graph.fit()?;
        sync(&device)?;
        Ok(losses)
    })?;

    // A parent can sample the live worker after fitting and before the
    // independent one-step audit. No polling or pipes in the timed loop.
    if request.instrument == Instrument::Observe {
        let mut line = String::new();
        writeln!(stdout(), "fit-done")?;
        stdout().flush()?;
        stdin().read_line(&mut line)?;
        if line.trim_end() != "audit" {
            return Err("missing student audit request".into());
        }
    }

    // Keep one recording alive at a time. The independent one-step fit
    // uses the original parameters and the same prepared first batch.
    let weights = graph.weights()?;
    drop(graph);
    check("student final", &weights, job.weights.len())?;
    if let Some(error) = fit::mismatch("initial", job.weights, &agent.model().export()?) {
        return Err(error.into());
    }
    batches.truncate(1);
    let mut once = Student::<ResidualNet>::record(&agent, &batches, 1)?;
    let single = once.fit()?;
    sync(&device)?;
    check("student one-step loss", &single, 1)?;
    let first_step_loss = *single.first().ok_or("missing one-step loss")?;
    let grouped = *losses.first().ok_or("missing first grouped loss")?;
    if (first_step_loss - grouped).abs() > 2e-5 * (1. + first_step_loss.abs()) {
        return Err("independent and grouped first losses disagree".into());
    }
    let first = once.weights()?;
    drop(once);
    check("student first", &first, job.weights.len())?;
    write_json(&Report {
        training,
        repeats: request.repeats,
        loss_reads: 1,
        load_ns,
        shared_setup_ns,
        capture_ns,
        setup_ns: shared_setup_ns + capture_ns,
        times,
        first_step_loss: f64::from(first_step_loss),
        first: export::parameters(&first),
        weights: export::parameters(&weights),
        losses: export::parameters(&losses),
    })
}

#[cfg(test)]
#[path = "student/tests.rs"]
mod tests;
