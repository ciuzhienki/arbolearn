//! Paired supervised updates with resident batches. Return checked losses either stepwise or as a group. Exclude setup, the first step, and evaluation.
#[cfg(target_os = "linux")]
#[path = "q_control/host.rs"]
mod host;
#[cfg(target_os = "linux")]
mod host_memory;
mod metadata;
#[path = "supervised/switches.rs"]
mod switches;
#[path = "q_control/timing.rs"]
mod timing;

#[path = "supervised/fixture.rs"]
mod fixture;

use arbolearn_burn::{
    Mlp, default_device,
    supervised::{Objective, PreparedBatch, Supervised},
};
use fixture::{Row, Spec, rows};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// The last, optional flag requests a single post-warmup profiler range.
#[derive(Deserialize)]
struct Request(usize, usize, bool, #[serde(default)] bool);

fn emit(value: Value) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

// Eager and gradient recordings use the live learner. The full group recording owns its own prefix, Adam moments, and checked predictions.
enum Updates {
    Eager,
    #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
    Planned(Box<arbolearn_burn::supervised::CpuFit>),
    #[cfg(feature = "profile-rolling")]
    Rolling {
        width: usize,
        columns: bool,
        length: usize,
        session: Option<Box<arbolearn_burn::supervised::Sequence>>,
    },
    #[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
    Recorded {
        graph: Box<dyn arbolearn_burn::CudaUpdate<Supervised<Mlp>>>,
        rate: f64,
    },
}

impl Updates {
    #[cfg(feature = "profile-rolling")]
    fn stage(
        &mut self,
        learner: impl FnOnce() -> Result<Supervised<Mlp>>,
        data: &[PreparedBatch],
    ) -> Result<()> {
        if let Self::Rolling {
            width,
            columns,
            length,
            session,
        } = self
            && *length != data.len()
        {
            drop(session.take());
            use arbolearn_burn::supervised::Sequence;
            let record = if *columns {
                Sequence::record_packed
            } else {
                Sequence::record
            };
            *session = Some(Box::new(record(&learner()?, data, *width)?));
            *length = data.len();
        }
        Ok(())
    }

    fn one(&mut self, learner: &mut Supervised<Mlp>, data: &PreparedBatch) -> Result<f32> {
        Ok(match self {
            Self::Eager => learner.update_prepared(data)?,
            #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
            Self::Planned(fit) => fit.fit([data])?.pop().ok_or("missing loss")?,
            #[cfg(feature = "profile-rolling")]
            Self::Rolling { session, .. } => session.as_mut().ok_or("missing sequence")?.start()?,
            #[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
            Self::Recorded { graph, rate } => graph.update(learner, data, *rate)?,
        })
    }

    fn group<'a>(
        &mut self,
        learner: &mut Supervised<Mlp>,
        data: impl Iterator<Item = &'a PreparedBatch>,
    ) -> Result<Vec<f32>> {
        Ok(match self {
            Self::Eager => learner.fit_prepared(data)?,
            #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
            Self::Planned(fit) => fit.fit(data)?,
            #[cfg(feature = "profile-rolling")]
            Self::Rolling { session, .. } => {
                session.as_mut().ok_or("missing sequence")?.finish()?
            }
            #[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
            Self::Recorded { graph, rate } => {
                let pairs = data.map(|batch| (batch, *rate)).collect::<Vec<_>>();
                graph.fit(learner, &pairs)?
            }
        })
    }
}

fn main() -> Result<()> {
    let mut lines = io::stdin().lock().lines();
    let spec: Spec = serde_json::from_str(&lines.next().ok_or("missing spec")??)?;
    let [batch, d, h, c] = spec.shape;
    let heads = spec.heads()?;
    // One synthetic target uses four disjoint inputs. Size bounds keep the line protocol and the generated dataset small.
    if !(1..=512).contains(&batch)
        || !(2..=128).contains(&c)
        || !(4 * c..=512).contains(&d)
        || !(1..=1024).contains(&h)
    {
        return Err("expected a small dense model with at least four inputs per output".into());
    }
    let train = rows(&spec, spec.seed ^ 0x0054_5241_494e, 16 * batch);
    let (eval_x, eval_y): (Vec<_>, Vec<_>) = rows(&spec, spec.seed ^ 0x5445_5354, 512)
        .into_iter()
        .unzip();
    let setup = Instant::now();
    let device = default_device();
    let model = Mlp::new(d, h, c, &device, spec.seed)?;
    let fresh = || Supervised::with_heads(model.clone(), &device, &heads, spec.rate);
    let prepare = |length: usize| -> Result<Vec<_>> {
        let stub = fresh()?;
        Ok(train
            .chunks_exact(batch)
            .cycle()
            .take(length)
            .map(|chunk| stub.prepare(&chunk.iter().collect::<Vec<_>>()))
            .collect::<std::result::Result<Vec<_>, _>>()?)
    };
    let mut batches = prepare(if spec.group { 1 } else { 16 })?;
    let mut args = std::env::args_os().skip(1);
    let mut gates = false;
    #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
    let plan = || -> Result<_> {
        Ok(Box::new(arbolearn_burn::supervised::CpuFit::new(
            &model.export()?,
            &heads,
            spec.rate,
        )?))
    };
    let mut updates = match (args.next(), args.next()) {
        #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
        (Some(flag), None) if flag == "--cpu-plan" => Updates::Planned(plan()?),
        #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
        (Some(flag), Some(mode))
            if flag == "--cpu-plan"
                && mode == "--switches"
                && !spec.group
                && args.next().is_none() =>
        {
            gates = true;
            Updates::Planned(plan()?)
        }
        (Some(flag), _)
            if heads.len() > 1
                && (flag == "--rolling" || flag == "--rolling-columns" || flag == "--gradient") =>
        {
            return Err("recordings require a single objective".into());
        }
        (Some(flag), None) if flag == "--switches" && !spec.group => {
            gates = true;
            Updates::Eager
        }
        #[cfg(feature = "profile-rolling")]
        (Some(flag), Some(width))
            if (flag == "--rolling" || flag == "--rolling-columns")
                && spec.group
                && args.next().is_none() =>
        {
            let width = width.to_str().ok_or("invalid width")?.parse()?;
            if width == 0 {
                return Err("expected a positive recording width".into());
            }
            let columns = flag == "--rolling-columns";
            if columns && (!(2..32).contains(&width) || !32_usize.is_multiple_of(width)) {
                return Err("packed columns require several groups of several updates".into());
            }
            Updates::Rolling {
                width,
                columns,
                length: 0,
                session: None,
            }
        }
        (None, None) => Updates::Eager,
        #[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
        (Some(flag), None) if flag == "--gradient" => {
            use arbolearn_burn::PrepareCudaUpdate;
            let sample = batches.first().ok_or("missing sample")?;
            let graph = fresh()?.prepare_cuda_update(sample)?;
            Updates::Recorded {
                graph: Box::new(graph),
                rate: spec.rate,
            }
        }
        _ => return Err("unsupported supervised worker mode".into()),
    };
    let (rolling, columns): (Option<usize>, bool) = match updates {
        #[cfg(feature = "profile-rolling")]
        Updates::Rolling { width, columns, .. } => (Some(width), columns),
        _ => (None, false),
    };
    #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
    let cpu_plan = matches!(updates, Updates::Planned(_));
    #[cfg(not(all(feature = "mlp-plan", feature = "cpu-fast")))]
    let cpu_plan = false;
    let gradient = rolling.is_none() && !matches!(updates, Updates::Eager) && !cpu_plan;
    let mut build = metadata::build(&device);
    let fields = build.as_object_mut().ok_or("missing build metadata")?;
    fields.insert("cpu_plan".into(), json!(cpu_plan));
    fields.insert("packed_columns".into(), json!(columns));
    device.sync()?;
    let setup_ns = setup.elapsed().as_nanos();
    emit(
        json!({"spec":spec,"weights":model.export()?.data,"train":train,
        "eval_x":eval_x,"eval_y":eval_y,"setup_ns":setup_ns,
        "gradient_graph":gradient, "rolling_width":rolling, "host_memory":cfg!(target_os="linux"),"packed_schedule":spec.group,"backend":metadata::backend(),"build":build}),
    )?;
    for line in lines {
        let line = line?;
        #[cfg(target_os = "linux")]
        if line.trim() == r#""host_memory""# {
            emit(host_memory::memory())?;
            continue;
        }
        let Request(steps, count, inspect, profile) = serde_json::from_str(&line)?;
        if steps > 129
            || !(1..=128).contains(&count)
            || (profile && (steps < 2 || count != 1 || gates))
        {
            return Err("invalid request".into());
        }
        // Match the packed scan's resident input count. Both workers stage one prefix plus the group outside the measured interval.
        if spec.group && steps > 0 && batches.len() != steps {
            batches = prepare(steps)?;
            device.sync()?;
        }
        #[cfg(feature = "profile-rolling")]
        if steps > 0 {
            updates.stage(|| Ok(fresh()?), &batches)?;
        }
        let mut times = Vec::new();
        let mut traces = Vec::new();
        let mut last = None;
        for _ in 0..count {
            drop(last.take());
            let mut student = fresh()?;
            #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
            if let Updates::Planned(fit) = &mut updates {
                *fit = plan()?;
            }
            let mut losses = Vec::with_capacity(steps);
            let mut stream = batches.iter().cycle().take(steps);
            if let Some(prefix) = stream.next() {
                losses.push(updates.one(&mut student, prefix)?);
            }
            device.sync()?;
            if steps > 1 {
                timing::measure(&mut times, 1, profile, || {
                    if spec.group {
                        losses.extend(updates.group(&mut student, stream.by_ref())?);
                        device.sync()?;
                    } else {
                        for rows in stream.by_ref() {
                            losses.push(updates.one(&mut student, rows)?);
                            device.sync()?;
                        }
                    }
                    Ok(())
                })?;
            } else if steps == 1 && rolling.is_some() {
                // Make the prefix readable without recording an empty range.
                losses.extend(updates.group(&mut student, stream)?);
                device.sync()?;
            }
            traces.push(losses);
            last = Some(student);
        }
        let last = last.ok_or("empty repeat")?;
        let mut report = json!({"times_ns":times,"traces":traces});
        if inspect {
            let fields = report.as_object_mut().ok_or("missing object")?;
            #[cfg(feature = "profile-rolling")]
            if steps > 0
                && let Updates::Rolling { session, .. } = &updates
            {
                let sequence = session.as_ref().ok_or("missing sequence")?;
                fields.insert("params".into(), json!(sequence.weights()?.data));
                fields.insert("scores".into(), json!(sequence.predict(&eval_x)?));
                emit(report)?;
                continue;
            }
            #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
            let last = if let Updates::Planned(fit) = &updates {
                if gates && steps > 0 {
                    fields.insert(
                        "backward_switches".into(),
                        json!(switches::pack(fit.last_hidden(), batch, h)?),
                    );
                }
                let trained = Mlp::from_weights(&fit.weights(), &device)?;
                Supervised::with_heads(trained, &device, &heads, spec.rate)?
            } else {
                last
            };
            let weights = last.model().export()?;
            if gates && !cpu_plan && steps < 129 {
                let upcoming = train
                    .chunks_exact(batch)
                    .nth(steps % 16)
                    .ok_or("missing training rows")?;
                fields.insert(
                    "switches".into(),
                    json!(switches::read(weights.clone(), upcoming, &device)?),
                );
            }
            fields.insert("params".into(), json!(weights.data));
            fields.insert("scores".into(), json!(last.predictor().predict(&eval_x)?));
        }
        emit(report)?;
    }
    Ok(())
}

#[cfg(all(test, feature = "cpu-fast", target_os = "linux"))]
#[path = "supervised/outputs.rs"]
mod outputs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_class_prefix_becomes_counts() -> Result<()> {
        for width in [3, 4, 5, 8] {
            let mut spec = Spec {
                objective: "joint".into(),
                seed: 7,
                shape: [17, 4 * width, 7, width],
                rate: 0.004,
                group: false,
            };
            let k = width.div_ceil(2);
            assert_eq!(
                spec.heads()?,
                vec![
                    (k, Objective::CrossEntropy),
                    (width - k, Objective::MeanSquaredError)
                ]
            );
            let mixed = rows(&spec, 113, 31);
            spec.objective = "mse".into();
            for ((x, y), (u, v)) in mixed.into_iter().zip(rows(&spec, 113, 31)) {
                assert_eq!(x, u);
                let (classes, values) = y.split_at(k);
                let (raw, targets) = v.split_at(k);
                assert_eq!(values, targets);
                assert_eq!(classes.iter().filter(|&&t| t == 7.).count(), 1);
                assert!(classes.iter().all(|&t| t == 1. || t == 7.));
                let winner = classes
                    .iter()
                    .position(|&t| t == 7.)
                    .ok_or("missing class")?;
                assert_eq!(
                    raw.get(winner).copied(),
                    raw.iter().copied().reduce(f32::max)
                );
            }
            spec.shape[3] = 2;
            spec.objective = "joint".into();
            assert!(spec.heads().is_err());
        }
        Ok(())
    }
}
