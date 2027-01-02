//! End-to-end control benchmark with an optional line protocol for JAX.
//! Running without arguments trains one learner and reports its quality.

#[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
#[path = "q_control/decisions.rs"]
mod decisions;
#[path = "q_control/gradient.rs"]
mod gradient;
#[cfg(target_os = "linux")]
#[path = "q_control/host.rs"]
mod host;
#[cfg(target_os = "linux")]
mod host_memory;
#[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
#[path = "q_control/graph/memory.rs"]
mod memory;
mod metadata;
#[path = "q_control/problem.rs"]
mod problem;
#[path = "q_control/protocol.rs"]
mod protocol;
#[cfg(feature = "cpu")]
#[path = "q_control/refresh.rs"]
mod refresh;
#[cfg(all(test, feature = "mlp-plan", feature = "cpu-fast"))]
#[path = "q_control/reuse.rs"]
mod reuse;
#[cfg(all(test, feature = "mlp-plan", feature = "cpu-fast"))]
#[path = "q_control/snapshots.rs"]
mod snapshots;
#[cfg(test)]
#[path = "q_control/tests.rs"]
mod tests;
#[path = "q_control/timing.rs"]
mod timing;

use arbolearn::root::Rule;
use arbolearn_burn::Network;
use arbolearn_burn::{
    Device, Dqn, Mlp, default_device,
    dqn::{PreparedBatch, Update},
};
use burn::tensor::{Tensor, TensorData};
use problem::Problem;
use protocol::{Boundary, Engine, Inference, Method, Request, Spec, emit};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead},
    time::Instant,
};

use timing::{elapsed, measure};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

impl Spec {
    fn group_width(self) -> Option<usize> {
        match self.boundary {
            Boundary::Step => Some(1),
            Boundary::Fit => self.group_steps.map(|width| width.get()),
        }
    }
}

#[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
type Plan = arbolearn_burn::dqn::plan::MlpSchedule;
#[cfg(all(feature = "mlp-plan", not(feature = "cpu-fast"), feature = "cuda-fast"))]
type Plan = std::cell::RefCell<arbolearn_burn::dqn::plan::CudaMlpSchedule>;

enum Prepared {
    Burn {
        initial: Box<Dqn<Mlp>>,
        batches: Vec<PreparedBatch>,
    },
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    Graph(Box<std::cell::RefCell<dyn arbolearn_burn::dqn::profile::Replay>>),
    #[cfg(all(feature = "mlp-plan", any(feature = "cpu-fast", feature = "cuda-fast")))]
    Schedule(Box<Plan>, arbolearn_burn::MlpWeights),
}

enum Inputs {
    Resident(Box<Tensor<2>>),
    Upload(TensorData),
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    Buffered {
        run: Box<std::cell::RefCell<arbolearn_burn::profile::Predictor>>,
        upload: Option<TensorData>,
    },
}

impl Inputs {
    fn new(data: &Problem, device: &Device, _model: &Mlp) -> Result<Self> {
        let rows = data.observations()?;
        let features = rows
            .iter()
            .flat_map(|obs| obs.state.iter().copied())
            .collect::<Vec<_>>();
        let host = TensorData::new(features, [rows.len(), data.input_width()]);
        Ok(match data.spec.inference {
            Inference::Resident => Self::Resident(Box::new(Tensor::from_data(host, device))),
            Inference::Upload => Self::Upload(host),
            #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
            mode => {
                let capture = mode != Inference::Reuse;
                let run = arbolearn_burn::profile::Predictor::new(
                    &_model.export()?,
                    host.clone(),
                    capture,
                )?;
                Self::Buffered {
                    run: Box::new(std::cell::RefCell::new(run)),
                    upload: (mode != Inference::Graph).then_some(host),
                }
            }
        })
    }

    fn predict(&self, model: &Mlp, device: &Device) -> Result<Vec<f32>> {
        let tensor = match self {
            Self::Resident(t) => t.as_ref().clone(),
            Self::Upload(host) => Tensor::from_data(host.clone(), device),
            #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
            Self::Buffered { run, upload } => {
                return Ok(run.borrow_mut().predict(upload.clone())?);
            }
        };
        // CubeCL can defer device reads until the first byte is accessed.
        // A timed prediction must return the entire dense result on the host.
        model
            .forward(tensor)
            .try_into_data()?
            .try_into_vec::<f32>()
            .map_err(|_| "unreadable f32 predictions".into())
    }
}

struct Student {
    model: Mlp,
    device: Device,
    prepared: Prepared,
    evaluation: Inputs,
}

impl Student {
    fn new(data: &Problem) -> Result<Self> {
        Self::with_seed(data, data.spec.seed)
    }

    fn with_seed(data: &Problem, model_seed: u64) -> Result<Self> {
        Self::prepare(data, model_seed, |_| Ok(()))
    }

    fn prepare(
        data: &Problem,
        model_seed: u64,
        mut sample: impl FnMut(&'static str) -> Result<()>,
    ) -> Result<Self> {
        let spec = data.spec;
        let device = default_device();
        #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
        if spec.engine == Engine::Exclusive && !arbolearn_burn::profile::eager_cuda(&device) {
            return Err("the exclusive engine requires eager CUDA".into());
        }
        let model = Mlp::new(
            data.input_width(),
            spec.hidden,
            data.output_width(),
            &device,
            model_seed,
        )?;
        sample("model")?;
        let rows = data.rows()?;
        let targets = data.targets();
        let batches = rows
            .chunks_exact(spec.batch)
            .zip(targets.chunks_exact(spec.batch));
        let prepared = match spec.engine {
            #[cfg(all(feature = "mlp-plan", any(feature = "cpu-fast", feature = "cuda-fast")))]
            Engine::Schedule => {
                let mut schedule = arbolearn_burn::dqn::plan::MlpSchedule::new(
                    data.input_width(),
                    data.output_width(),
                    data.config(),
                )?;
                for (chunk, targets) in batches {
                    let refs: Vec<_> = chunk.iter().collect();
                    if spec.method == Method::Returns {
                        schedule.push_returns(&refs, targets)?;
                    } else {
                        schedule.push(&refs)?;
                    }
                }
                #[cfg(all(not(feature = "cpu-fast"), feature = "cuda-fast"))]
                let schedule = std::cell::RefCell::new(schedule.prepare_cuda(0, spec.hidden)?);
                Prepared::Schedule(Box::new(schedule), model.export()?)
            }
            #[cfg(not(all(
                feature = "mlp-plan",
                any(feature = "cpu-fast", feature = "cuda-fast")
            )))]
            Engine::Schedule => {
                return Err(
                    "build with mlp-plan and either cpu-fast or cuda-fast for the schedule".into(),
                );
            }
            _ => Self::batches(&model, &device, data, batches, &mut sample)?,
        };
        sample("training")?;
        Ok(Self {
            evaluation: Inputs::new(data, &device, &model)?,
            model,
            device,
            prepared,
        })
    }

    fn batches<'a, S: AsRef<[f32]> + 'a, I: 'a>(
        model: &Mlp,
        device: &Device,
        data: &Problem,
        batches: impl Iterator<Item = (&'a [arbolearn_burn::dqn::Row<S, I>], &'a [f64])>,
        sample: &mut impl FnMut(&'static str) -> Result<()>,
    ) -> Result<Prepared> {
        let spec = data.spec;
        let agent = Dqn::new(model.clone(), device, data.config())?;
        let inputs = batches
            .map(|(chunk, targets)| {
                let refs: Vec<_> = chunk.iter().collect();
                if spec.method == Method::Returns {
                    agent.prepare_returns(&refs, targets)
                } else {
                    agent.prepare_with_rule(&refs, Rule::Argmax)
                }
            })
            .collect::<std::result::Result<_, _>>()?;
        sample("batches")?;
        #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
        if spec.engine == Engine::Graph {
            let graph = arbolearn_burn::dqn::profile::FixedReplay::record(
                &model.export()?,
                device,
                data.config(),
                inputs,
            )?;
            return Ok(Prepared::Graph(Box::new(std::cell::RefCell::new(graph))));
        }
        #[cfg(all(feature = "profile-rolling", not(feature = "cpu")))]
        if spec.engine == Engine::Rolling {
            let mut graph = arbolearn_burn::dqn::rolling::RollingReplay::record(
                &model.export()?,
                device,
                data.config(),
                inputs,
                spec.group_width().ok_or("rolling requires group_steps")?,
            )?;
            if spec.defer_losses {
                graph.defer_losses()?;
            }
            return Ok(Prepared::Graph(Box::new(std::cell::RefCell::new(graph))));
        }
        Ok(Prepared::Burn {
            initial: Box::new(agent),
            batches: inputs,
        })
    }

    fn fit(
        &self,
        data: &Problem,
        agent: &mut Dqn<Mlp>,
        batches: &[PreparedBatch],
    ) -> Result<Vec<Update>> {
        if let Some(width) = data.spec.group_width() {
            return self.groups(batches.len(), batches.chunks(width), |group, reports| {
                reports.extend(agent.fit_prepared(group)?);
                Ok(())
            });
        }
        #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
        if data.spec.engine == Engine::Exclusive {
            let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: 0 }).client();
            return Ok(client
                .exclusive(|| agent.fit_prepared(batches))
                .map_err(|e| format!("CubeCL exclusive fit: {e:?}"))??);
        }
        Ok(agent.fit_prepared(batches)?)
    }

    // One learner per timed fit. Its optimizer and target clock span every group.
    fn groups<T>(
        &self,
        steps: usize,
        groups: impl IntoIterator<Item = T>,
        mut update: impl FnMut(T, &mut Vec<Update>) -> Result<()>,
    ) -> Result<Vec<Update>> {
        let mut reports = Vec::with_capacity(steps);
        for group in groups {
            update(group, &mut reports)?;
            self.device.sync()?;
        }
        Ok(reports)
    }

    fn run(
        &self,
        data: &Problem,
        request: Request,
        mut train: impl FnMut(&mut Dqn<Mlp>, &[PreparedBatch]) -> Result<Vec<Update>>,
    ) -> Result<Value> {
        if let Request::Score(values) = request {
            return Ok(serde_json::to_value(data.score(&values)?)?);
        }
        let observations = data.observations()?;
        let refs: Vec<_> = observations.iter().collect();
        let mut times = Vec::new();
        let mut losses = Vec::new();
        let values;
        match request {
            Request::Train(_) | Request::ProfileTrain(_) | Request::Verify => {
                let (count, profile) = match request {
                    Request::Train(n) => (n, false),
                    Request::ProfileTrain(n) => (n, true),
                    _ => (1, false),
                };
                let verify = matches!(request, Request::Verify);
                self.device.sync()?;
                let (trained, reports) = match &self.prepared {
                    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
                    Prepared::Graph(graph) => {
                        let mut graph = graph.borrow_mut();
                        let reports = measure(&mut times, count, profile, || Ok(graph.fit()?))?;
                        if verify {
                            return Ok(
                                json!({"online":graph.weights()?.data,"target":graph.target_weights()?.data}),
                            );
                        }
                        (graph.values(&refs)?, reports)
                    }
                    Prepared::Burn { initial, batches } => {
                        let (agent, reports) = measure(&mut times, count, profile, || {
                            // The immutable input is ready. Include a fresh tape and optimizer state in every timed fit, including replay.
                            let mut agent = initial.as_ref().clone();
                            let reports = train(&mut agent, batches)?;
                            if data.spec.group_width().is_none() {
                                // Reading the losses need not wait for the final Adam update.
                                self.device.sync()?;
                            }
                            Ok((agent, reports))
                        })?;
                        if verify {
                            return Ok(
                                json!({"online":agent.model().export()?.data,"target":agent.target().export()?.data}),
                            );
                        }
                        (agent.policy(Rule::Argmax).values(&refs)?, reports)
                    }
                    #[cfg(all(
                        feature = "mlp-plan",
                        any(feature = "cpu-fast", feature = "cuda-fast")
                    ))]
                    Prepared::Schedule(schedule, initial) => {
                        let fit = measure(&mut times, count, profile, || {
                            #[cfg(feature = "cpu-fast")]
                            let fit = if let Some(width) = data.spec.group_width() {
                                schedule.fit_cpu_groups(initial, width, |updates| {
                                    // The host must see each group's losses before resuming.
                                    if updates.iter().any(|u| !u.loss.is_finite()) {
                                        return Err(arbolearn_burn::Error::NonFiniteLoss);
                                    }
                                    Ok(())
                                })?
                            } else {
                                schedule.fit_cpu(initial)?
                            };
                            #[cfg(all(not(feature = "cpu-fast"), feature = "cuda-fast"))]
                            let fit = schedule.borrow_mut().fit(initial)?;
                            Ok(fit)
                        })?;
                        if verify {
                            return Ok(json!({"online":fit.online.data,"target":fit.target.data}));
                        }
                        let model = Mlp::from_weights(&fit.online, &self.device)?;
                        let agent = Dqn::new(model, &self.device, data.config())?;
                        (agent.policy(Rule::Argmax).values(&refs)?, fit.updates)
                    }
                };
                values = trained;
                losses = reports.into_iter().map(|r| r.loss).collect();
            }
            Request::Infer(count) | Request::ProfileInfer(count) => {
                let profile = matches!(request, Request::ProfileInfer(_));
                // Both implementations take a dense f32 observation matrix and return the entire dense head on the host. Legal-order conversion and the exact policy score are outside timing.
                let dense = measure(&mut times, count, profile, || {
                    self.evaluation.predict(&self.model, &self.device)
                })?;
                if dense.len() != observations.len() * data.output_width() {
                    return Err("unexpected prediction shape".into());
                }
                values = observations
                    .iter()
                    .zip(dense.chunks_exact(data.output_width()))
                    .map(|(obs, row)| {
                        obs.actions
                            .iter()
                            .map(|&a| row.get(a).copied().map(f64::from).ok_or("unknown slot"))
                            .collect::<std::result::Result<Vec<_>, _>>()
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
            }
            #[cfg(target_os = "linux")]
            Request::HostMemory => return Ok(host_memory::memory()),
            Request::Memory => {
                self.device.sync()?;
                let allocator = self.device.memory_pool_usage().map(|u| {
                    json!({
                        "allocations":u.number_allocs,
                        "live_bytes":u.bytes_in_use, "padding_bytes":u.bytes_padding,
                        "reserved_bytes":u.bytes_reserved
                    })
                });
                return Ok(json!({"allocator":allocator}));
            }
            Request::Score(_) => return Err("unexpected score request".into()),
            Request::Compare(old, new) => return data.changes(&old, &new),
        }
        measurement(&times, &values, &losses)
    }
}

// The controller scores both workers with the same evaluator after timing.
// Reject non-finite numbers before JSON can turn them into null.
fn measurement(times: &[u64], values: &[Vec<f64>], losses: &[f32]) -> Result<Value> {
    if !values.iter().flatten().all(|v| v.is_finite()) || !losses.iter().all(|v| v.is_finite()) {
        return Err("non-finite control result".into());
    }
    Ok(json!({"times_ns":times, "values":values, "losses":losses}))
}

fn add_quality(data: &Problem, report: &mut Value) -> Result<Vec<Vec<f64>>> {
    let fields = report.as_object_mut().ok_or("invalid control report")?;
    let scores: Vec<Vec<f64>> =
        serde_json::from_value(fields.get("values").ok_or("missing scores")?.clone())?;
    fields.insert(
        "quality".into(),
        serde_json::to_value(data.score(&scores)?)?,
    );
    Ok(scores)
}

fn main() -> Result<()> {
    #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
    if std::env::args().nth(1).as_deref() == Some("--decisions") {
        return decisions::run(std::env::args().skip(2));
    }
    #[cfg(feature = "cpu")]
    if std::env::args().nth(1).as_deref() == Some("--refresh") {
        return refresh::run(std::env::args().skip(2));
    }
    #[cfg(all(feature = "profile-graph", not(feature = "cpu")))]
    if std::env::args().nth(1).as_deref() == Some("--memory") {
        return memory::run(std::env::args().skip(2));
    }
    #[cfg(feature = "cpu")]
    if std::env::args().nth(1).as_deref() == Some("--study") {
        return problem::study::run(std::env::args().skip(2));
    }
    let (spec, serve) = protocol::arguments(std::env::args().skip(1))?;
    let data = Problem::new(spec)?;
    let start = Instant::now();
    let student = Student::new(&data)?;
    let mut run = student.session(&data)?;
    let weights = student.model.export()?;
    student.device.sync()?;
    let setup_ns = elapsed(start);
    if serve {
        emit(&json!({
            "problem":data, "weights":weights.data, "setup_ns":setup_ns,
            "backend": metadata::backend(),
            "model_transfer": spec.engine == Engine::Schedule && !cfg!(feature="cpu"),
            "host_head": [data.live.len(),data.output_width()],
            "host_memory": cfg!(target_os = "linux"),
            "build": metadata::build(&student.device)
        }))?;
        for request in io::stdin().lock().lines() {
            emit(&run(serde_json::from_str(&request?)?)?)?;
        }
    } else {
        let mut before = run(Request::Infer(1))?;
        let mut after = run(Request::Train(1))?;
        let changes = data.changes(
            &add_quality(&data, &mut before)?,
            &add_quality(&data, &mut after)?,
        )?;
        emit(
            &json!({"spec":spec, "setup_ns":setup_ns, "initial":before, "fit":after,"changes":changes}),
        )?;
    }
    Ok(())
}
