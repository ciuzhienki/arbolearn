//! A bounded CUDA graph for one optimizer step. Device-side descriptors
//! control the active rows. Replaying a fit resets all mutable state.

use super::{Error, MlpFit, MlpSchedule, MlpWeights, Replay, Roots, Rule, Shape, Update};
use crate::{_adam, _graph};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DeviceRepr, LaunchConfig,
    PushKernelArg,
};
use std::sync::Arc;

type Floats = CudaSlice<f32>;
type Words = CudaSlice<u32>;

#[derive(Clone, Copy)]
#[repr(C)]
struct Header {
    input: u32,
    width: u32,
    output: u32,
    n: u32,
    m: u32,
    legal: u32,
    data: u32,
    meta: u32,
    dual: u32,
    sync: u32,
}

// SAFETY: Ten consecutive u32s in the same order as Header in fit.cu.
unsafe impl DeviceRepr for Header {}

fn length(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::Dimensions)
}

fn area(n: usize, h: usize) -> Result<u32, Error> {
    length(n.checked_mul(h).ok_or(Error::Dimensions)?)
}

#[derive(Default)]
struct Program {
    steps: Vec<Header>,
    data: Vec<f32>,
    meta: Vec<u32>,
    projections: u32,
    queries: u32,
    rows: u32,
}

impl Program {
    fn pack(schedule: &MlpSchedule, shape: Shape) -> Result<Self, Error> {
        let mut plan = Self::default();
        let cfg = schedule.config;
        for replay in &schedule.batches {
            let step = plan.steps.len() + 1;
            let (correction, eps) = _adam::correction(step)?;
            let data = length(plan.data.len())?;
            let meta = length(plan.meta.len())?;
            let n = replay.base.len();
            let roots = replay.successors.as_ref().map(|live| &live.roots);
            let m = roots.map_or(0, |r| r.next.len() / shape.input);
            let k = roots.map_or(0, |r| r.slots.len());
            let dual = usize::from(cfg.rule == Rule::Double);
            let total = |count: usize| {
                n.checked_add(count.checked_mul(1 + dual).ok_or(Error::Dimensions)?)
                    .ok_or(Error::Dimensions)
            };
            plan.rows = plan.rows.max(length(n)?);
            plan.projections = plan.projections.max(area(total(m)?, shape.width)?);
            plan.queries = plan.queries.max(length(total(k)?)?);
            area(total(k)?, 8)?;
            plan.steps.push(Header {
                input: length(shape.input)?,
                width: length(shape.width)?,
                output: length(shape.output)?,
                n: length(n)?,
                m: length(m)?,
                legal: length(k)?,
                data,
                meta,
                dual: dual as u32,
                sync: u32::from((step as u64).is_multiple_of(cfg.sync_every)),
            });
            plan.data
                .extend([correction, eps, cfg.learning_rate as f32]);
            plan.append(replay, roots)?;
        }
        Ok(plan)
    }

    // The i32 replay indices have already been validated as nonnegative.
    // Each row, even a closed edge, has a start and end in the legal list.
    fn append(&mut self, batch: &Replay, roots: Option<&Roots>) -> Result<(), Error> {
        let n = batch.base.len();
        self.data.extend_from_slice(&batch.base);
        self.meta
            .extend(batch.actions.taken.iter().map(|&a| a as u32));
        self.meta.push(0);
        if let Some(roots) = roots {
            self.data.extend_from_slice(&roots.discounts);
            let mut ends = roots.offsets.iter().skip(1);
            let mut end = 0;
            for &d in &roots.discounts {
                if d != 0. {
                    end = length(*ends.next().ok_or(Error::Dimensions)?)?;
                }
                self.meta.push(end);
            }
            self.meta.extend(roots.slots.iter().map(|&a| a as u32));
            for (i, row) in roots.legal().enumerate() {
                self.meta.extend(std::iter::repeat_n(i as u32, row.len()));
            }
        } else {
            self.meta.extend(std::iter::repeat_n(0, n));
            self.data.extend(std::iter::repeat_n(0., n));
        }
        self.data.extend_from_slice(&batch.actions.current);
        if let Some(roots) = roots {
            self.data.extend_from_slice(&roots.next);
        }
        length(self.meta.len())?;
        length(self.data.len())?;
        Ok(())
    }
}

struct Kernels {
    project: CudaFunction,
    readout: CudaFunction,
    objective: CudaFunction,
    backward: CudaFunction,
    descend: CudaFunction,
    advance: CudaFunction,
}

impl Kernels {
    fn load(stream: &Arc<CudaStream>) -> Result<Self, Error> {
        let mut source = crate::_network::cuda_training_source();
        source.push_str(include_str!("fit.cu"));
        use crate::_cuda_module::Source;
        static SOURCE: Source = Source::new("Q learner");
        let get = SOURCE.kernels(stream, &source)?;
        Ok(Self {
            project: get("project")?,
            readout: get("readout")?,
            objective: get("objective")?,
            backward: get("backward")?,
            descend: get("descend")?,
            advance: get("advance")?,
        })
    }
}

struct Buffers {
    steps: CudaSlice<Header>,
    data: Floats,
    meta: Words,
    online: Floats,
    target: Floats,
    first: Floats,
    second: Floats,
    hidden: Floats,
    scores: Floats,
    slopes: Floats,
    back: Floats,
    losses: Floats,
    cursor: Words,
}

impl Buffers {
    fn new(
        s: &Arc<CudaStream>,
        plan: &Program,
        shape: Shape,
        parameters: u32,
    ) -> Result<Self, Error> {
        let zeros = |n: u32| {
            s.alloc_zeros(n as usize)
                .map_err(|_| Error::Cuda("allocating Q scratch space"))
        };
        Ok(Self {
            steps: s
                .clone_htod(&plan.steps)
                .map_err(|_| Error::Cuda("uploading Q steps"))?,
            data: s
                .clone_htod(&plan.data)
                .map_err(|_| Error::Cuda("uploading replay features"))?,
            meta: s
                .clone_htod(&plan.meta)
                .map_err(|_| Error::Cuda("uploading replay actions"))?,
            online: zeros(parameters)?,
            target: zeros(parameters)?,
            first: zeros(parameters)?,
            second: zeros(parameters)?,
            hidden: zeros(plan.projections)?,
            scores: zeros(plan.queries)?,
            slopes: zeros(plan.rows)?,
            back: zeros(area(plan.rows as usize, shape.width)?)?,
            losses: zeros(length(plan.steps.len())?)?,
            cursor: s
                .alloc_zeros(1)
                .map_err(|_| Error::Cuda("creating Q step counter"))?,
        })
    }

    fn record(&mut self, s: &Arc<CudaStream>, k: &Kernels) -> Result<CudaGraph, Error> {
        let grid = |n: usize| LaunchConfig {
            grid_dim: ((n as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let once = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let project = grid(self.hidden.len());
        let readout = grid(self.scores.len() * 8);
        let back = grid(self.back.len());
        let descend = grid(self.online.len());
        // All stream work has completed before recording the common step.
        s.synchronize()
            .map_err(|_| Error::Cuda("preparing the Q graph"))?;
        _graph::capture(s, || {
            // SAFETY: All index products, parameter lengths, cumulative buffer
            // offsets and legal slots are checked by Program and MlpSchedule.
            // A header bounds each grid to its active prefix. The caller resets
            // the cursor to zero, then replays exactly one graph per header.
            // Buffers and code live until after the graph is dropped.
            unsafe {
                s.launch_builder(&k.project)
                    .arg(&self.steps)
                    .arg(&self.cursor)
                    .arg(&self.data)
                    .arg(&self.online)
                    .arg(&self.target)
                    .arg(&mut self.hidden)
                    .launch(project)
                    .map_err(|_| Error::Cuda("projecting replay states"))?;
                s.launch_builder(&k.readout)
                    .arg(&self.steps)
                    .arg(&self.cursor)
                    .arg(&self.meta)
                    .arg(&self.online)
                    .arg(&self.target)
                    .arg(&self.hidden)
                    .arg(&mut self.scores)
                    .launch(readout)
                    .map_err(|_| Error::Cuda("reading Q estimates"))?;
                s.launch_builder(&k.objective)
                    .arg(&self.steps)
                    .arg(&self.cursor)
                    .arg(&self.data)
                    .arg(&self.meta)
                    .arg(&self.scores)
                    .arg(&mut self.slopes)
                    .arg(&mut self.losses)
                    .launch(grid(1))
                    .map_err(|_| Error::Cuda("selecting greedy targets"))?;
                s.launch_builder(&k.backward)
                    .arg(&self.steps)
                    .arg(&self.cursor)
                    .arg(&self.meta)
                    .arg(&self.online)
                    .arg(&self.hidden)
                    .arg(&self.slopes)
                    .arg(&mut self.back)
                    .launch(back)
                    .map_err(|_| Error::Cuda("backpropagating Q errors"))?;
                s.launch_builder(&k.descend)
                    .arg(&self.steps)
                    .arg(&self.cursor)
                    .arg(&self.data)
                    .arg(&self.meta)
                    .arg(&self.hidden)
                    .arg(&self.slopes)
                    .arg(&self.back)
                    .arg(&mut self.online)
                    .arg(&mut self.target)
                    .arg(&mut self.first)
                    .arg(&mut self.second)
                    .arg(&mut self.losses)
                    .launch(descend)
                    .map_err(|_| Error::Cuda("updating Q parameters"))?;
                s.launch_builder(&k.advance)
                    .arg(&mut self.cursor)
                    .launch(once)
                    .map_err(|_| Error::Cuda("advancing the Q schedule"))?;
            }
            Ok(())
        })
    }
}

/// Reusable CUDA training inputs and scratch space for an [`MlpSchedule`].
/// Fits may use different initial weights, with the same network dimensions.
/// Each call downloads both trained networks and the per-step mean losses.
pub struct CudaMlpSchedule {
    // Drop recorded pointers before the allocations and loaded module.
    graph: CudaGraph,
    buffers: Buffers,
    _kernels: Kernels,
    stream: Arc<CudaStream>,
    shape: Shape,
    interval: u64,
}

impl MlpSchedule {
    /// Upload the replay once and record one step on a private stream.
    /// Requires the CUDA driver and NVRTC. The graph size is independent
    /// of the number of recorded steps. Scratch uses the largest batch.
    pub fn prepare_cuda(&self, ordinal: usize, hidden: usize) -> Result<CudaMlpSchedule, Error> {
        if self.batches.is_empty() {
            return Err(Error::EmptyBatch);
        }
        let shape = Shape {
            input: self.inputs,
            width: hidden,
            output: self.outputs,
        };
        let parameters = length(MlpWeights::count(shape.input, shape.width, shape.output)?)?;
        let plan = Program::pack(self, shape)?;
        // SAFETY: The trusted CUDA installation supplies the driver.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(Error::Cuda("loading CUDA"));
        }
        let context =
            CudaContext::new(ordinal).map_err(|_| Error::Cuda("selecting the Q device"))?;
        // SAFETY: This context and all of its allocations belong to
        // one private stream. No captured address is exposed to callers.
        unsafe { context.disable_event_tracking() };
        let stream = context
            .new_stream()
            .map_err(|_| Error::Cuda("creating the Q stream"))?;
        let kernels = Kernels::load(&stream)?;
        let mut buffers = Buffers::new(&stream, &plan, shape, parameters)?;
        let graph = buffers.record(&stream, &kernels)?;
        Ok(CudaMlpSchedule {
            graph,
            buffers,
            _kernels: kernels,
            stream,
            shape,
            interval: self.config.sync_every,
        })
    }
}

impl CudaMlpSchedule {
    /// Start from fresh Adam moments and matching online and target
    /// parameters. Only return a fit when all losses and weights are finite.
    pub fn fit(&mut self, initial: &MlpWeights) -> Result<MlpFit, Error> {
        let shape = self.shape;
        if (initial.inputs, initial.hidden, initial.outputs)
            != (shape.input, shape.width, shape.output)
        {
            return Err(Error::Dimensions);
        }
        initial.validate()?;
        let packed = shape.pack(initial);
        let s = &self.stream;
        let b = &mut self.buffers;
        s.memcpy_htod(&packed, &mut b.online)
            .and_then(|()| s.memcpy_dtod(&b.online, &mut b.target))
            .and_then(|()| s.memset_zeros(&mut b.first))
            .and_then(|()| s.memset_zeros(&mut b.second))
            .and_then(|()| s.memset_zeros(&mut b.cursor))
            .map_err(|_| Error::Cuda("initializing Q parameters and optimizer"))?;
        for _ in 0..b.steps.len() {
            self.graph
                .launch()
                .map_err(|_| Error::Cuda("running the Q graph"))?;
        }
        let losses = s
            .clone_dtoh(&b.losses)
            .map_err(|_| Error::Cuda("reading Q losses"))?;
        if losses.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteLoss);
        }
        let download = |x: &Floats| {
            let weights = s
                .clone_dtoh(x)
                .map_err(|_| Error::Cuda("reading Q weights"))?;
            shape.export(&weights)
        };
        Ok(MlpFit {
            online: download(&b.online)?,
            target: download(&b.target)?,
            updates: losses
                .into_iter()
                .enumerate()
                .map(|(i, x)| Update::new(i as u64 + 1, self.interval, x))
                .collect(),
        })
    }
}
