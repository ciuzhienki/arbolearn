//! Upload a table once and reuse a prepared batch without any per-visit transfers.

mod batched;
pub use batched::{
    CudaBatchSearch, CudaBatchedModel, CudaExpansion, CudaLiveRollout, CudaLiveRoots,
    CudaLiveSearch, CudaLiveShape, CudaRows,
};
mod bounded;
mod latent;
mod model;
mod tree;
pub use latent::{CudaLatentNetwork, LatentSchedule};
mod fence;
mod readback;
mod returns;
mod table;
#[cfg(test)]
mod tests;
mod warp;
mod workspace;
pub use readback::HostColumn;
pub use warp::WarpDynamics;
mod targets;
use crate::{Columns, Config, Error, Outcome, Root, kernel, plan::Plan, results::Output};
use crate::{PackedTable, plan::Precision};
use cubecl::{bytes::Bytes, cuda::CudaDevice, prelude::*, server::Handle};
pub use returns::CudaTraceBatch;
use std::borrow::Cow;
pub use targets::{
    CudaActionSteps, CudaActions, CudaDecisionBatch, CudaForest, CudaMatrix, CudaRootBatch,
    CudaRootTargets, CudaRootValues, CudaTrainingLabels, CudaTrainingMask, CudaTrainingSource,
    CudaVTraceSteps, RootSlices, RootStaging, RootUpload, TraceUpload, VTraceUpload,
};

/// Number of devices visible to the CUDA backend. A host without a driver reports zero.
pub fn device_count() -> usize {
    cubecl::Device::enumerate_all()
        .iter()
        .filter(|d| matches!(d, cubecl::Device::Cuda(_)))
        .count()
}

#[derive(Clone)]
struct Buffer {
    handle: Handle,
    len: usize,
}

impl Buffer {
    fn upload<T: CubeElement>(client: &Client, data: &[T]) -> Self {
        Self::owned(client, data.to_vec())
    }

    // Let the runtime retain the original allocation until the async copy finishes.
    fn owned<T: CubeElement>(client: &Client, data: Vec<T>) -> Self {
        let len = data.len();
        let handle = if len == 0 {
            client.empty(std::mem::size_of::<T>())
        } else {
            client.create(Bytes::from_elems(data))
        };
        Self { handle, len }
    }
    fn allocate<T: CubeElement>(client: &Client, len: usize) -> Self {
        Self {
            handle: client.empty(len * std::mem::size_of::<T>()),
            len,
        }
    }
    // A subrange of an existing allocation, with offsets in elements.
    // The caller uses the element type of the original buffer.
    fn section<T: bytemuck::Pod>(&self, start: usize, len: usize) -> Result<Self, Error> {
        let end = start.checked_add(len).ok_or(Error::Dimensions)?;
        let tail = self.len.checked_sub(end).ok_or(Error::Dimensions)?;
        let bytes = |n: usize| n.checked_mul(size_of::<T>()).ok_or(Error::Dimensions);
        Ok(Self {
            handle: self
                .handle
                .clone()
                .offset_start(bytes(start)? as u64)
                .offset_end(bytes(tail)? as u64),
            len,
        })
    }
    fn arg(&self) -> BufferArg {
        // SAFETY: Private constructors allocate at least `len` elements of the corresponding slice type. The CUDA kernel truncates the one-element placeholder for an empty model. No external handles or byte counts can enter this conversion.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }
}

/// Borrowed or owned table with model buffers resident on a CUDA device.
pub struct CudaTable<'t, F: Clone = f64> {
    table: Cow<'t, PackedTable<F>>,
    client: Client,
    index: Buffer,
    data: Buffer,
    weights: Buffer,
    values: Buffer,
}

impl<F: Precision + CubeElement> CudaTable<'_, F> {
    /// Allocate storage for these roots and upload only the batch parameters.
    pub fn prepare(&self, roots: &[Root], config: Config) -> Result<CudaSearch<'_, F>, Error> {
        let plan = Plan::new(&self.table, roots, config)?;
        Ok(self.allocate(plan, roots.len()))
    }

    /// Run a batch and read back only root results.
    pub fn search(&self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, Error> {
        self.prepare(roots, config)?.run()
    }

    /// Run a fresh search and return contiguous row-major buffers.
    pub fn search_columns(&self, roots: &[Root], config: Config) -> Result<Columns, Error> {
        self.prepare(roots, config)?.run_columns()
    }
}

impl<F: Precision + Float + CubeElement> CudaTable<'_, F> {
    /// Return only the action of each root. The device checks all output values before transferring one word per row. A missing decision maps to -1.
    pub fn search_actions(&self, roots: &[Root], config: Config) -> Result<Vec<i64>, Error> {
        self.prepare(roots, config)?.run_actions()
    }
}

impl<F: Precision + CubeElement> CudaTable<'_, F> {
    /// Launch one search and keep its model-independent trees resident. Check the completed batch with [`CudaForest::columns`] or [`CudaForest::revalue`].
    pub fn search_forest(&self, roots: &[Root], config: Config) -> Result<CudaForest, Error> {
        let mut workspace = self.prepare(roots, config)?;
        workspace.launch();
        Ok(CudaForest::freeze(workspace))
    }
}

/// Reusable workspace for one batch. Each invocation starts with empty trees.
pub struct CudaSearch<'a, F: Clone = f64> {
    model: table::Bindings<'a>,
    precision: std::marker::PhantomData<F>,
    rows: usize,
    plan: Plan,
    params: Buffer,
    reals: Buffer,
    tree: Buffer,
    data: Buffer,
    result: Buffer,
    scores: Buffer,
}

impl<F: Precision + CubeElement> CudaSearch<'_, F> {
    /// Size of the integer and floating point tree buffers in bytes.
    pub fn tree_bytes(&self) -> usize {
        self.plan.tree * 4 + self.plan.data * size_of::<F>()
    }

    /// Execute a fresh search. Use a first invocation to warm up the kernel before measuring.
    pub fn run(&mut self) -> Result<Vec<Outcome>, Error> {
        self.execute()
    }

    /// As [`Self::run`], writing directly into contiguous [`Columns`].
    pub fn run_columns(&mut self) -> Result<Columns, Error> {
        self.execute()
    }

    fn execute<T: Output>(&mut self) -> Result<T, Error> {
        self.launch();
        self.read()
    }

    fn launch_roots(&self) {
        let c = &self.model.client;
        let launch = if F::SINGLE {
            kernel::single::report_roots::launch
        } else {
            kernel::report_roots::launch
        };
        launch(
            c,
            CubeCount::Static(self.rows.div_ceil(64) as u32, 1, 1),
            CubeDim::new(c, 64),
            self.params.arg(),
            self.reals.arg(),
            self.model.index.arg(),
            self.model.weights.arg(),
            self.model.values.arg(),
            self.tree.arg(),
            self.data.arg(),
            self.result.arg(),
            self.scores.arg(),
        );
    }

    fn launch(&mut self) {
        if self.plan.rounds == 0 {
            return self.launch_roots();
        }
        let c = &self.model.client;
        let (grid, block) = traversal(c, self.rows);
        let launch = if F::SINGLE {
            kernel::single::search::launch
        } else {
            kernel::search::launch
        };
        launch(
            c,
            grid,
            block,
            self.params.arg(),
            self.reals.arg(),
            self.model.index.arg(),
            self.model.data.arg(),
            self.model.weights.arg(),
            self.model.values.arg(),
            self.tree.arg(),
            self.data.arg(),
            self.result.arg(),
            self.scores.arg(),
        );
    }

    fn read<T: Output>(&self) -> Result<T, Error> {
        read_results(
            &self.model.client,
            &self.plan,
            &self.result,
            &self.scores,
            F::SINGLE,
        )
    }
}

fn traversal(client: &Client, rows: usize) -> (CubeCount, CubeDim) {
    let hardware = &client.properties().hardware;
    let n = kernel::rows::blocks(rows, hardware.num_streaming_multiprocessors);
    (
        CubeCount::Static(n as u32, 1, 1),
        CubeDim::new_1d(kernel::rows::WIDTH),
    )
}

fn read_results<T: Output>(
    client: &Client,
    plan: &Plan,
    result: &Buffer,
    scores: &Buffer,
    single: bool,
) -> Result<T, Error> {
    let bytes = client
        .read(vec![result.handle.clone(), scores.handle.clone()])
        .map_err(|error| Error::Device(error.to_string()))?;
    let [ints, reals] = bytes.as_slice() else {
        return Err(Error::Dimensions);
    };
    if single {
        plan.decode(u32::from_bytes(ints), f32::from_bytes(reals))
    } else {
        T::read(plan, u32::from_bytes(ints), f64::from_bytes(reals))
    }
}

use crate::recurrent::Projections;
use crate::{Recurrent, StateScalar, TypedDynamics};

/// Resident model parameters and initial predictions.
pub struct CudaModel<'a, M, F: Clone = f64, S = f64> {
    marker: std::marker::PhantomData<(M, S)>,
    width: usize,
    schedule: Option<LatentSchedule>,
    user_warp: Option<warp::Launch<M, F, S>>,
    projection_limit: Projections,
    roots: CudaTable<'a, F>,
    parameters: Buffer,
    initial: Buffer,
}

impl<F: Precision + Float + CubeElement> CudaModel<'_, crate::nn::Latent, F> {
    /// Override the work assignment before preparing a batch. Both kernels use the same weights, tree rules, and result layout.
    ///
    /// # Errors
    ///
    /// The cooperative kernel expects a validated network. Use [`Recurrent::from_latent`] to construct it.
    pub fn with_schedule(mut self, schedule: LatentSchedule) -> Result<Self, Error> {
        *self.schedule.as_mut().ok_or(Error::Config)? = schedule;
        Ok(self)
    }
}

impl<'a, M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaModel<'a, M, F, S>
{
    fn upload(
        roots: CudaTable<'a, F>,
        parameters: &[S],
        initial: &[S],
        projection_limit: Option<Projections>,
    ) -> Self {
        let weights = Buffer::upload(&roots.client, parameters);
        let hidden = Buffer::upload(&roots.client, initial);
        Self::from_buffers(
            roots,
            weights,
            hidden,
            projection_limit,
            parameters.first() == Some(&S::from_int(0)),
        )
    }

    fn from_buffers(
        roots: CudaTable<'a, F>,
        parameters: Buffer,
        initial: Buffer,
        projection_limit: Option<Projections>,
        zero_discount: bool,
    ) -> Self {
        Self {
            marker: std::marker::PhantomData,
            width: initial.len / roots.table.states(),
            projection_limit: projection_limit.unwrap_or(Projections::Limit(0)),
            user_warp: None,
            schedule: projection_limit.map(|_| {
                if zero_discount {
                    LatentSchedule::Thread
                } else {
                    LatentSchedule::Auto
                }
            }),
            parameters,
            initial,
            roots,
        }
    }

    /// Allocate a reusable tree, latent state cache and per-lane expansion buffers.
    pub fn prepare(
        &self,
        roots: &[Root],
        config: Config,
    ) -> Result<CudaRollout<'_, M, F, S>, Error> {
        let plan = Plan::new(&self.roots.table, roots, config)?;
        self.allocate(plan, config, roots.len(), 0, roots.len())
    }

    /// Run a fresh batch and read back completed root results.
    pub fn search(&self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, Error> {
        self.prepare(roots, config)?.run()
    }

    /// Run a fresh search and return contiguous row-major buffers.
    pub fn search_columns(&self, roots: &[Root], config: Config) -> Result<Columns, Error> {
        self.prepare(roots, config)?.run_columns()
    }

    /// Return only the action of each root. The device checks all output values before transferring one word per row. A missing decision maps to -1.
    pub fn search_actions(&self, roots: &[Root], config: Config) -> Result<Vec<i64>, Error> {
        self.prepare(roots, config)?.run_actions()
    }

    /// Launch one search and keep its model-independent trees resident. Check the completed batch with [`CudaForest::columns`] or [`CudaForest::revalue`].
    pub fn search_forest(&self, roots: &[Root], config: Config) -> Result<CudaForest, Error> {
        let mut workspace = self.prepare(roots, config)?;
        workspace.launch();
        Ok(CudaForest::freeze(workspace.batch))
    }
}

/// Search buffers for a recurrent model.
pub struct CudaRollout<'a, M, F: Clone = f64, S = f64> {
    model: &'a CudaModel<'a, M, F, S>,
    batch: CudaSearch<'a, F>,
    offset: usize,
    latent: Buffer,
    cooperative: bool,
    projections: usize,
    scratch: Buffer,
    reward: Buffer,
    value: Buffer,
    prior: Buffer,
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaRollout<'_, M, F, S>
{
    /// Size of the tree, cached state vectors, and shared projections in bytes.
    pub fn tree_bytes(&self) -> usize {
        self.batch.tree_bytes()
            + (self.latent.len + self.projections * self.model.width) * size_of::<S>()
    }

    /// Launch search and the compiled model together. Only the root results are read back.
    pub fn run(&mut self) -> Result<Vec<Outcome>, Error> {
        self.execute()
    }

    /// As [`Self::run`], writing directly into contiguous [`Columns`].
    pub fn run_columns(&mut self) -> Result<Columns, Error> {
        self.execute()
    }

    fn execute<T: Output>(&mut self) -> Result<T, Error> {
        self.launch();
        self.batch.read()
    }

    fn warp(&self, warps: usize, groups: usize) {
        self.launch_warp::<kernel::warp::Projected, f64>(warps, groups);
    }

    fn launch_warp<D: kernel::warp::Step<T>, T: StateScalar + CubeElement>(
        &self,
        warps: usize,
        groups: usize,
    ) {
        let b = &self.batch;
        let c = &self.model.roots.client;
        let launch = if F::SINGLE {
            kernel::single::model::warp::evaluate::launch::<D, T>
        } else {
            kernel::model::warp::evaluate::launch::<D, T>
        };
        launch(
            c,
            CubeCount::Static(b.rows.div_ceil(warps) as u32, 1, 1),
            CubeDim::new_1d((32 * warps) as u32),
            b.params.arg(),
            b.reals.arg(),
            b.model.index.arg(),
            b.model.weights.arg(),
            b.model.values.arg(),
            self.model.parameters.arg(),
            self.model.initial.arg(),
            b.tree.arg(),
            b.data.arg(),
            b.result.arg(),
            b.scores.arg(),
            self.latent.arg(),
            self.reward.arg(),
            self.value.arg(),
            self.prior.arg(),
            self.scratch.arg(),
            self.projections as u32,
            self.model.width as u32,
            self.model.parameters.len as u32,
            self.offset as u32,
            groups,
        );
    }

    fn launch(&mut self) {
        let b = &self.batch;
        if (self.cooperative || self.model.user_warp.is_some()) && b.plan.rounds > 0 {
            // A warp owns an independent tree. Avoid packing all
            // work onto a handful of multiprocessors at small batches.
            let warps = if b.rows <= 64 { 1 } else { 4 };
            if let Some((launch, _)) = self.model.user_warp {
                return launch(self, warps);
            }
            let actions = self.model.roots.table.actions;
            let groups = if (16..=128).contains(&actions) && b.plan.params.get(5) == Some(&0) {
                actions.div_ceil(32)
            } else {
                0
            };
            return self.warp(warps, groups);
        }
        model::Inline {
            parameters: &self.model.parameters,
            initial: &self.model.initial,
            latent: &self.latent,
            scratch: &self.scratch,
            reward: &self.reward,
            value: &self.value,
            prior: &self.prior,
            projections: self.projections,
            offset: self.offset,
        }
        .submit::<M, S, F>(b);
    }
}

impl<F: Precision + CubeElement> CudaTable<'_, F> {
    /// Use the resident table for batched or scalar decisions.
    pub fn planner(&self, config: Config) -> crate::Planner<'_> {
        crate::Planner::new(&self.table, config, move |roots| self.search(roots, config))
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaModel<'_, M, F, S>
{
    pub(crate) fn root_table(&self) -> &PackedTable<F> {
        &self.roots.table
    }

    /// Use the resident recurrent model for batched or scalar decisions.
    pub fn planner(&self, config: Config) -> crate::Planner<'_> {
        crate::Planner::new(self.root_table(), config, move |roots| {
            self.search(roots, config)
        })
    }
}
