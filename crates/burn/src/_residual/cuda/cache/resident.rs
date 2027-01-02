//! Fixed-shape inference between two kernels of a batched tree search.
use super::super::{Mode, buffer};
use super::{Buffers, CudaResidual, CudaSlice, Error, Plan};
use arbolearn_device::cuda::CudaMatrix;
use cubecl_environment::stream::StreamId;
use cudarc::driver::{CudaFunction, CudaGraph, CudaStream, LaunchConfig, PushKernelArg};

mod queue;
pub use queue::{CudaPredictor, CudaResidualQueue};

struct Exchange {
    input: CudaMatrix<f32>,
    output: CudaMatrix<f32>,
}

/// Reusable device grids and convolution plan for one block of trees.
/// Each call reads all observation rows, including padding. Keep one
/// instance per batch shape. It borrows the model and its weights.
pub struct CudaResidualBatch<'a> {
    model: &'a CudaResidual,
    bytes: usize,
    active: Option<Box<Prepared>>,
}

struct Prepared {
    // Destroy the graph before its grids, workspace and kernels.
    graph: Option<CudaGraph>,
    plan: Plan,
    buffers: Buffers,
    workspace: CudaSlice<u8>,
    import: CudaFunction,
    export: CudaFunction,
    io: Exchange,
}

impl Plan {
    fn resident_bytes(&self) -> Result<usize, Error> {
        // Two copies at each boundary (exchange and model), plus
        // the reusable hidden grids and convolution workspace.
        // Each element count fits in i32 by construction.
        let elements = 2 * self.in_len as u64
            + 2 * self.out_len as u64
            + self.len as u64
            + self.inner_len.unwrap_or(0) as u64
            + self.bias_len.unwrap_or(0) as u64;
        usize::try_from(elements * size_of::<f32>() as u64)
            .ok()
            .and_then(|bytes| self.bytes.checked_add(bytes))
            .ok_or(Error::Dimensions)
    }
}

impl CudaResidual {
    /// Size of the data buffers for one [`Self::prepare_resident`]
    /// pass, including both exchange matrices and the cuDNN workspace.
    /// Queries the convolution plan without allocating the activation
    /// grids. Excludes model weights, driver allocations, graph metadata,
    /// and any storage used by a separate call to [`Self::predict`].
    ///
    /// # Errors
    ///
    /// Rejects empty batches, invalid grid sizes, and cuDNN errors.
    pub fn resident_workspace_bytes(&self, rows: usize) -> Result<usize, Error> {
        if rows == 0 {
            return Err(Error::Dimensions);
        }
        bind(&self.stream)?;
        Plan::new(self, rows)?.resident_bytes()
    }

    /// Prepare in-device inference on an owned CubeCL observation grid.
    /// Each row has the same feature order as [`Self::predict`]. The
    /// input is reusable through [`CudaResidualBatch::observations`].
    /// This also accepts a [resident checkpoint](crate::CudaCheckpoint).
    ///
    /// # Errors
    ///
    /// Requires a matching device, input width and valid cuDNN batch
    /// dimensions. Reports failures to reserve grids or load NVRTC.
    pub fn prepare_resident(&self, input: CudaMatrix<f32>) -> Result<CudaResidualBatch<'_>, Error> {
        let c = self.config;
        let (n, width) = input.shape();
        let device = self.stream.context().ordinal();
        if n == 0 || width != c.image.iter().product::<usize>() || input.device() != device {
            return Err(Error::Dimensions);
        }
        bind(&self.stream)?;
        let plan = Plan::new(self, n)?;
        let bytes = plan.resident_bytes()?;
        let buffers = Buffers::new(self, &plan)?;
        let workspace = self
            .stream
            .alloc_zeros(plan.bytes)
            .map_err(|_| Error::Cuda("workspace allocation"))?;
        let (import, export) = self.exchange_kernels()?;
        let width = c.actions + c.values;
        let output = CudaMatrix::from_rows(width, buffer(n, width)?, device)
            .map_err(|_| Error::Cuda("reserving scores"))?;
        Ok(CudaResidualBatch {
            model: self,
            bytes,
            active: Some(Box::new(Prepared {
                graph: None,
                plan,
                buffers,
                workspace,
                import,
                export,
                io: Exchange { input, output },
            })),
        })
    }

    fn exchange_kernels(&self) -> Result<(CudaFunction, CudaFunction), Error> {
        if let Some(kernels) = self.exchange.get() {
            return Ok(kernels.clone());
        }
        use crate::_cuda_module::Source;
        static SOURCE: Source = Source::new("residual inference");
        let function = SOURCE.kernels(&self.stream, include_str!("resident.cu"))?;
        let kernels = (
            function("import_observations")?,
            function("export_predictions")?,
        );
        Ok(self.exchange.get_or_init(|| kernels).clone())
    }
}

fn bind(stream: &CudaStream) -> Result<(), Error> {
    stream
        .context()
        .bind_to_thread()
        .map_err(|_| Error::Cuda("binding device"))
}

impl CudaResidualBatch<'_> {
    /// Data buffer bytes including both exchange grids. See
    /// [`CudaResidual::resident_workspace_bytes`] for exclusions.
    #[must_use]
    pub fn workspace_bytes(&self) -> usize {
        self.bytes
    }

    /// The observation grid supplied at creation. A kernel on the
    /// matrix client may replace its contents before each inference.
    ///
    /// # Errors
    ///
    /// A batch is disabled if both the stream and fallback device waits fail.
    pub fn observations(&mut self) -> Result<&CudaMatrix<f32>, Error> {
        Ok(&self.ready()?.io.input)
    }

    fn ready(&self) -> Result<&Prepared, Error> {
        self.active.as_deref().ok_or(Error::Cuda("disabled batch"))
    }

    fn guarded<T>(
        &mut self,
        stream: Option<StreamId>,
        run: impl FnOnce(&mut Prepared) -> T,
    ) -> Result<T, Error> {
        let mut status = Ok(());
        let value = {
            let guard = Drain {
                slot: &mut self.active,
                model: self.model,
                stream,
                status: &mut status,
            };
            run(guard
                .slot
                .as_deref_mut()
                .ok_or(Error::Cuda("disabled batch"))?)
        };
        status?;
        Ok(value)
    }

    /// Warm up and capture a fixed-shape inference pass. Later [runs](Self::run)
    /// use a single CUDA graph launch including layout conversion and
    /// output checks. New features can be written between calls. Repeated
    /// captures have no effect.
    ///
    /// # Errors
    ///
    /// Reports warm-up or capture failures. The synchronization safeguards
    /// are the same as for [`Self::run`].
    pub fn capture(&mut self) -> Result<(), Error> {
        if self.ready()?.graph.is_some() {
            return Ok(());
        }
        self.run()?;
        let model = self.model;
        let batch = self
            .active
            .as_deref_mut()
            .ok_or(Error::Cuda("disabled batch"))?;
        batch.graph = Some(super::super::graph::capture(&model.stream, || {
            batch.submit(model)
        })?);
        Ok(())
    }

    /// Return action logits followed by bounded values for every row.
    /// Any nonfinite feature or raw prediction makes that entire row
    /// NaN. In a search, leave such a row unanswered to propagate the
    /// error. Inactive padding may be ignored.
    ///
    /// Waits for CubeCL accesses to both matrices and finishes all work
    /// on the network stream. No features or scores cross the host.
    /// Schedule the last CubeCL read before the next call.
    ///
    /// # Errors
    ///
    /// Reports device and launch failures. If both a stream wait and
    /// the fallback device wait fail, the batch is disabled. Its buffers
    /// remain allocated and the trainer can no longer reset the weights.
    pub fn run(&mut self) -> Result<&CudaMatrix<f32>, Error> {
        let io = &self.ready()?.io;
        io.input
            .wait_pair(&io.output)
            .map_err(|_| Error::Cuda("waiting for model buffers"))?;
        let model = self.model;
        bind(&model.stream)?;
        self.guarded(None, |batch| match &batch.graph {
            Some(graph) => graph
                .launch()
                .map_err(|_| Error::Cuda("replaying the inference graph")),
            None => batch.submit(model),
        })??;
        Ok(&self.ready()?.io.output)
    }
}

impl Prepared {
    fn submit(&mut self, model: &CudaResidual) -> Result<(), Error> {
        let io = &self.io;
        let stream = &model.stream;
        let c = model.config;
        let [h, w, channels] = c.image;
        let pixels = (h * w) as u32;
        let input = io.input.device_ptr();
        let length = self.plan.in_len as u32;
        let channels = channels as u32;
        let nchw = u32::from(model.mode == Mode::Winograd);
        let launch = |blocks| LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Plan checked the products and restricts offsets to
        // i32::MAX. Both allocations hold length floats. The reserved
        // address stays valid until the caller synchronizes the stream.
        unsafe {
            stream
                .launch_builder(&self.import)
                .arg(&input)
                .arg(&mut self.buffers.features)
                .arg(&length)
                .arg(&pixels)
                .arg(&channels)
                .arg(&nchw)
                .launch(launch(length.div_ceil(128)))
        }
        .map_err(|_| Error::Cuda("importing features"))?;
        self.buffers
            .forward(model, &self.plan, &mut self.workspace)?;
        let output = io.output.device_ptr();
        let rows = self.plan.n as u32;
        let width = (c.actions + c.values) as u32;
        let actions = c.actions as u32;
        let inputs = length / rows;
        // SAFETY: The export owns one warp per row. Each reads
        // `inputs` features and `width` scores and writes to a distinct
        // row of the separate, reserved output matrix on this device.
        unsafe {
            stream
                .launch_builder(&self.export)
                .arg(&self.buffers.features)
                .arg(&self.buffers.output)
                .arg(&output)
                .arg(&rows)
                .arg(&inputs)
                .arg(&width)
                .arg(&actions)
                .launch(launch(rows.div_ceil(4)))
        }
        .map_err(|_| Error::Cuda("exporting predictions"))?;
        Ok(())
    }
}

// The guard lives outside the callback. Both normal return and unwind
// wait for completion. A failed write can short-circuit a buffer wait,
// so the barrier on a CubeCL stream must be unconditional.
struct Drain<'a> {
    slot: &'a mut Option<Box<Prepared>>,
    model: &'a CudaResidual,
    stream: Option<StreamId>,
    status: &'a mut Result<(), Error>,
}

impl Drop for Drain<'_> {
    fn drop(&mut self) {
        use std::mem::ManuallyDrop;
        let Some(active) = self.slot.take() else {
            return;
        };
        // Keep the complete graph alive even if the barrier itself panics.
        let batch = ManuallyDrop::new(active);
        let weights = ManuallyDrop::new(self.model.weights.clone());
        let failed = match self.stream {
            Some(id) => {
                let event = id.executes(|| batch.io.input.client().sync());
                cubecl::future::block_on(event).is_err()
            }
            None => self.model.stream.synchronize().is_err(),
        };
        if failed {
            *self.status = Err(Error::Cuda("waiting for inference"));
            if self.model.stream.context().synchronize().is_err() {
                // Both waits failed. Leave the batch disabled and retain
                // all graph resources. The extra weight owner makes future
                // attempts to reset this trainer fail before any writes.
                return;
            }
        }
        *self.slot = Some(ManuallyDrop::into_inner(batch));
        drop(ManuallyDrop::into_inner(weights));
    }
}

#[cfg(test)]
mod tests;
