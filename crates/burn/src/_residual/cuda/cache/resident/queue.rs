//! Enqueue the graph between CubeCL kernels on their own stream. Use the
//! server's ordinary write claims so a failed encoder can't replay stale data.
use super::{CudaMatrix, CudaResidualBatch, Error, Exchange};
use cubecl::{cuda::CudaRuntime, prelude::BufferArg};
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::{backtrace::BackTrace, stream::StreamId};
use cubecl_server::{
    id::KernelId,
    runtime::Runtime,
    server::{BufferBinding, ServerError},
    stream::{ExecuteScope, WriteScoped},
};
use cudarc::driver::{CudaContext, sys};
use std::sync::{Arc, Mutex};

type Server = <CudaRuntime as Runtime>::Server;
struct Inference;

/// Two grids for an in-device expansion. A search can use the same
/// encoder and decoder with a [synchronous batch](CudaResidualBatch)
/// or a [queued graph](CudaResidualQueue). Submit all kernels on the
/// same CubeCL stream and finish reading one result before reusing it.
pub trait CudaPredictor {
    /// Grid to fill with the next observations.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch has been disabled.
    fn input(&mut self) -> Result<&CudaMatrix<f32>, Error>;
    /// Enqueue predictions for all input rows. Results are available
    /// to following CubeCL kernels on the same stream.
    ///
    /// # Errors
    ///
    /// Reports inference and stream failures.
    fn predict(&mut self) -> Result<&CudaMatrix<f32>, Error>;
}

impl CudaPredictor for CudaResidualBatch<'_> {
    fn input(&mut self) -> Result<&CudaMatrix<f32>, Error> {
        self.observations()
    }

    fn predict(&mut self) -> Result<&CudaMatrix<f32>, Error> {
        self.run()
    }
}

impl CudaPredictor for CudaResidualQueue<'_> {
    fn input(&mut self) -> Result<&CudaMatrix<f32>, Error> {
        Ok(self.observations())
    }

    fn predict(&mut self) -> Result<&CudaMatrix<f32>, Error> {
        self.run()
    }
}

fn failed(reason: &str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: BackTrace::capture(),
    }
}

fn binding(m: &CudaMatrix<f32>) -> Result<BufferBinding, Error> {
    // SAFETY: Both bindings stay inside the owning client's inference
    // scope. The exchange owns the output exclusively for each launch.
    match unsafe { m.arg() } {
        BufferArg::Handle { handle } => Ok(handle.handle),
        BufferArg::Alias { .. } => Err(Error::Dimensions),
    }
}

/// A graph borrowed for one sequence of in-device inference calls.
/// Use [`CudaResidualBatch::with_queue`] to obtain it.
pub struct CudaResidualQueue<'a> {
    device: DeviceHandle<Server>,
    context: &'a Arc<CudaContext>,
    scope: &'a Scope,
    submitted: usize,
    io: &'a Exchange,
    input: BufferBinding,
    output: BufferBinding,
}

impl CudaResidualQueue<'_> {
    /// Grid for the next feature kernel on this stream.
    #[must_use]
    pub fn observations(&self) -> &CudaMatrix<f32> {
        &self.io.input
    }

    /// Schedule both prediction heads. Submit any consuming kernels on
    /// the same stream before overwriting the output on the next call.
    /// Wait until the scope ends before accessing device pointers from
    /// outside CubeCL. [`CudaResidualBatch::run`] describes the row layout.
    ///
    /// # Errors
    ///
    /// Detects a changed stream immediately. The enclosing scope reports
    /// failed inputs and launch errors even if no output was downloaded.
    pub fn run(&mut self) -> Result<&CudaMatrix<f32>, Error> {
        let id = self.input.stream;
        if StreamId::current() != id {
            return Err(Error::Cuda("changed inference stream"));
        }
        let (read, write) = (self.input.clone(), self.output.clone());
        let context = self.context.clone();
        let gate = self.scope.0.clone();
        self.submitted = self.submitted.checked_add(1).ok_or(Error::Dimensions)?;
        self.device.submit(move |server| {
            // A canceled scope never touches the graph or its bindings.
            // Hold the lock through submission, never through GPU work.
            let Ok(mut state) = gate.lock() else { return };
            let Some(graph) = state.graph else { return };
            let mut cause = "checking inference inputs";
            let mut fault = |reason: &'static str| {
                cause = reason;
                failed(reason)
            };
            let launched = ExecuteScope::launching(
                server,
                KernelId::new::<Inference>(),
                id,
                std::iter::once(&read),
                vec![write.clone()],
            )
            .execute(|s| {
                context
                    .bind_to_thread()
                    .map_err(|_| fault("binding inference context"))?;
                let mut streams = s.write_streams().resolve(id, [&read, &write].into_iter())?;
                let current = streams.current();
                let stream = current.sys;
                let mut ctx = std::ptr::null_mut();
                let mut capture = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                // SAFETY: The server owns this stream for the whole call.
                unsafe {
                    sys::cuStreamGetCtx(stream, &mut ctx)
                        .result()
                        .map_err(|_| fault("reading inference context"))?;
                    sys::cuStreamIsCapturing(stream, &mut capture)
                        .result()
                        .map_err(|_| fault("checking inference stream"))?;
                }
                if ctx != context.cu_ctx()
                    || current.capturing.is_active()
                    || capture != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
                {
                    return Err(fault("incompatible inference stream"));
                }
                // SAFETY: The borrowed executable belongs to this context.
                // The stream orders the encoder, graph and decoder. A private
                // guard drains the stream before releasing any graph resource.
                unsafe { sys::cuGraphLaunch(graph as sys::CUgraphExec, stream) }
                    .result()
                    .map_err(|_| fault("replaying inference graph"))
            })
            .into_result();
            state.completed += 1;
            if launched.is_err() {
                state.error.get_or_insert(Error::Cuda(cause));
            }
        });
        Ok(&self.io.output)
    }
}

// The worker takes 'static tasks, but the executable belongs to this
// batch. Keep its address behind a revocable lock rather than letting
// a pending task own a pointer beyond the borrow.
struct Scope(Arc<Mutex<State>>);

struct State {
    graph: Option<usize>,
    completed: usize,
    error: Option<Error>,
}

impl Scope {
    fn open(graph: &cudarc::driver::CudaGraph) -> Self {
        Self(Arc::new(Mutex::new(State {
            graph: Some(graph.cu_graph_exec() as usize),
            completed: 0,
            error: None,
        })))
    }

    fn finish(&self, queue: &CudaResidualQueue<'_>) -> Result<(), Error> {
        let fault = || Error::Cuda("inference runner stopped");
        // A search that reads actions has already drained the worker.
        // Callbacks that only queue kernels need one handoff at the end.
        if self.0.lock().map_err(|_| fault())?.completed != queue.submitted {
            queue.device.submit_blocking(|_| ()).map_err(|_| fault())?;
        }
        let state = self.0.lock().map_err(|_| fault())?;
        if state.completed != queue.submitted {
            return Err(fault());
        }
        state.error.map_or(Ok(()), Err)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        // Runs even on a panic or a failed runner handoff, before the
        // outer guard waits for the GPU and returns the resources.
        self.0.lock().unwrap_or_else(|e| e.into_inner()).graph = None;
    }
}

impl CudaResidualBatch<'_> {
    /// Run a sequence of predictions between CubeCL kernels, with one
    /// wait for GPU completion at scope exit. Captures the graph on first
    /// use. Allocate both grids and run this scope on the same CubeCL
    /// stream. Nested stream capture is unsupported.
    ///
    /// # Errors
    ///
    /// Reports setup, launch and synchronization failures. The callback may
    /// return its own result, including a failed search.
    pub fn with_queue<T>(
        &mut self,
        run: impl FnOnce(&mut CudaResidualQueue<'_>) -> T,
    ) -> Result<T, Error> {
        let id = StreamId::current();
        let io = &self.ready()?.io;
        let input = binding(&io.input)?;
        let output = binding(&io.output)?;
        let device = DeviceHandle::<Server>::new(input.service.device);
        if input.service != device.service_id()
            || output.service != input.service
            || input.stream != id
            || output.stream != id
        {
            return Err(Error::Cuda("incompatible inference grids"));
        }
        self.capture()?;
        let context = self.model.stream.context();
        self.guarded(Some(id), |batch| {
            let graph = batch.graph.as_ref().ok_or(Error::Cuda("missing graph"))?;
            let scope = Scope::open(graph);
            let mut queue = CudaResidualQueue {
                device,
                context,
                scope: &scope,
                submitted: 0,
                io: &batch.io,
                input,
                output,
            };
            let result = run(&mut queue);
            scope.finish(&queue)?;
            Ok(result)
        })?
    }
}

#[cfg(test)]
#[test]
#[allow(clippy::unwrap_used)]
fn failed_encoder_skips_graph_and_surfaces_even_without_a_reader() -> Result<(), Error> {
    let model = super::super::tiny_model()?;
    let input = CudaMatrix::from_rows(1, vec![1.; 7], 0).unwrap();
    let mut batch = model.prepare_resident(input)?;
    let failure = batch.with_queue(|q| {
        // Inject a failed encoder through the same write-claim mechanism
        // a real compiler or launch error would use. The input still holds
        // finite rows, so a silent replay would look successful.
        let write = q.input.clone();
        q.device.submit(move |server| {
            let _ = ExecuteScope::over(server, write.stream, vec![write])
                .execute(|_| Err::<(), _>(failed("injected encoder failure")))
                .into_result();
        });
        q.run().unwrap();
    });
    assert_eq!(failure, Err(Error::Cuda("checking inference inputs")));
    assert!(batch.ready()?.io.output.read().is_err());
    batch.with_queue(|q| {
        super::tests::write(q.observations(), 1);
        q.run().unwrap();
    })?;
    let got = batch.ready()?.io.output.read().unwrap();
    assert_eq!(batch.run()?.read().unwrap(), got);
    Ok(())
}
