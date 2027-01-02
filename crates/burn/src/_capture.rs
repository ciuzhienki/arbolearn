//! Record fixed workloads with Burn's graph interface. A failed capture
//! is reported to the caller. Only owned, sealed workloads can replay.
use crate::{Device, Error, Network};
use burn::backend::{Backend, BackendGraph, Dispatch};
use burn::tensor::TensorData;
use cubecl_environment::stream::StreamId;
use std::cell::RefCell;
use std::{marker::PhantomData, rc::Rc};

#[cfg(all(feature = "cube-loss", feature = "cube-adam"))]
pub(crate) mod gradient;

#[cfg(feature = "profile-rolling")]
pub(crate) mod groups;

#[cfg(all(test, not(feature = "cpu")))]
mod isolation;

#[cfg(feature = "cube-blas")]
pub(crate) mod workspace;

struct Window<'a>(&'a Device);

impl Drop for Window<'_> {
    fn drop(&mut self) {
        // Close an interrupted recording even on unwind.
        let _ = Dispatch::graph_stop_capture(self.0.as_dispatch());
    }
}

// A failed read (including unwind) may have skipped the host barrier.
struct SyncOnFailure<'a>(&'a Device);

impl Drop for SyncOnFailure<'_> {
    fn drop(&mut self) {
        let _ = self.0.sync();
    }
}

// Like Burn capture(), but never silently retry with eager execution.
// A profile attributed to CUDA Graph must actually have captured the work.
// Keep this private. Replaying an arbitrary Network is not safe.
pub(crate) struct Recording<T> {
    graph: BackendGraph<Dispatch>,
    #[cfg(feature = "cube-blas")]
    _workspace: Option<cubecl::server::Handle>,
    pub(crate) output: T,
    device: Device,
    stream: StreamId,
    _local: PhantomData<Rc<()>>,
}

// A borrowed, single-use launch. Only the submission can enter the CUDA
// service thread. The recording and all host reads stay with the caller.
struct Launch<'a> {
    graph: &'a BackendGraph<Dispatch>,
    device: &'a Device,
    stream: StreamId,
}

impl Launch<'_> {
    fn submit(self) -> Result<(), Error> {
        if StreamId::current() != self.stream {
            return Err(Error::Cuda("submitting a Burn graph on the wrong stream"));
        }
        // SAFETY: Only enqueue constructs launches. Its caller holds the
        // inputs. CubeCL 0.11.4 guards touched pages and staging buffers,
        // including scratch, until the graph is destroyed.
        unsafe { Dispatch::graph_replay(self.device.as_dispatch(), self.graph) }
            .map_err(|_| Error::Cuda("replaying Burn graph"))
    }
}

impl<T> Recording<T> {
    pub(crate) fn new(
        device: &Device,
        make: impl FnMut() -> Result<T, Error> + Send,
    ) -> Result<Self, Error>
    where
        T: Send,
    {
        use cubecl::cuda::CudaRuntime;
        use cubecl_common::device_handle::{CallResultExt, DeviceHandle};
        use cubecl_server::runtime::Runtime;

        // Fusion calls the CUDA service through a separate runner. Holding
        // either service alone permits interleaving or a circular wait.
        // Check the resolved backend even if another crate enabled Fusion.
        if !crate::_cube::eager_cuda(device) {
            return Err(Error::Cuda("graph capture requires eager CUDA"));
        }
        let burn::backend::DispatchDevice::Cube(burn_cubecl::CubeDevice::Cuda(gpu)) =
            device.as_dispatch()
        else {
            return Err(Error::Dimensions);
        };
        let client = cubecl::Device::Cuda(gpu.clone()).client();
        let service =
            DeviceHandle::<<CudaRuntime as Runtime>::Server>::new(client.service_id().device);
        let stream = StreamId::current();
        // Independent logical streams can share a single physical
        // stream. Keep warmup and recording inside one service call.
        #[cfg(feature = "cube-blas")]
        let mut scratch = None;
        let (graph, output) = stream.executes(|| {
            #[cfg(feature = "cube-blas")]
            let keep = &mut scratch;
            service
                .exclusive(move || {
                    #[cfg(feature = "cube-blas")]
                    let _scope = workspace::enter(keep)?;
                    Self::record(device, make)
                })
                .unwrap_or_resume()
        })?;
        Ok(Self {
            graph,
            #[cfg(feature = "cube-blas")]
            _workspace: scratch,
            output,
            device: device.clone(),
            stream,
            _local: PhantomData,
        })
    }

    fn record(
        device: &Device,
        mut make: impl FnMut() -> Result<T, Error>,
    ) -> Result<(BackendGraph<Dispatch>, T), Error> {
        device
            .sync()
            .map_err(|_| Error::Cuda("synchronizing before graph capture"))?;
        let dispatch = device.as_dispatch();
        Dispatch::graph_prepare(dispatch).map_err(|_| Error::Cuda("preparing a Burn graph"))?;
        // CubeCL owns the stream from prepare, including all warmups.
        // A failed warmup must also call stop before another capture.
        let window = Window(device);
        // Keep outputs alive until each warmup completes.
        for _ in 0..3 {
            let out = make()?;
            device
                .sync()
                .map_err(|_| Error::Cuda("synchronizing before graph capture"))?;
            drop(out);
        }
        Dispatch::graph_start_capture(dispatch).map_err(|_| Error::Cuda("opening Burn graph"))?;
        let output = make()?;
        std::mem::forget(window);
        let graph = Dispatch::graph_stop_capture(dispatch).map_err(|_cause| {
            #[cfg(feature = "profile-graph")]
            eprintln!("Burn graph capture failed: {_cause:?}");
            Error::Cuda("recording Burn graph")
        })?;
        Ok((graph, output))
    }

    // A thread can change streams even though the owner cannot change threads.
    // Reject the call before staging writes to any private input.
    pub(crate) fn check_stream(&self) -> Result<(), Error> {
        if StreamId::current() != self.stream {
            return Err(Error::Cuda("using a Burn graph outside its capture stream"));
        }
        Ok(())
    }

    /// Caller retains every recorded input exclusively, on the capture stream.
    /// On success `read` must materialize a nonempty result on the host
    /// from the same stream. Recorded tensors stay private to the owner.
    /// Host copies of the outputs can be made after a successful read
    /// and before the next replay, on the recording stream.
    #[cfg(any(feature = "profile-graph", all(test, not(feature = "cpu"))))]
    pub(crate) unsafe fn read<R>(
        &mut self,
        read: impl FnOnce(&T) -> Result<R, Error>,
    ) -> Result<R, Error> {
        // SAFETY: Submit once, directly on the capture stream.
        unsafe { self.read_with(|launch| launch.submit(), read) }
    }

    /// Same contract as `read`, with private inputs staged on the
    /// recording stream before launch. The guard covers the upload too.
    #[cfg(feature = "profile-rolling")]
    pub(crate) unsafe fn read_refreshed<R>(
        &mut self,
        inputs: crate::_cube::refresh::Inputs,
        read: impl FnOnce(&T) -> Result<R, Error>,
    ) -> Result<R, Error> {
        // SAFETY: The caller pins the inputs. Upload validates disjoint
        // storage and submits the graph only after all writes succeed.
        unsafe { self.read_with(|start| inputs.upload(|| start.submit()), read) }
    }

    /// Submit on this recording's stream. The caller must keep the private
    /// slots live and exclusive, order every read before overwriting them,
    /// and complete a host read or sync even on error or unwind.
    unsafe fn enqueue(
        &self,
        start: impl FnOnce(Launch<'_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.check_stream()?;
        start(Launch {
            graph: &self.graph,
            device: &self.device,
            stream: self.stream,
        })
    }

    /// Same contract as `read`. On success `start` must have submitted the
    /// launch on the current CubeCL stream before it returns.
    unsafe fn read_with<R>(
        &mut self,
        start: impl FnOnce(Launch<'_>) -> Result<(), Error>,
        read: impl FnOnce(&T) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.check_stream()?;
        self.stream.executes(|| {
            let guard = SyncOnFailure(&self.device);
            // SAFETY: The caller keeps the inputs live and waits for completion
            // through the read below. The guard covers errors and unwinding.
            unsafe { self.enqueue(start)? };
            // A same-stream host read already waits for the entire graph,
            // including any updates that follow the computation of its losses.
            let result = read(&self.output)?;
            std::mem::forget(guard);
            Ok(result)
        })
    }
}

/// Freeze the inference part of a predictor, search evaluator, or policy into a CUDA
/// graph. Available for [`crate::Mlp`] and [`crate::ResidualNet`] snapshots.
/// Encoders, action masks, root rules and sampling remain outside the graph.
/// The captured weights do not change when training continues.
///
/// `rows` sets the graph capacity. Longer requests split in order. Row-independent networks transfer only live rows in a short final block. Other networks repeat valid rows and discard the extra outputs. A capture and all its clones share buffers on one thread.
pub trait PrepareCudaGraph {
    /// The same evaluator or policy with a recorded network.
    type Prepared;

    /// Record the network on CUDA device `ordinal`. Preparation copies the
    /// weights once and runs warmup. Reuse the result across decisions.
    /// Preparation reserves the CubeCL CUDA service through capture.
    /// This requires eager CUDA. The Fusion backend cannot isolate capture
    /// from other threads on the same physical stream.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid dimensions, unavailable devices, unreadable
    /// weights or graph capture failures. Keep the prepared evaluator on the
    /// same CubeCL stream. Requires a working CUDA runtime.
    fn prepare_cuda_graph(self, ordinal: usize, rows: usize) -> Result<Self::Prepared, Error>;
}

// Implementations must copy all parameters into a new, private model.
// No user-defined forward or shared, mutable tensor can enter the capture.
pub(crate) trait Snapshot: Network {
    // A live output must be independent of every other input row, even when an earlier batch left a NaN or infinity in the unused suffix.
    const INDEPENDENT_ROWS: bool = false;

    fn snapshot(&self, device: &Device) -> Result<Self, Error>;
}

/// A shared, thread-local CUDA graph owned by a policy or search evaluator.
/// Created by [`PrepareCudaGraph`]. All input and output storage stays private.
#[derive(Clone)]
pub struct Captured<M> {
    runner: Rc<RefCell<Predictor<M>>>,
    rows: usize,
    inputs: usize,
}

impl<M> std::fmt::Debug for Captured<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Captured")
            .field("rows", &self.rows)
            .field("inputs", &self.inputs)
            .finish_non_exhaustive()
    }
}

impl<M: Network> Captured<M> {
    pub(crate) fn new(model: &M, ordinal: usize, rows: usize) -> Result<Self, Error>
    where
        M: Snapshot,
    {
        let count = cudarc::driver::CudaContext::device_count()
            .map_err(|_| Error::Cuda("querying CUDA devices"))?;
        if ordinal >= usize::try_from(count).map_err(|_| Error::Dimensions)?
            || u16::try_from(ordinal).is_err()
        {
            return Err(Error::Cuda("invalid device index"));
        }
        let inputs = model.inputs();
        let model = model.snapshot(&Device::cuda(ordinal))?;
        let len = rows.checked_mul(inputs).ok_or(Error::Dimensions)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| Error::Dimensions)?;
        data.resize(len, 0f32);
        let init = TensorData::new(data, [rows, inputs]);
        let runner = Predictor::build(model, init, ordinal, true)?;
        Ok(Self {
            runner: Rc::new(RefCell::new(runner)),
            rows,
            inputs,
        })
    }

    pub(crate) fn score(&self, data: Vec<f32>, _: &Device) -> Result<Vec<f32>, Error>
    where
        M: Snapshot,
    {
        if data.is_empty() || self.inputs == 0 || !data.len().is_multiple_of(self.inputs) {
            return Err(Error::Dimensions);
        }
        let rows = data.len() / self.inputs;
        let data = TensorData::new(data, [rows, self.inputs]);
        let mut runner = self
            .runner
            .try_borrow_mut()
            .map_err(|_| Error::Cuda("re-entering a captured predictor"))?;
        let output = if rows == self.rows {
            runner.predict(Some(data))?
        } else {
            runner.predict_prefix(data)?
        };
        if !crate::_network::all_finite(&output) {
            return Err(Error::Output);
        }
        Ok(output)
    }
}

mod predict;
pub use predict::Predictor;

#[cfg(all(test, not(feature = "cpu")))]
#[test]
fn replay_recovers_after_a_failed_or_interrupted_read() -> Result<(), Error> {
    use burn::tensor::Tensor;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let device = Device::cuda(0);
    if !crate::_cube::eager_cuda(&device) {
        return Ok(());
    }
    let input = Tensor::<1>::from_floats([1.25, -3.5], &device);
    let mut run = Recording::new(&device, || Ok(input.clone() * 2.))?;
    // SAFETY: The owner and retained input stay on this thread. Only the
    // successful closure returns data, from a fully materialized host read.
    unsafe {
        assert!(matches!(
            run.read(|_| Err::<(), _>(Error::Output)),
            Err(Error::Output)
        ));
        let result = catch_unwind(AssertUnwindSafe(|| {
            run.read::<()>(|_| std::panic::resume_unwind(Box::new(())))
        }));
        assert!(result.is_err());
        let values = run.read(|x| {
            x.clone()
                .try_into_data()
                .map_err(|_| Error::Output)?
                .try_into_vec::<f32>()
                .map_err(|_| Error::Output)
        })?;
        assert_eq!(values, [2.5, -7.]);
    }
    Ok(())
}

#[cfg(all(test, not(feature = "cpu")))]
#[test]
fn interrupted_warmups_release_the_stream_before_the_next_capture() -> Result<(), Error> {
    use burn::tensor::Tensor;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let device = Device::cuda(0);
    if !crate::_cube::eager_cuda(&device) {
        return Ok(());
    }
    let input = Tensor::<1>::from_floats([2.], &device);
    for stage in 0..=3 {
        for unwind in [false, true] {
            let mut attempt = 0;
            let result = catch_unwind(AssertUnwindSafe(|| {
                Recording::new(&device, || {
                    let output = input.clone() * 3.;
                    if attempt == stage {
                        if unwind {
                            std::panic::resume_unwind(Box::new(()));
                        }
                        return Err(Error::Output);
                    }
                    attempt += 1;
                    Ok(output)
                })
            }));
            if unwind {
                assert!(result.is_err());
            } else {
                assert!(matches!(result, Ok(Err(Error::Output))));
            }
            let mut run = Recording::new(&device, || Ok(input.clone() * 4.))?;
            // SAFETY: The input lives through replay and only a scalar escapes.
            let value = unsafe {
                run.read(|out| {
                    out.clone()
                        .try_into_scalar::<f32>()
                        .map_err(|_| Error::Output)
                })?
            };
            assert_eq!(value, 8.);
        }
    }
    Ok(())
}

#[cfg(all(test, not(feature = "cpu")))]
mod tests;
