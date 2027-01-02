//! Submit a library operation with the same stream ordering, error
//! propagation and capture lifetime as a CubeCL kernel.
use burn::backend::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::{
    cuda::CudaRuntime,
    server::{
        BufferBinding, Handle, MemoryLayoutDescriptor, Server as _, ServerError, ServerStorage,
        ServerUtilities,
    },
    zspace::metadata::Metadata,
};
use cubecl_common::{device::ServiceId, device_handle::DeviceHandle};
use cubecl_environment::{backtrace::BackTrace, stream::StreamId};
use cubecl_server::{
    id::KernelId,
    runtime::Runtime,
    stream::{ExecuteScope, WriteScoped},
};
use cudarc::driver::{
    CudaContext,
    sys::{self, CUstream},
};
use std::ffi::c_void;
use std::sync::Arc;

pub(super) type Server = <CudaRuntime as Runtime>::Server;

pub(super) fn error(reason: &'static str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: BackTrace::capture(),
    }
}

pub(super) fn context(
    service: ServiceId,
    stream: CUstream,
) -> Result<Arc<CudaContext>, ServerError> {
    let mut owner = std::ptr::null_mut();
    // SAFETY: the service holds this physical stream throughout the call.
    unsafe { sys::cuStreamGetCtx(stream, &mut owner) }
        .result()
        .map_err(|_| error("reading vendor context"))?;
    let context = CudaContext::new(usize::from(service.device.index_id))
        .map_err(|_| error("retaining vendor context"))?;
    if context.cu_ctx() != owner {
        return Err(error("mismatched vendor context"));
    }
    Ok(context)
}

pub(super) struct Pointers {
    pub service: ServiceId,
    pub stream: CUstream,
    pub recording: bool,
    pub left: *mut c_void,
    pub right: *mut c_void,
    pub out: *mut c_void,
    #[cfg(feature = "cube-lt")]
    pub extra: Option<*mut c_void>,
    pub scratch: *mut c_void,
    pub bytes: usize,
}

// Plan the same layout as Client::empty_tensor. Defer binding its
// storage until the service call that also issues the write. A consumer
// waiting for an older tensor on this stream must never acknowledge
// this allocation's cursor before its producer was submitted.
pub(super) fn destination(
    like: &CubeTensor,
    descriptor: MemoryLayoutDescriptor,
) -> Option<(CubeTensor, Handle)> {
    let device = DeviceHandle::<Server>::new(like.handle.service.device);
    let service = device.service_id();
    if service != like.handle.service || descriptor.elem_size != size_of::<f32>() {
        return None;
    }
    let utilities = device.utilities().downcast::<ServerUtilities>().ok()?;
    let shape = descriptor.shape.clone();
    let (base, mut layouts) =
        utilities
            .layout_policy
            .apply(service, StreamId::current(), &[descriptor]);
    let layout = layouts.pop()?;
    let output = CubeTensor::new(
        like.client.clone(),
        layout.memory,
        Metadata::new(shape, layout.strides),
        like.device.clone(),
        DType::F32,
    );
    Some((output, base))
}

// Two inputs, an optional third, a fresh destination, and optional
// stream-private scratch. Never retain pointers past the submission.
pub(super) struct Buffers {
    pub base: Handle,
    pub tensors: [BufferBinding; 3],
    pub third: Option<BufferBinding>,
    pub scratch: Option<BufferBinding>,
}

impl Buffers {
    pub fn launch<K: 'static>(
        self,
        server: &mut Server,
        id: StreamId,
        run: impl FnOnce(Pointers) -> Result<(), ServerError>,
    ) {
        let Self {
            base,
            tensors: [left, right, out],
            third,
            scratch,
        } = self;
        let service = out.service;
        let size = base.size();
        // CubeCL attaches a failed allocation to the unbound handle.
        if server.initialize_memory(base.memory, size, id).is_err() {
            return;
        }
        // Resolve the fresh destination before claiming the write. Once
        // claimed, even a read by the writer sees a provisional failure.
        let dst = server.get_resource(out.clone(), id);
        let workspace = scratch
            .as_ref()
            .map(|binding| server.get_resource(binding.clone(), id));
        let reads = || [&left, &right].into_iter().chain(third.iter());
        let _ = ExecuteScope::launching(
            server,
            KernelId::new::<K>(),
            id,
            reads(),
            std::iter::once(out.clone())
                .chain(scratch.iter().cloned())
                .collect(),
        )
        .execute(|server| {
            let dst = dst?;
            let workspace = workspace.transpose()?;
            // The scope has checked all reads. Resolve them together and
            // keep the stream guard until after submission. Its destructor
            // queues the event that releases other streams' pinned inputs.
            // Individual get_resource calls would queue that event too soon.
            let mut streams = server.write_streams().resolve(id, reads())?;
            let mut resource = |binding: &BufferBinding| {
                streams
                    .get(&binding.stream)
                    .memory_management_gpu
                    .managed_resource(
                        binding.memory.clone(),
                        binding.offset_start,
                        binding.offset_end,
                    )
            };
            let x = resource(&left)?;
            let y = resource(&right)?;
            let extra = third.as_ref().map(&mut resource).transpose()?;
            let stream = streams.current();
            // A recording needs the guards through its last replay.
            for binding in reads().chain([&out]).chain(scratch.iter()) {
                stream
                    .capturing
                    .touch(binding.stream, binding.memory.descriptor().location());
            }
            let (ptr, bytes) = match (workspace.as_ref(), scratch.as_ref()) {
                (Some(buffer), Some(binding)) => {
                    let addr = buffer.resource().ptr;
                    let aligned = addr
                        .checked_next_multiple_of(256)
                        .ok_or_else(|| error("aligning device workspace"))?;
                    let size = binding
                        .size_in_used()
                        .checked_sub(aligned - addr)
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| error("short device workspace"))?;
                    (aligned as *mut c_void, size)
                }
                _ => (std::ptr::null_mut(), 0),
            };
            #[cfg(not(feature = "cube-lt"))]
            debug_assert!(extra.is_none());
            run(Pointers {
                service,
                stream: stream.sys,
                recording: stream.capturing.is_recording(),
                left: x.resource().ptr as *mut c_void,
                right: y.resource().ptr as *mut c_void,
                out: dst.resource().ptr as *mut c_void,
                #[cfg(feature = "cube-lt")]
                extra: extra.as_ref().map(|v| v.resource().ptr as *mut c_void),
                scratch: ptr,
                bytes,
            })
        });
    }
}

#[cfg(all(test, not(feature = "cpu")))]
mod ordering;
