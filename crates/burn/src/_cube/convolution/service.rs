//! A cuDNN handle follows the CUDA service, never the calling thread.
//! Plans contain only host descriptors. No device pointer is cached.
use super::super::vendor::{self, Buffers, Server, error};
use super::{Geometry, Pass, library::Plan};
use cubecl::server::BufferBinding;
use cubecl_common::{device::ServiceId, device_handle::DeviceHandle};
use cubecl_environment::stream::StreamId;
use cubecl_server::stream::WriteScoped;
use cudarc::cudnn::{result, sys::cudnnHandle_t};
use cudarc::driver::{CudaContext, sys::CUstream};
use std::{cell::RefCell, sync::Arc};

struct Library {
    service: ServiceId,
    context: Arc<CudaContext>,
    handle: cudnnHandle_t,
    plans: Vec<(Operation, Plan)>,
}

impl Drop for Library {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            self.plans.clear();
            // SAFETY: this service owns its handle in this CUDA context.
            let _ = unsafe { result::destroy_handle(self.handle) };
        }
    }
}

thread_local! {
    static LIBRARIES: RefCell<Vec<Library>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Operation {
    pub shape: Geometry,
    pub pass: Pass,
}

impl Operation {
    fn with<T>(
        self,
        service: ServiceId,
        stream: CUstream,
        recording: bool,
        run: impl FnOnce(cudnnHandle_t, &Plan) -> T,
    ) -> Option<T> {
        LIBRARIES.with_borrow_mut(|devices| {
            let library = if let Some(l) = devices.iter_mut().find(|v| v.service == service) {
                l
            } else {
                if recording || !super::library::symbols::available() {
                    return None;
                }
                let context = vendor::context(service, stream).ok()?;
                let handle = result::create_handle().ok()?;
                devices.push(Library {
                    service,
                    context,
                    handle,
                    plans: Vec::new(),
                });
                devices.last_mut()?
            };
            let handle = library.handle;
            // SAFETY: the service owns the resolved stream and serializes
            // all calls on its library handle.
            unsafe { result::set_stream(handle, stream.cast()) }.ok()?;
            let plan = if let Some((_, plan)) = library.plans.iter().find(|(op, _)| *op == self) {
                plan
            } else {
                // SAFETY: the handle now targets the current stream. The
                // algorithm ranking queries no tensor data or device pointers.
                let plan = unsafe { Plan::new(handle, self.shape, self.pass) }?;
                // Bound host descriptor retention for variable shape callers.
                if library.plans.len() == 32 {
                    library.plans.remove(0);
                }
                library.plans.push((self, plan));
                &library.plans.last()?.1
            };
            Some(run(handle, plan))
        })
    }

    // A capability decision on the service, not a CUDA synchronization.
    // Check before claiming the output, so a miss can use Burn normally.
    pub fn bytes(
        self,
        device: &DeviceHandle<Server>,
        service: ServiceId,
        id: StreamId,
    ) -> Option<usize> {
        device
            .submit_blocking(move |server| {
                let mut streams = server
                    .write_streams()
                    .resolve(id, std::iter::empty::<&BufferBinding>())
                    .ok()?;
                let stream = streams.current();
                self.with(
                    service,
                    stream.sys,
                    stream.capturing.is_recording(),
                    |_, p| p.bytes(),
                )
            })
            .unwrap_or_else(|e| e.resume())
    }

    pub fn launch(self, server: &mut Server, id: StreamId, buffers: Buffers) {
        buffers.launch::<Self>(server, id, |p| {
            self.with(p.service, p.stream, p.recording, |handle, plan| {
                if p.bytes < plan.bytes() {
                    return Err(error("short cuDNN workspace"));
                }
                let (x, w, y) = match self.pass {
                    Pass::Forward => (p.left, p.right, p.out),
                    Pass::Data => (p.out, p.right, p.left),
                    Pass::Filter => (p.left, p.out, p.right),
                };
                // SAFETY: the caller checked the exact input, filter and
                // output spans in this geometry. Buffers owns the fresh
                // destination and separate scratch through enqueue.
                unsafe { plan.launch(handle, x, w, y, p.scratch) }
            })
            .ok_or_else(|| error("binding prepared cuDNN convolution"))?
        });
    }
}
