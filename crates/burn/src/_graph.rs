//! Capture a sequence on the private model stream. The caller owns
//! every referenced buffer and drops the graph before those buffers.

use crate::Error;
use cudarc::driver::CudaStream;
use cudarc::driver::{
    CudaGraph,
    sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
};
use std::sync::Arc;

struct Recording<'a>(&'a Arc<CudaStream>);

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        // A launch can fail or unwind during capture. Restore the stream
        // even then. Nothing was submitted for execution.
        let _ = self.0.end_capture(CUgraphInstantiate_flags(0));
    }
}

pub(crate) fn capture(
    stream: &Arc<CudaStream>,
    record: impl FnOnce() -> Result<(), Error>,
) -> Result<CudaGraph, Error> {
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(|_| Error::Cuda("starting graph capture"))?;
    let guard = Recording(stream);
    record()?;
    std::mem::forget(guard);
    stream
        .end_capture(CUgraphInstantiate_flags(0))
        .map_err(|_| Error::Cuda("capturing the CUDA graph"))?
        .ok_or(Error::Cuda("empty CUDA graph"))
}
