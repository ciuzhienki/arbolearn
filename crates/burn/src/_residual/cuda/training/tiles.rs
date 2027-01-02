//! Transform each 3×3 filter once and keep the transformed tiles of
//! one 32-channel board in shared memory. All launches use the fit stream.

use super::{CudaStream, Data, Error, RESIDUAL_SCALE, Source, allocate};
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use std::sync::Arc;

pub(super) struct Hidden {
    boards: u32,
    transform: CudaFunction,
    forward: CudaFunction,
    reverse: CudaFunction,
    weights: Data,
    stream: Arc<CudaStream>,
}

impl Hidden {
    pub fn new(
        boards: u32,
        transform: CudaFunction,
        forward: CudaFunction,
        reverse: CudaFunction,
        stream: &Arc<CudaStream>,
    ) -> Result<Self, Error> {
        if !matches!(boards, 32 | 64 | 128) {
            return Err(Error::Dimensions);
        }
        Ok(Self {
            boards,
            transform,
            forward,
            reverse,
            weights: allocate(stream, 16 * 32 * 32)?,
            stream: stream.clone(),
        })
    }

    pub fn forward(
        &mut self,
        x: &Data,
        w: &Data,
        y: &mut Data,
        source: Source<'_>,
    ) -> Result<(), Error> {
        match source {
            Source::Hidden => self.run(x, w, Some(x), y, 1.),
            Source::Residual(z) => self.run(x, w, Some(z), y, RESIDUAL_SCALE),
            Source::Stem | Source::Accumulate => Err(Error::Dimensions),
        }
    }

    pub fn reverse(&mut self, dy: &Data, w: &Data, dx: &mut Data, scale: f32) -> Result<(), Error> {
        self.run(dy, w, None, dx, scale)
    }

    fn run(
        &mut self,
        x: &Data,
        w: &Data,
        extra: Option<&Data>,
        y: &mut Data,
        scale: f32,
    ) -> Result<(), Error> {
        let n = self.boards as usize * 64 * 32;
        let reverse = u32::from(extra.is_none());
        let skip = extra.unwrap_or(x);
        if x.len() != n || skip.len() != n || y.len() != n || w.len() != 9 * 32 * 32 {
            return Err(Error::Dimensions);
        }
        let launch = |blocks, threads| LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let op = if reverse == 0 {
            &self.forward
        } else {
            &self.reverse
        };
        // SAFETY: 8 × 128 threads map the 1,024 channel pairs to
        // disjoint filter entries. The next kernel on this stream reads
        // all 16 transform planes. Its 512 threads cover 32 channels and
        // 16 two-by-two tiles on one NCHW board. Both coordinates of a
        // float2 are inside a row starting at an even float offset. All
        // arrays begin at the base of an allocation. Only y is written.
        unsafe {
            self.stream
                .launch_builder(&self.transform)
                .arg(w)
                .arg(&mut self.weights)
                .arg(&reverse)
                .launch(launch(8, 128))
                .map_err(|_| Error::Cuda("transforming hidden filters"))?;
            self.stream
                .launch_builder(op)
                .arg(x)
                .arg(&self.weights)
                .arg(skip)
                .arg(y)
                .arg(&scale)
                .launch(launch(self.boards, 512))
        }
        .map(|_| ())
        .map_err(|_| Error::Cuda("Winograd tile convolution"))
    }
}
