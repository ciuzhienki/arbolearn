//! Fused forward and input gradient for the hidden layers of a
//! 16-channel residual network. The stem keeps the general layout.

use super::{CudaStream, Data, Error, RESIDUAL_SCALE, ResidualConfig, Source};
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(super) struct Grid(usize);

impl Grid {
    pub fn new(c: ResidualConfig, boards: usize) -> Result<Self, Error> {
        if !matches!(c.image, [8, 8, 1..=8])
            || c.width != 16
            || c.blocks == 0
            || !matches!(boards, 32 | 64 | 128)
        {
            return Err(Error::Dimensions);
        }
        Ok(Self(boards))
    }

    pub fn source(self) -> String {
        // With only 16 blocks the extra registers of a fully unrolled
        // loop cost more than the loop control.
        let unroll = if self.0 == 32 { 12 } else { 36 };
        format!(
            "#define BOARD_UNROLL {unroll}\n{}",
            include_str!("board.cu")
        )
    }
}

pub(super) struct Hidden {
    grid: Grid,
    forward: CudaFunction,
    reverse: CudaFunction,
    stream: Arc<CudaStream>,
}

impl Hidden {
    pub fn new(
        grid: Grid,
        forward: CudaFunction,
        reverse: CudaFunction,
        stream: &Arc<CudaStream>,
    ) -> Self {
        Self {
            grid,
            forward,
            reverse,
            stream: stream.clone(),
        }
    }

    pub fn forward(
        &self,
        x: &Data,
        w: &Data,
        y: &mut Data,
        source: Source<'_>,
    ) -> Result<(), Error> {
        match source {
            Source::Hidden => self.run(&self.forward, x, w, x, y, 1.),
            Source::Residual(z) => self.run(&self.forward, x, w, z, y, RESIDUAL_SCALE),
            Source::Stem | Source::Accumulate => Err(Error::Dimensions),
        }
    }

    pub fn reverse(&self, dy: &Data, w: &Data, dx: &mut Data, scale: f32) -> Result<(), Error> {
        self.run(&self.reverse, dy, w, dy, dx, scale)
    }

    fn run(
        &self,
        kernel: &CudaFunction,
        x: &Data,
        w: &Data,
        residual: &Data,
        y: &mut Data,
        scale: f32,
    ) -> Result<(), Error> {
        let elements = self.grid.0 * 64 * 16;
        if x.len() != elements
            || y.len() != elements
            || residual.len() != elements
            || w.len() != 9 * 16 * 16
        {
            return Err(Error::Dimensions);
        }
        let config = LaunchConfig {
            grid_dim: ((self.grid.0 / 2) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Each block maps exactly two NHWC boards and all four
        // warps participate in the shared initialization. The filter
        // consists of 16 × 9 × 4 aligned float4 vectors. All data buffers
        // start at the base of a device allocation and y is exclusive.
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(x)
                .arg(w)
                .arg(residual)
                .arg(y)
                .arg(&scale)
                .launch(config)
        }
        .map(|_| ())
        .map_err(|_| Error::Cuda("hidden board convolution"))
    }
}
