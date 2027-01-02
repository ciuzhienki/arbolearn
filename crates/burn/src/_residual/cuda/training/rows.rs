//! Direct gradient of a 3×3 stem on planar 8×8 inputs.

use super::{CudaStream, Data, Error, ResidualConfig};
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(super) struct Grid {
    boards: usize,
    channels: usize,
    width: usize,
    threads: u32,
}

impl Grid {
    pub fn new(c: ResidualConfig, boards: usize) -> Result<Self, Error> {
        let [8, 8, channels @ 1..=8] = c.image else {
            return Err(Error::Dimensions);
        };
        if !matches!(boards, 32 | 64 | 128) || !matches!(c.width, 16 | 32 | 64) {
            return Err(Error::Dimensions);
        }
        let width = c.width;
        let threads = match width {
            16 => 256,
            32 => 128,
            _ => 64,
        };
        Ok(Self {
            boards,
            channels,
            width,
            threads,
        })
    }

    pub fn source(self) -> String {
        format!(
            "#define ROW_THREADS {}\n#define ROW_BOARDS {}\n{}",
            self.threads,
            self.boards,
            include_str!("rows.cu")
        )
    }
}

pub(super) struct Gradient {
    grid: Grid,
    kernel: CudaFunction,
    stream: Arc<CudaStream>,
}

impl Gradient {
    pub fn new(grid: Grid, kernel: CudaFunction, stream: &Arc<CudaStream>) -> Self {
        Self {
            grid,
            kernel,
            stream: stream.clone(),
        }
    }

    pub fn run(&self, x: &Data, dy: &Data, dw: &mut Data) -> Result<(), Error> {
        let Grid {
            boards,
            width,
            channels,
            threads,
        } = self.grid;
        if x.len() != 64 * channels * boards
            || dy.len() != 64 * width * boards
            || dw.len() != 9 * width * channels
        {
            return Err(Error::Dimensions);
        }
        let config = LaunchConfig {
            grid_dim: (width as u32, channels as u32, 3),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Grid limits every index to signed 32 bits. Each aligned
        // plane has 16 float4s. A warp reads pairs of adjacent vectors
        // and never crosses a row. Boards is a multiple of threads / 16,
        // so all lanes participate in every shuffle. Each block writes
        // three disjoint entries of the checked OIHW gradient.
        unsafe {
            self.stream
                .launch_builder(&self.kernel)
                .arg(x)
                .arg(dy)
                .arg(dw)
                .launch(config)
        }
        .map_err(|_| Error::Cuda("planar stem gradient"))?;
        Ok(())
    }
}
