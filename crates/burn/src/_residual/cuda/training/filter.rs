//! Fixed-order partial filter gradients on a small grid. Reduce over pixels on each board, then over boards in a second kernel.

use super::*;
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

pub(super) struct Fixed {
    stream: Arc<CudaStream>,
    partial: Data,
    stem: CudaFunction,
    hidden: CudaFunction,
    merge: CudaFunction,
    finish: CudaFunction,
    stripes: u32,
    n: u32,
    width: u32,
    channels: u32,
    pixels: u32,
    sv: u32,
    hv: u32,
    hw: u32,
}

impl Fixed {
    pub fn new(
        model: &CudaResidual,
        n: usize,
        options: CudaFitOptions,
    ) -> Result<Option<Self>, Error> {
        let c = model.config;
        let [rows, cols, channels] = c.image;
        if model.mode == Mode::Winograd
            || !options.deterministic
            || options.allow_tf32
            || !(4..=12).contains(&rows)
            || !(4..=12).contains(&cols)
            || !(1..=8).contains(&channels)
            || !(8..=128).contains(&n)
            || !matches!(c.width, 16 | 32 | 64)
        {
            return Ok(None);
        }
        // The stem covers at most 8 input planes. Every block has at most 512 threads, and each grid contains at most 144 pixels.
        let sv = if channels.is_multiple_of(2) { 2 } else { 1 };
        let width = c.width;
        let (hv, hw) = match width {
            16 => (2, 1),
            32 => (4, 2),
            _ => (4, 4),
        };
        // At width 64 one warp can cover eight output channels. Keep the
        // eight sums per filter entry that the merge kernel would form.
        let stripes = if width == 64 { 8 } else { n };
        let stream = &model.stream;
        let source = format!(
            "#define WIDTH {width}\n#define CHANNELS {channels}\n#define BOARDS {n}\n#define ROWS {rows}\n#define COLS {cols}\n#define STRIPES {stripes}\n#define SV {sv}\n#define HV {hv}\n#define HW {hw}\n{}",
            include_str!("filter.cu")
        );
        use crate::_cuda_module::Source;
        static SOURCE: Source = Source::new("filter gradients");
        let get = SOURCE.kernels(stream, &source)?;
        let planes = if c.blocks == 0 {
            n * channels
        } else {
            (n * channels).max(stripes * width)
        };
        let partial = allocate(stream, 9 * width * planes)?;
        Ok(Some(Self {
            stream: stream.clone(),
            partial,
            stem: get("stem")?,
            hidden: get("hidden")?,
            merge: get("merge")?,
            finish: get("finish")?,
            stripes: stripes as u32,
            n: n as u32,
            width: width as u32,
            channels: channels as u32,
            pixels: (rows * cols) as u32,
            sv,
            hv,
            hw,
        }))
    }

    pub fn run(&mut self, x: &Data, dy: &Data, dw: &mut Data, scale: f32) -> Result<(), Error> {
        let w = self.width;
        let (kernel, channels, v, h, stripes) = if x.len() == dy.len() {
            (&self.hidden, w, self.hv, self.hw, self.stripes)
        } else {
            (&self.stem, self.channels, self.sv, 1, self.n)
        };
        let grouped = channels == 64;
        let outputs = if grouped { 8 } else { w };
        let len = channels * 9 * w;
        if x.len() != (self.n * self.pixels * channels) as usize
            || dy.len() != (self.n * self.pixels * w) as usize
            || dw.len() != len as usize
            || self.partial.len() < (stripes * len) as usize
        {
            return Err(Error::Dimensions);
        }
        let first = LaunchConfig {
            grid_dim: (9, stripes, w / outputs),
            block_dim: (channels / v, outputs / h, 1),
            shared_mem_bytes: 0,
        };
        let (reduce, block) = if grouped {
            (&self.finish, (256, 1, 1))
        } else {
            (&self.merge, (32, 8, 1))
        };
        let second = LaunchConfig {
            grid_dim: (len.div_ceil(block.0), 1, 1),
            block_dim: block,
            shared_mem_bytes: 0,
        };
        // SAFETY: The checked shapes match the compiled channel counts and batch size. CUDA allocations are aligned for up to four floats. The chosen pack sizes divide each channel stride. Tiles write disjoint tap, stripe and channel ranges in the checked scratch space. The second launch on this stream reduces the same rows to exactly one gradient per parameter.
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(x)
                .arg(dy)
                .arg(&mut self.partial)
                .launch(first)
                .map_err(|_| Error::Cuda("partial filter gradients"))?;
            self.stream
                .launch_builder(reduce)
                .arg(&self.partial)
                .arg(dw)
                .arg(&len)
                .arg(&scale)
                .launch(second)
                .map_err(|_| Error::Cuda("summing filter gradients"))?;
        }
        Ok(())
    }
}
