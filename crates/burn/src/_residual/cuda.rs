//! Frozen inference on a single stream, using full float32 products. Inference and standard fits keep channels adjacent. Opt-in Winograd fits use contiguous channel planes.

use super::{Error, ResidualConfig, ResidualNet, buffer, head};
use cudarc::{
    cublas::CudaBlas,
    cudnn::{ActivationDescriptor, ConvDescriptor, Cudnn, FilterDescriptor, sys::*},
    driver::{CudaContext, CudaSlice, CudaStream},
};
use std::{
    borrow::Cow,
    cell::RefCell,
    rc::Rc,
    sync::{Arc, OnceLock},
};

mod cache;
use crate::_graph as graph;
mod training;
use cache::Cache;
#[cfg(feature = "resident")]
pub use cache::{CudaPredictor, CudaResidualBatch, CudaResidualQueue};
pub use training::{CudaCheckpoint, CudaDistillation, CudaFitOptions, CudaFitPlan, CudaFitRun};
type Data = CudaSlice<f32>;

fn libraries() -> Result<(), Error> {
    static PRESENT: OnceLock<bool> = OnceLock::new();
    // SAFETY: Load the standard CUDA libraries from the process loader's trusted search path. No arguments or pointers are passed to the version query. The descriptor API below targets cuDNN 9.
    let found = PRESENT.get_or_init(|| unsafe {
        cudarc::driver::sys::is_culib_present()
            && cudarc::cublas::sys::is_culib_present()
            && is_culib_present()
            && (90_000..100_000).contains(&cudnnGetVersion())
    });
    if *found {
        Ok(())
    } else {
        Err(Error::Cuda("loading CUDA, cuBLAS and cuDNN 9"))
    }
}

fn pack_kernel(kernel: &[f32], input: usize) -> Result<Vec<f32>, Error> {
    // Convert [output, input, y, x] to [output, y, x, input]. Dimensions in the descriptor stay in logical NCHW order.
    let mut packed = buffer(kernel.len(), 1)?;
    for (out, source) in packed
        .chunks_exact_mut(input * 9)
        .zip(kernel.chunks_exact(input * 9))
    {
        for (pixel, row) in out.chunks_exact_mut(input).enumerate() {
            for (v, &weight) in row.iter_mut().zip(source.iter().skip(pixel).step_by(9)) {
                *v = weight;
            }
        }
    }
    Ok(packed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Inference,
    Training,
    Winograd,
}

impl Mode {
    fn format(self) -> cudnnTensorFormat_t {
        match self {
            Self::Winograd => cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
            _ => cudnnTensorFormat_t::CUDNN_TENSOR_NHWC,
        }
    }

    fn append_inputs(self, c: ResidualConfig, batch: &[f32], out: &mut Vec<f32>) {
        if self == Self::Winograd {
            let channels = c.image[2];
            for board in batch.chunks_exact(c.image.iter().product()) {
                for channel in 0..channels {
                    out.extend(board.iter().skip(channel).step_by(channels).copied());
                }
            }
        } else {
            out.extend_from_slice(batch);
        }
    }

    fn kernel(self, kernel: &[f32], input: usize) -> Result<Cow<'_, [f32]>, Error> {
        if self == Self::Winograd {
            Ok(Cow::Borrowed(kernel))
        } else {
            pack_kernel(kernel, input).map(Cow::Owned)
        }
    }

    fn head(self, c: ResidualConfig, tail: &[f32]) -> Result<Vec<f32>, Error> {
        head::pack(c, tail, self == Self::Winograd)
    }
}

struct Layer {
    desc: FilterDescriptor<f32>,
    data: Data,
}

// A graph normally borrows these tensors. Only a failed stream barrier
// followed by a failed device barrier retains an extra owner. In that
// case even a training checkpoint must never overwrite the tensors.
struct Weights {
    stem: Layer,
    blocks: Vec<(Layer, Layer)>,
    head: Data,
}

impl Weights {
    fn edit(owner: &mut Rc<Self>) -> Result<&mut Self, Error> {
        Rc::get_mut(owner).ok_or(Error::Cuda("unconfirmed inference completion"))
    }
}

/// A frozen snapshot on one CUDA device. This optional implementation requires cuBLAS and cuDNN 9. Each instance owns its weights, stream, library handles, and a shared set of scratch buffers sized to the largest request. If a larger allocation fails while keeping excess capacity, it retries once at the requested size. Up to 128 exact batch shapes retain their descriptors. Use one instance per inference thread.
pub struct CudaResidual {
    mode: Mode,
    config: ResidualConfig,
    stream: Arc<CudaStream>,
    dnn: Arc<Cudnn>,
    blas: CudaBlas,
    conv: ConvDescriptor<f32>,
    relu: ActivationDescriptor<f32>,
    weights: Rc<Weights>,
    #[cfg(feature = "resident")]
    exchange: std::cell::OnceCell<(cudarc::driver::CudaFunction, cudarc::driver::CudaFunction)>,
    cache: RefCell<Cache>,
}

impl std::fmt::Debug for CudaResidual {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaResidual")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl ResidualNet {
    /// Freeze the current weights for float32 inference on the selected CUDA device.
    ///
    /// # Errors
    ///
    /// Reports unavailable weights, CUDA libraries, or device resources.
    pub fn prepare_cuda(&self, ordinal: usize) -> Result<CudaResidual, Error> {
        CudaResidual::from_weights(self.config, &self.export()?, ordinal)
    }
}

impl CudaResidual {
    /// Upload weights in [the network's export order](ResidualNet::from_weights). The device ordinal is zero based.
    ///
    /// # Errors
    ///
    /// Rejects bad dimensions or parameters and reports errors during library initialization and upload.
    pub fn from_weights(
        config: ResidualConfig,
        weights: &[f32],
        ordinal: usize,
    ) -> Result<Self, Error> {
        Self::load(config, weights, ordinal, Mode::Inference)
    }

    /// Upload a frozen model with the same channel planes and Winograd
    /// hidden convolutions with ReLU as
    /// [`crate::planning::Distillation::prepare_cuda_winograd`]. Input,
    /// parameter and output order match [`Self::from_weights`].
    /// The different transform and summation order can affect close choices.
    ///
    /// # Errors
    ///
    /// As for [`Self::from_weights`]. Prediction or batch preparation can
    /// also fail if cuDNN cannot run Winograd for the requested shape.
    pub fn from_weights_winograd(
        config: ResidualConfig,
        weights: &[f32],
        ordinal: usize,
    ) -> Result<Self, Error> {
        Self::load(config, weights, ordinal, Mode::Winograd)
    }

    fn load(
        config: ResidualConfig,
        weights: &[f32],
        ordinal: usize,
        mode: Mode,
    ) -> Result<Self, Error> {
        config.check(weights)?;
        i32::try_from(ordinal).map_err(|_| Error::Dimensions)?;
        libraries()?;
        let context = CudaContext::new(ordinal).map_err(|_| Error::Cuda("device selection"))?;
        // SAFETY: Allocation, initialization and all writes to the
        // weights use the private stream. Resident inference can replay
        // a graph elsewhere only after a synchronized warmup. Its guard
        // drains that stream before any reuse or retains every resource
        // if completion is uncertain. Pre-capture events would introduce
        // dependencies outside the graph.
        unsafe { context.disable_event_tracking() };
        let stream = context
            .new_stream()
            .map_err(|_| Error::Cuda("stream creation"))?;
        let blas =
            CudaBlas::new(stream.clone()).map_err(|_| Error::Cuda("cuBLAS initialization"))?;
        let dnn = Cudnn::new(stream.clone()).map_err(|_| Error::Cuda("cuDNN initialization"))?;
        let mut conv = dnn
            .create_conv2d::<f32>(
                [1; 2],
                [1; 2],
                [1; 2],
                cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
            )
            .map_err(|_| Error::Cuda("convolution descriptor"))?;
        conv.set_math_type(cudnnMathType_t::CUDNN_FMA_MATH)
            .map_err(|_| Error::Cuda("float32 convolution"))?;
        let relu = dnn
            .create_activation::<f32>(
                cudnnActivationMode_t::CUDNN_ACTIVATION_RELU,
                cudnnNanPropagation_t::CUDNN_PROPAGATE_NAN,
                0.,
            )
            .map_err(|_| Error::Cuda("ReLU descriptor"))?;
        let width = config.width;
        let mut tail = weights;
        let mut layer = |input: usize| -> Result<Layer, Error> {
            let (kernel, rest) = tail.split_at(9 * input * width);
            tail = rest;
            let packed = mode.kernel(kernel, input)?;
            let desc = dnn
                .create_4d_filter::<f32>(mode.format(), [width as i32, input as i32, 3, 3])
                .map_err(|_| Error::Cuda("filter descriptor"))?;
            let data = stream
                .clone_htod(packed.as_ref())
                .map_err(|_| Error::Cuda("filter upload"))?;
            Ok(Layer { desc, data })
        };
        let stem = layer(config.image[2])?;
        let mut blocks = Vec::new();
        for _ in 0..config.blocks {
            blocks.push((layer(width)?, layer(width)?));
        }
        let head = stream
            .clone_htod(&mode.head(config, tail)?)
            .map_err(|_| Error::Cuda("head upload"))?;
        Ok(Self {
            mode,
            config,
            stream,
            dnn,
            blas,
            conv,
            relu,
            weights: Rc::new(Weights { stem, blocks, head }),
            #[cfg(feature = "resident")]
            exchange: std::cell::OnceCell::new(),
            cache: RefCell::default(),
        })
    }

    /// Read complete grids in [feature order](ResidualConfig::image). Return a host vector of row-major logits and bounded values. All copies and operations finish before this call returns.
    ///
    /// # Errors
    ///
    /// Rejects incomplete or non-finite input, excessive batch sizes, device failures, and invalid output.
    pub fn predict(&self, observations: &[f32]) -> Result<Vec<f32>, Error> {
        let input = self.config.image.iter().product::<usize>();
        if !observations.len().is_multiple_of(input) || observations.iter().any(|x| !x.is_finite())
        {
            return Err(Error::Observation);
        }
        let n = observations.len() / input;
        if n == 0 {
            return Ok(Vec::new());
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|_| Error::Cuda("binding device"))?;
        let mut packed = Vec::new();
        let observations = if self.mode == Mode::Winograd {
            packed
                .try_reserve_exact(observations.len())
                .map_err(|_| Error::Dimensions)?;
            self.mode
                .append_inputs(self.config, observations, &mut packed);
            packed.as_slice()
        } else {
            observations
        };
        self.cache
            .try_borrow_mut()
            .map_err(|_| Error::Cuda("concurrent inference"))?
            .run(self, n, observations)
    }

    /// Release cached batch descriptors and device scratch storage. The uploaded weights and library handles stay available.
    pub fn clear_cache(&mut self) {
        *self.cache.get_mut() = Cache::default();
    }
}
