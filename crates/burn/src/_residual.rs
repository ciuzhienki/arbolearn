//! Spatial policy and value heads for a fixed grid of features.

#[cfg(feature = "cube-linear")]
use crate::_network::rectifier::relu;
use crate::_network::{all_finite, check_width, dense, heads, read};
use crate::{Device, Error, Network};
use arbolearn::rng::Rng;
use burn::module::{Module, Param};
use burn::nn::{Linear, PaddingConfig2d, conv::Conv2d};
#[cfg(not(feature = "cube-linear"))]
use burn::tensor::activation::relu;
use burn::tensor::{Tensor, TensorData};

// Part of the model definition, including the derivative of each block.
const RESIDUAL_SCALE: f32 = 0.5;

/// The input and output dimensions for [`ResidualNet`]. The player coordinates of [`crate::PolicyValue`] use one value each.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidualConfig {
    /// Rows, columns and channels, with channels adjacent in a flattened observation.
    pub image: [usize; 3],
    /// Number of feature maps in the stem and each hidden layer.
    pub width: usize,
    /// Pairs of same-size convolutions. Zero retains just the stem and heads.
    pub blocks: usize,
    /// Number of unmasked policy logits. The learner applies the legal mask.
    pub actions: usize,
    /// Number of outputs bounded to the interval `[-1, 1]`.
    pub values: usize,
}

mod grid;
mod local;
pub use local::{PolicyLocality, ValueSymmetry};

impl ResidualConfig {
    fn check(self, weights: &[f32]) -> Result<(), Error> {
        if weights.len() != self.parameters()? {
            return Err(Error::Dimensions);
        }
        if !all_finite(weights) {
            return Err(Error::Output);
        }
        Ok(())
    }

    /// Number of coefficients in the flat representation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Dimensions`] for empty inputs or heads and layers that exceed the size limit.
    pub fn parameters(self) -> Result<usize, Error> {
        let [rows, cols, channels] = self.image;
        for n in [rows, cols, channels, self.width, self.actions, self.values] {
            check_width(n)?;
        }
        if self.blocks > i32::MAX as usize {
            return Err(Error::Dimensions);
        }
        let pixels = rows as u128 * cols as u128;
        let width = self.width as u128;
        let outputs = self.actions as u128 + self.values as u128;
        let count = 9 * width * (channels as u128 + 2 * self.blocks as u128 * width)
            + pixels * width * outputs;
        if pixels * channels as u128 > i32::MAX as u128
            || count > i32::MAX as u128
            || count > isize::MAX as u128 / 4
        {
            return Err(Error::Dimensions);
        }
        Ok(count as usize)
    }
}

#[derive(Module, Debug)]
struct Block {
    first: Conv2d,
    second: Conv2d,
}

/// A grid encoder with independent policy and value heads. Every 3 by 3 convolution has stride one, one cell of zero padding, and no bias. Blocks add half of the residual to the skip connection before applying ReLU. There are no running statistics. The final tanh applies only to the value head.
#[derive(Module, Debug)]
pub struct ResidualNet {
    #[module(skip)]
    config: ResidualConfig,
    #[module(skip)]
    reduce: bool,
    stem: Conv2d,
    blocks: Vec<Block>,
    policy: Linear,
    value: Linear,
}

impl ResidualNet {
    /// Initialize with a local random stream. Convolution weights have variance `2 / fan_in` and output weights have variance `1 / fan_in`.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions and parameter buffers too large to allocate.
    pub fn new(config: ResidualConfig, device: &Device, seed: u64) -> Result<Self, Error> {
        let count = config.parameters()?;
        let [rows, cols, input] = config.image;
        let h = config.width;
        let mut rng = Rng::new(seed);
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|_| Error::Dimensions)?;
        let mut fill = |n: usize, variance: f64| {
            let scale = variance.sqrt();
            let samples = std::iter::repeat_with(|| rng.normal_pair())
                .flatten()
                .take(n);
            data.extend(samples.map(|x| (x * scale) as f32));
        };
        fill(9 * h * input, 2. / (9 * input) as f64);
        if config.blocks > 0 {
            fill(18 * config.blocks * h * h, 2. / (9 * h) as f64);
        }
        let hidden = rows * cols * h;
        fill(
            hidden * (config.actions + config.values),
            1. / hidden as f64,
        );
        Self::from_weights(config, &data, device)
    }

    /// Import consecutive convolution kernels `[out, in, 3, 3]` in forward order, followed by policy and value matrices `[rows * columns * width, outputs]`. A feature row is flattened in row, column, channel order.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, wrong lengths and non-finite coefficients.
    pub fn from_weights(
        config: ResidualConfig,
        weights: &[f32],
        device: &Device,
    ) -> Result<Self, Error> {
        config.check(weights)?;
        let [rows, cols, input] = config.image;
        let h = config.width;
        let mut tail = weights;
        let mut take = |n| {
            let (slice, rest) = tail.split_at(n);
            tail = rest;
            slice.to_vec()
        };
        let mut conv = |channels| {
            let data = TensorData::new(take(9 * h * channels), [h, channels, 3, 3]);
            Conv2d {
                weight: Param::from_tensor(Tensor::from_data(data, device)),
                bias: None,
                stride: [1, 1],
                kernel_size: [3, 3],
                dilation: [1, 1],
                groups: 1,
                padding: PaddingConfig2d::Same,
            }
        };
        let stem = conv(input);
        let blocks = (0..config.blocks)
            .map(|_| Block {
                first: conv(h),
                second: conv(h),
            })
            .collect();
        let mut head = |outputs| {
            let inputs = rows * cols * h;
            let data = TensorData::new(take(inputs * outputs), [inputs, outputs]);
            Linear {
                weight: Param::from_tensor(Tensor::from_data(data, device)),
                bias: None,
            }
        };
        Ok(Self {
            config,
            reduce: false,
            stem,
            blocks,
            policy: head(config.actions),
            value: head(config.values),
        })
    }

    /// Evaluate both heads by pairwise products and explicit sums. This avoids reduced-precision matrix multiplication in those two layers on accelerators. It costs extra temporary memory and can be slower. Convolution kernels are unchanged.
    #[must_use]
    pub fn with_reduction_heads(mut self) -> Self {
        self.reduce = true;
        self
    }

    /// Get the layer dimensions before flattening.
    #[must_use]
    pub fn config(&self) -> ResidualConfig {
        self.config
    }

    /// Copy the parameters in [`Self::from_weights`] order. To continue training save the learner checkpoint.
    ///
    /// # Errors
    ///
    /// Reports unreadable tensors or non-finite coefficients.
    pub fn export(&self) -> Result<Vec<f32>, Error> {
        let model = self.valid();
        let mut result = read(model.stem.weight.val())?;
        for block in model.blocks {
            result.extend(read(block.first.weight.val())?);
            result.extend(read(block.second.weight.val())?);
        }
        result.extend(read(model.policy.weight.val())?);
        result.extend(read(model.value.weight.val())?);
        Ok(result)
    }
}

#[cfg(feature = "cuda-graph")]
impl crate::_capture::Snapshot for ResidualNet {
    const INDEPENDENT_ROWS: bool = true;

    fn snapshot(&self, device: &Device) -> Result<Self, Error> {
        let mut model = Self::from_weights(self.config, &self.export()?, device)?;
        model.reduce = self.reduce;
        Ok(model)
    }
}

fn spatial(layer: &Conv2d, input: Tensor<4>) -> Tensor<4> {
    // The encoder always builds biasless convolutions with same padding.
    #[cfg(feature = "cube-dnn")]
    if let Some(y) = crate::_cube::convolution::try_same(&input, &layer.weight.val()) {
        return y;
    }
    layer.forward(input)
}

impl Network for ResidualNet {
    fn inputs(&self) -> usize {
        self.config.image.iter().product()
    }

    fn outputs(&self) -> usize {
        self.config.actions + self.config.values
    }

    fn value_outputs(&self) -> Option<usize> {
        Some(self.config.values)
    }

    fn layout(&self) -> Vec<usize> {
        let c = self.config;
        let [rows, cols, input] = c.image;
        let mut layout = vec![rows, cols, input, c.width, c.blocks, c.actions, c.values];
        if self.reduce {
            layout.push(1);
        }
        layout
    }

    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let features = self.features(input);
        let (policy, value) = self.project(features.clone(), features);
        Tensor::cat(vec![policy, value], 1)
    }

    fn forward_heads(
        &self,
        input: Tensor<2>,
        policy: [usize; 2],
        value: [usize; 2],
    ) -> Result<(Tensor<2>, Tensor<2>), Error> {
        // Learners may assign a different column split to a generic network.
        if policy[1] != self.config.actions || value[1] != self.config.values {
            return heads::joined(self, input, policy, value);
        }
        let rows = heads::Rows::check(self, &input, policy, value)?;
        let (p, v) = rows.select(self.features(input));
        Ok(self.project(p, v))
    }
}

impl ResidualNet {
    fn features(&self, input: Tensor<2>) -> Tensor<2> {
        let [n, _] = input.dims();
        let [rows, cols, channels] = self.config.image;
        let grid = input
            .reshape([n, rows, cols, channels])
            .permute([0, 3, 1, 2]);
        let mut x = relu(spatial(&self.stem, grid));
        for block in &self.blocks {
            let hidden = relu(spatial(&block.first, x.clone()));
            x = relu(x + spatial(&block.second, hidden) * RESIDUAL_SCALE);
        }
        x.permute([0, 2, 3, 1])
            .reshape([n, rows * cols * self.config.width])
    }

    fn project(&self, policy: Tensor<2>, value: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let logits = dense::linear(&self.policy, policy, self.reduce);
        let values = dense::linear(&self.value, value, self.reduce).tanh();
        (logits, values)
    }
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
fn buffer(n: usize, m: usize) -> Result<Vec<f32>, Error> {
    let mut v = crate::_network::row_buffer(n, m)?;
    v.resize(n * m, 0.);
    Ok(v)
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
mod head;

#[cfg(any(feature = "cuda-fast", test))]
fn cuda_training_source() -> String {
    // Packed board and tile kernels also use the scale to distinguish a skip connection from a plain convolution with unit scale.
    const { assert!(RESIDUAL_SCALE != 1.) };
    format!(
        "{}\n#define RESIDUAL_SCALE {RESIDUAL_SCALE:?}f\n{}",
        crate::_network::cuda_training_source(),
        include_str!("_residual/cuda/training/kernels.cu")
    )
}

#[cfg(feature = "cuda-fast")]
mod cuda;
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
pub(crate) mod square;
#[cfg(feature = "cuda-fast")]
pub use cuda::{
    CudaCheckpoint, CudaDistillation, CudaFitOptions, CudaFitPlan, CudaFitRun, CudaResidual,
};
#[cfg(all(feature = "cuda-fast", feature = "resident"))]
pub use cuda::{CudaPredictor, CudaResidualBatch, CudaResidualQueue};
#[cfg(feature = "cpu-fast")]
mod cpu;
#[cfg(feature = "cpu-fast")]
pub use cpu::CpuResidual;
#[cfg(feature = "cpu-fast")]
pub(crate) use cpu::fit_cpu;

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
#[derive(Default, Clone, Copy)]
pub(crate) struct Regularization {
    pub square: Option<square::Square>,
    pub policy_decay: f32,
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
impl Regularization {
    pub fn check(self, steps: usize, rates: &[f32]) -> Result<(), Error> {
        if steps != rates.len() {
            return Err(Error::Dimensions);
        }
        if rates.iter().any(|&rate| !rate.is_finite() || rate <= 0.) {
            return Err(Error::InvalidRate);
        }
        let decay = self.policy_decay;
        if !decay.is_finite() || decay < 0. || rates.iter().any(|&rate| rate * decay > 1.) {
            return Err(Error::InvalidDecay);
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests;
