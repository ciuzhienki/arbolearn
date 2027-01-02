//! Reuse a validated schedule for several controlled fits. All device buffers have stable addresses for the lifetime of a captured graph.

use super::{
    ConvDescriptor, CudaResidual, CudaSlice, CudaStream, Data, Error, Layer, Mode, ResidualConfig,
    Weights,
    cache::{Plan, Source},
};
use crate::_residual::{
    RESIDUAL_SCALE, Regularization,
    square::{Order, Tables},
};
use crate::planning::{Encoded, ResidualFit, TailAverage};
use cudarc::{cudnn::sys::*, driver::CudaGraph};
use std::sync::Arc;

mod board;
mod checkpoint;
pub use checkpoint::{CudaCheckpoint, CudaFitRun};
mod convolution;
mod data;
mod filter;
mod heads;
mod kernels;
mod rows;
#[cfg(test)]
mod tests;
mod tiles;
use convolution::{Convolutions, Previous};
use data::{Inputs, Moments, allocate};
use heads::Heads;
use kernels::Kernels;

struct State {
    // Activation in the forward sweep, gated derivative in the reverse sweep.
    output: Data,
    moments: Moments,
}

impl State {
    fn new(
        stream: &Arc<CudaStream>,
        plan: &Plan,
        layer: &Layer,
        tied: bool,
    ) -> Result<Self, Error> {
        Ok(Self {
            output: allocate(stream, plan.len)?,
            moments: Moments::new(stream, layer.data.len(), tied)?,
        })
    }
}

/// Convolution settings for an independent student fit. The default uses float32 fused multiply-add and fixed backward algorithms. Reproducibility across library versions and GPU architectures is not guaranteed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaFitOptions {
    /// Use fixed reductions for the filter and input gradients. Small grids can use a tiled filter gradient in place of the cuDNN implementation. If false, let the library pick algorithms that can use atomic accumulation. The rounding order can then vary between otherwise identical fits.
    pub deterministic: bool,
    /// Permit cuDNN to use TensorFloat-32 in convolutions. The library may still select a float32 kernel. Affects neither the objective nor Adam.
    pub allow_tf32: bool,
}

impl Default for CudaFitOptions {
    fn default() -> Self {
        Self {
            deterministic: true,
            allow_tf32: false,
        }
    }
}

/// A fixed schedule for fitting independent residual networks on one CUDA device. Construct with [`crate::planning::Distillation::prepare_cuda`]. Each [`Self::fit`] uploads the requested parameters, starts fresh Adam moments and returns the loss history and final weights in [`crate::ResidualNet::from_weights`] order. Convolutions use cuDNN 9. The optimizer, activations, and masked objective require NVRTC. Use [`Self::prepare_run`] to evaluate a completed fit on its original stream before exporting it.
///
/// The optional [`Self::capture`] records one step in a CUDA graph and replays it once per mini-batch. All batch data must fit in memory at once. Use the ordinary [`crate::PolicyValue`] learner for streaming updates, other network architectures, checkpointing, or replicas.
pub struct CudaDistillation {
    // Drop the graph before its buffers, descriptors, and kernels.
    graph: Option<CudaGraph>,
    algorithm: CudaFitPlan,
    square: Option<Tables<CudaSlice<u32>>>,
    policy_decay: f32,
    model: CudaResidual,
    kernels: Kernels,
    conv: Convolutions,
    inputs: Inputs,
    features: Data,
    // One scratch grid for the derivative coming from the head or the
    // next convolution, regardless of the number of residual blocks.
    gradient: Data,
    layers: Vec<State>,
    heads: Heads,
    average: Option<CudaSlice<f64>>,
    invalid: CudaSlice<u32>,
}

/// Convolution algorithms for a fixed CUDA training schedule. Use
/// [`Distillation::prepare_cuda_plan`](crate::planning::Distillation::prepare_cuda_plan)
/// to request a specific plan. Changing plans can alter floating-point
/// rounding throughout training, including the optimizer trajectory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CudaFitPlan {
    /// Channels adjacent in memory, with explicit precision and reduction options.
    Direct(CudaFitOptions),
    /// Planar features with non-fused Winograd convolutions.
    Winograd,
    /// Winograd with a direct gradient for the stem on small 8×8 grids.
    WinogradRows,
    /// Fused 2×2 Winograd output tiles and a direct stem gradient.
    /// Requires 32 hidden channels and 32, 64 or 128 images of size 8×8.
    WinogradTiles,
    /// Fused direct float32 hidden convolutions for 16-channel 8×8 grids.
    Board,
}

impl Default for CudaFitPlan {
    fn default() -> Self {
        Self::Direct(CudaFitOptions::default())
    }
}

impl CudaFitPlan {
    fn grid(self, c: ResidualConfig, rows: usize) -> Result<Custom, Error> {
        match self {
            Self::WinogradRows => rows::Grid::new(c, rows).map(Custom::Rows),
            Self::WinogradTiles => {
                if c.width != 32 || c.blocks == 0 {
                    return Err(Error::Dimensions);
                }
                let grid = rows::Grid::new(c, rows)?;
                Ok(Custom::Tiles(grid, rows as u32))
            }
            Self::Board => board::Grid::new(c, rows).map(Custom::Board),
            Self::Direct(_) | Self::Winograd => Ok(Custom::None),
        }
    }

    pub(crate) fn for_boards(c: ResidualConfig, batches: &[Encoded]) -> Result<Self, Error> {
        let shape = data::Shape::new(c, batches)?;
        let plan = match (c.width, c.blocks) {
            (16, _) => Self::Board,
            (32, 1..) => Self::WinogradTiles,
            _ => Self::WinogradRows,
        };
        plan.grid(c, shape.rows())?;
        Ok(plan)
    }
}

// Keep the same tag and validated shapes when loading
// the shape-specific functions from the training module.
enum Custom<R = rows::Grid, B = board::Grid, T = u32> {
    None,
    Rows(R),
    Board(B),
    Tiles(R, T),
}

type Compiled = Custom<rows::Gradient, board::Hidden, tiles::Hidden>;

impl CudaDistillation {
    /// The concrete algorithm used for every fit on this schedule.
    pub fn plan(&self) -> CudaFitPlan {
        self.algorithm
    }

    pub(crate) fn build(
        c: ResidualConfig,
        batches: &[Encoded],
        rates: &[f32],
        ordinal: usize,
        algorithm: CudaFitPlan,
        regularization: Regularization,
    ) -> Result<Self, Error> {
        let shape = data::Shape::new(c, batches)?;
        let rows = shape.rows();
        let grid = algorithm.grid(c, rows)?;
        regularization.check(batches.len(), rates)?;
        let (mode, options) = match algorithm {
            CudaFitPlan::Direct(o) => (Mode::Training, o),
            CudaFitPlan::Board => (Mode::Training, CudaFitOptions::default()),
            CudaFitPlan::Winograd | CudaFitPlan::WinogradRows | CudaFitPlan::WinogradTiles => {
                (Mode::Winograd, CudaFitOptions::default())
            }
        };
        let mut model = CudaResidual::load(c, &super::buffer(1, c.parameters()?)?, ordinal, mode)?;
        if options.allow_tf32 {
            model
                .conv
                .set_math_type(cudnnMathType_t::CUDNN_DEFAULT_MATH)
                .map_err(|_| Error::Cuda("enabling default convolution math"))?;
        }
        let inputs = Inputs::new(&model, batches, rates, shape)?;
        let (kernels, custom) = Kernels::compile(&model.stream, grid)?;
        let conv = Convolutions::new(&model, rows, options, custom)?;
        let p = &conv.plan;
        let s = &model.stream;

        let features = allocate(s, p.in_len)?;
        let order = if mode == Mode::Winograd {
            Order::Planes
        } else {
            Order::Adjacent
        };
        let square = regularization
            .square
            .map(|t| {
                t.tables(order, |table| {
                    s.clone_htod(table.offsets())
                        .map_err(|_| Error::Cuda("uploading square permutations"))
                })
            })
            .transpose()?;
        let tied = square.is_some();
        let heads = Heads::new(&model, p, tied)?;
        let invalid = s
            .alloc_zeros(1)
            .map_err(|_| Error::Cuda("allocating validation flag"))?;
        let gradient = allocate(s, p.len)?;
        let layers = std::iter::once(&model.weights.stem)
            .chain(model.weights.blocks.iter().flat_map(|(a, b)| [a, b]))
            .map(|k| State::new(s, p, k, tied))
            .collect::<Result<Vec<_>, _>>()?;
        s.synchronize()
            .map_err(|_| Error::Cuda("preparing the schedule"))?;
        Ok(Self {
            graph: None,
            algorithm,
            square,
            policy_decay: regularization.policy_decay,
            model,
            kernels,
            conv,
            inputs,
            features,
            gradient,
            layers,
            heads,
            average: None,
            invalid,
        })
    }

    /// Whether the filter gradients use a fixed sum over pixels followed by a fixed sum over rows in the batch. All other shapes use cuDNN. Record the choice alongside [the math settings](CudaFitOptions) when comparing two runs.
    #[must_use]
    pub fn uses_tiled_gradients(&self) -> bool {
        self.conv.uses_tiles()
    }

    fn reset(&mut self) -> Result<(), Error> {
        let stream = &self.model.stream;
        stream
            .context()
            .bind_to_thread()
            .map_err(|_| Error::Cuda("binding device"))?;
        stream
            .memset_zeros(&mut self.inputs.step)
            .map_err(|_| Error::Cuda("resetting batch index"))?;
        self.heads.moments.clear(stream)?;
        for state in &mut self.layers {
            state.moments.clear(stream)?;
        }
        Ok(())
    }

    fn step(&mut self) -> Result<(), Error> {
        let s = &self.model.stream;
        self.kernels.load(s, &self.inputs, &mut self.features)?;
        let filters = std::iter::once(&self.model.weights.stem)
            .chain(self.model.weights.blocks.iter().flat_map(|(a, b)| [a, b]));
        for (i, filter) in filters.enumerate() {
            let (before, rest) = self.layers.split_at_mut(i);
            let layer = rest.first_mut().ok_or(Error::Dimensions)?;
            let x = before.last().map_or(&self.features, |v| &v.output);
            let source = if i == 0 {
                Source::Stem
            } else if i.is_multiple_of(2) {
                Source::Residual(&before.get(i - 2).ok_or(Error::Dimensions)?.output)
            } else {
                Source::Hidden
            };
            self.conv.forward(
                &self.model,
                &self.kernels,
                filter,
                x,
                &mut layer.output,
                source,
            )?;
        }
        let last = self.layers.last().ok_or(Error::Dimensions)?;
        self.heads.backward(
            &self.model,
            &last.output,
            &mut self.gradient,
            &mut self.inputs,
            &self.kernels,
        )?;
        let weights = Weights::edit(&mut self.model.weights)?;
        self.kernels.update(
            s,
            &self.inputs,
            &mut weights.head,
            &mut self.heads.moments,
            self.square.as_ref().map(|table| &table.heads),
            self.policy_decay,
        )?;

        for i in (0..self.layers.len()).rev() {
            let (before, rest) = self.layers.split_at_mut(i);
            let (layer, after) = rest.split_first_mut().ok_or(Error::Dimensions)?;
            // Every later convolution has finished reading this activation.
            // For y = ReLU(x + s * B(ReLU(A(x)))), the derivative stored for y also contributes to x through the identity path.
            let skip = if i.is_multiple_of(2) {
                after.get(1).map(|s| &s.output)
            } else {
                None
            };
            self.kernels
                .gate(s, &mut layer.output, &self.gradient, skip)?;
            let (filter, previous, scale) = if i == 0 {
                (&mut weights.stem, Previous::Features(&self.features), 1.)
            } else {
                let pair = weights
                    .blocks
                    .get_mut((i - 1) / 2)
                    .ok_or(Error::Dimensions)?;
                let x = &before.last().ok_or(Error::Dimensions)?.output;
                let previous = Previous::Layer {
                    x,
                    dx: &mut self.gradient,
                };
                if i.is_multiple_of(2) {
                    (&mut pair.1, previous, RESIDUAL_SCALE)
                } else {
                    (&mut pair.0, previous, 1.)
                }
            };
            self.conv
                .backward(&self.model.conv, filter, layer, previous, scale)?;
            self.kernels.update(
                s,
                &self.inputs,
                &mut filter.data,
                &mut layer.moments,
                self.square
                    .as_ref()
                    .map(|table| table.filter(i))
                    .transpose()?,
                0.,
            )?;
        }
        self.kernels.advance(s, &mut self.inputs)
    }

    /// Warm up and record one complete training step. Subsequent fits retain the graph. No captured state is visible to the caller.
    ///
    /// # Errors
    ///
    /// Reports CUDA library, launch, or capture failures.
    pub fn capture(&mut self) -> Result<(), Error> {
        if self.graph.is_some() {
            return Ok(());
        }
        self.reset()?;
        self.step()?;
        self.reset()?;
        let s = self.model.stream.clone();
        s.synchronize()
            .map_err(|_| Error::Cuda("warming up training"))?;
        self.graph = Some(super::graph::capture(&s, || self.step())?);
        Ok(())
    }

    /// Run one fit. Repeated calls reset the parameters, moments, and the batch index. No partially fitted weights escape on failure.
    ///
    /// # Errors
    ///
    /// Rejects invalid starting parameters, non-finite losses or weights and CUDA failures.
    pub fn fit(&mut self, weights: &[f32]) -> Result<ResidualFit, Error> {
        self.fit_averaged(weights, TailAverage::default())
    }

    /// Run [`Self::fit`] with a mean of selected post-update weights for
    /// evaluation. Training follows the original Adam trajectory, including
    /// when using a captured graph. Two or more samples allocate one
    /// reusable double-precision accumulator on the GPU. Only the final
    /// mean is downloaded. The next call resets all training parameters.
    ///
    /// # Errors
    ///
    /// As for [`Self::fit`]. Also rejects a window longer than the schedule.
    pub fn fit_averaged(
        &mut self,
        weights: &[f32],
        plan: TailAverage,
    ) -> Result<ResidualFit, Error> {
        let result = self.initialize(weights, plan).and_then(|()| {
            let losses = self.update_all(plan)?;
            let weights = data::export(&self.model)?;
            Ok(ResidualFit { weights, losses })
        });
        self.finish(result)
    }

    fn finish<T>(&self, result: Result<T, Error>) -> Result<T, Error> {
        // Retire every pending launch, including a failed graph replay,
        // before a caller can release or repurpose its buffers.
        self.model
            .stream
            .synchronize()
            .map_err(|_| Error::Cuda("synchronizing a fit"))?;
        result
    }

    fn initialize(&mut self, weights: &[f32], plan: TailAverage) -> Result<(), Error> {
        self.model.config.check(weights)?;
        let count = plan.steps(self.inputs.steps as usize)?.len();
        if count > 1 && self.average.is_none() {
            self.average = Some(
                self.model
                    .stream
                    .alloc_zeros(weights.len())
                    .map_err(|_| Error::Cuda("allocating the weight accumulator"))?,
            );
        }
        self.reset()?;
        data::upload(&mut self.model, weights)?;
        if let Some(t) = &self.square {
            let s = &self.model.stream;
            let weights = Weights::edit(&mut self.model.weights)?;
            let filters = std::iter::once(&mut weights.stem)
                .chain(weights.blocks.iter_mut().flat_map(|(a, b)| [a, b]));
            for (i, layer) in filters.enumerate() {
                self.kernels.replicate(s, &mut layer.data, t.filter(i)?)?;
            }
            self.kernels.replicate(s, &mut weights.head, &t.heads)?;
        }
        Ok(())
    }

    fn update_all(&mut self, plan: TailAverage) -> Result<Vec<f32>, Error> {
        let steps = self.inputs.steps as usize;
        let mut samples = plan.steps(steps)?.peekable();
        let count = samples.len();
        for step in 1..=steps {
            if let Some(graph) = &self.graph {
                graph
                    .launch()
                    .map_err(|_| Error::Cuda("replaying the training graph"))?;
            } else {
                self.step()?;
            }
            if count > 1 && samples.peek() == Some(&step) {
                let first = samples.len() == count;
                samples.next();
                // The number of samples is bounded by the u32 step count.
                let divisor = if step == steps { count as u32 } else { 0 };
                self.kernels.sample(
                    &mut self.model,
                    self.average.as_mut().ok_or(Error::Dimensions)?,
                    first,
                    divisor,
                )?;
            }
        }
        self.inputs.read(&self.model.stream)
    }
}
