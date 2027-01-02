//! Fit one or more targets on a shared network with Burn.
//!
//! Each row is a pair of feature and target vectors. Both can borrow their storage. Use [`Learner::update`] for fresh rows, or [`Supervised::prepare`] to keep the same inputs and labels on their training devices. Use [`Supervised::with_heads`] for a concatenation of independent targets.
//!
//! For fixed layouts on eager CUDA, `PrepareCudaGraph` records a frozen [`Predictor`] with `cuda-graph`. Also enable `cube-adam` and `cube-loss` for `PrepareCudaUpdate`. A replay reads the latest prepared batch, network, and optimizer state. Keep the objective and row count fixed.
//!
//! ```
//! use arbolearn::learning::Learner;
//! use arbolearn_burn::{Mlp, default_device, supervised::{Objective, Supervised}};
//! let device = default_device();
//! let network = Mlp::new(2, 8, 3, &device, 7)?;
//! let mut learner = Supervised::new(network, &device, Objective::CrossEntropy, 0.01)?;
//! let row = ([1., -1.], [0., 3., 1.]);
//! let loss = learner.update(&[&row])?;
//! let scores = learner.predictor().predict(&[row.0])?;
//! assert!(loss.is_finite());
//! assert_eq!(scores[0].len(), 3);
//! # Ok::<(), arbolearn_burn::Error>(())
//! ```

use crate::_checkpoint::{Kind, Spec};
use crate::_inference::Inference;
use crate::_network::{append, check_rate, check_width, forward, matrix, train};
use crate::_parallel::{Devices, Partition};
use crate::{Checkpoint, Device, Error, Network, RecordError};
use arbolearn::learning::Learner;
use burn::optim::ModuleOptimizer;
use burn::tensor::Tensor;
use heads::Heads;

mod heads;
#[cfg(all(feature = "cpu-fast", feature = "mlp-plan"))]
#[path = "../bench/supervised/plan.rs"]
mod plan;
#[cfg(all(feature = "cpu-fast", feature = "mlp-plan"))]
#[doc(hidden)]
pub use plan::CpuFit;
#[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
mod replay;
#[cfg(feature = "profile-rolling")]
#[doc(hidden)]
pub use crate::_capture::groups::sequence::Sequence;
#[cfg(test)]
mod tests;

/// How the learner interprets each network output and target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Objective {
    /// Use one logit per class and at least two classes. For a binary target with positive probability `p`, use `[1. - p, p]`. Weights must be finite and nonnegative with positive mass per row. Normalize each row independently and average its cross entropy in natural logarithms over the batch.
    CrossEntropy,
    /// Real predictions and finite targets. Average squared errors over every element of every row.
    MeanSquaredError,
}

impl Objective {
    fn append_target(self, row: &[f32], width: usize, out: &mut Vec<f32>) -> Result<(), Error> {
        if self == Self::MeanSquaredError {
            return append(row, width, out).map_err(|_| Error::ValueTarget);
        }
        if row.len() != width {
            return Err(Error::PolicyTarget);
        }
        // Sum in f64 so even a row of maximum finite f32 counts fits.
        let mut mass = 0.;
        for &weight in row {
            if weight < 0. || !weight.is_finite() {
                return Err(Error::PolicyTarget);
            }
            mass += f64::from(weight);
        }
        if mass == 0. {
            return Err(Error::PolicyTarget);
        }
        out.extend(row.iter().map(|&w| (f64::from(w) / mass) as f32));
        Ok(())
    }
}

/// A trainable network with one Adam optimizer shared across replicas.
pub struct Supervised<M: Network> {
    network: M,
    objective: Heads,
    rate: f64,
    optimizer: ModuleOptimizer,
    device: Device,
    devices: Devices,
}

#[derive(Clone)]
struct Batch {
    features: Tensor<2>,
    targets: Tensor<2>,
}

/// The active devices own validated tensors. They are independent of the original examples and model weights. See [`Supervised::prepare`].
pub struct PreparedBatch {
    data: Partition<Batch>,
    dimensions: [usize; 2],
    objective: Heads,
}

impl PreparedBatch {
    /// Number of examples across all active devices.
    pub fn rows(&self) -> usize {
        self.data.rows
    }
}

impl<M: Network> Supervised<M> {
    /// Start a fresh optimizer for the supplied network.
    ///
    /// # Errors
    ///
    /// Rejects invalid widths (including fewer than two logits for cross entropy), duplicate or non-finite model parameters, and a learning rate that is not positive and finite in f32.
    pub fn new(
        network: M,
        device: &Device,
        objective: Objective,
        rate: f64,
    ) -> Result<Self, Error> {
        let outputs = network.outputs();
        Self::with_heads(network, device, &[(outputs, objective)], rate)
    }

    /// Train several objectives on the same examples and representation.
    ///
    /// Each pair gives the width and objective of one consecutive block of output and target columns. Normalize class weights independently in each block. Sum the head losses and take a single Adam step. A regression head averages over all its columns. Two separate regression heads each contribute their own mean.
    ///
    /// For example, `[(3, CrossEntropy), (1, MeanSquaredError)]` can teach three action probabilities and a value. All columns participate on every row. Use [`crate::planning::PolicyValue`] for legal action masks.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::new`], reject an empty layout, a zero width, or widths that do not partition the model outputs exactly.
    pub fn with_heads(
        network: M,
        device: &Device,
        heads: &[(usize, Objective)],
        rate: f64,
    ) -> Result<Self, Error> {
        let objective = Heads::new(network.outputs(), heads)?;
        check_width(network.inputs())?;
        check_width(network.outputs())?;
        check_rate(rate)?;
        let device = device.clone().without_autodiff();
        Ok(Self {
            network: train(network, &device)?,
            objective,
            rate,
            optimizer: crate::_adam::optimizer(),
            devices: Devices::new(&device),
            device,
        })
    }

    /// The current trainable network.
    pub fn model(&self) -> &M {
        &self.network
    }

    /// Split rows over the primary and these extra devices. Use an empty slice for single-device updates. See the [model assumptions](crate).
    pub fn set_replicas(&mut self, devices: &[Device]) {
        self.devices.set_replicas(devices);
    }

    /// Freeze the current weights for independent inference on the primary.
    pub fn predictor(&self) -> Predictor<M> {
        Predictor(Inference::new(&self.network, &self.device))
    }

    /// Freeze one output head as a [root policy](crate::ScorePolicy). Heads and actions within each head are numbered from zero. The decision rule sees logits for classification and raw predictions for regression. Only the selected head can supply action scores. The network still computes and validates all its columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Dimensions`] when the head does not exist.
    pub fn policy<R>(&self, head: usize, rule: R) -> Result<crate::ScorePolicy<M, R>, Error> {
        let columns = self.objective.columns(self.network.outputs(), head)?;
        Ok(crate::ScorePolicy::block(
            &self.network,
            &self.device,
            columns,
            rule,
        ))
    }

    fn dimensions(&self) -> [usize; 2] {
        [self.network.inputs(), self.network.outputs()]
    }

    /// Validate and upload a nonempty batch for repeated updates. Drop the batch to release its device tensors.
    ///
    /// # Errors
    ///
    /// Rejects invalid shapes, non-finite data, and class weights that violate [`Objective::CrossEntropy`].
    pub fn prepare<S: AsRef<[f32]>, Y: AsRef<[f32]>>(
        &self,
        rows: &[&(S, Y)],
    ) -> Result<PreparedBatch, Error> {
        let [inputs, outputs] = self.dimensions();
        let data = self.devices.prepare(rows.len(), |range, device| {
            let batch = rows.get(range).ok_or(Error::Dimensions)?;
            let n = batch.len();
            check_width(
                n.checked_mul(inputs.max(outputs))
                    .ok_or(Error::Dimensions)?,
            )?;
            let mut features = Vec::with_capacity(n * inputs);
            let mut targets = Vec::with_capacity(n * outputs);
            for (x, y) in batch {
                append(x.as_ref(), inputs, &mut features)?;
                self.objective
                    .append_target(y.as_ref(), outputs, &mut targets)?;
            }
            let train = device.clone().autodiff();
            Ok(Batch {
                features: matrix(features, inputs, &train),
                targets: matrix(targets, outputs, &train),
            })
        })?;
        Ok(PreparedBatch {
            data,
            dimensions: [inputs, outputs],
            objective: self.objective.clone(),
        })
    }

    /// Take one Adam step on borrowed rows with a different learning rate. Return the mean loss before the step. The optimizer keeps its moments and the next [`Learner::update`] uses the configured default rate.
    ///
    /// To resume a schedule such as [`arbolearn::learning::cosine_decay`], save its position alongside [`Self::checkpoint`]. Advance the schedule only after a successful update.
    ///
    /// # Errors
    ///
    /// Rejects a rate that is not positive and finite in f32 before encoding the rows. The checks in [`Self::prepare`] and [`Self::update_prepared`] apply.
    pub fn update_with_rate<S: AsRef<[f32]>, Y: AsRef<[f32]>>(
        &mut self,
        rows: &[&(S, Y)],
        rate: f64,
    ) -> Result<f32, Error> {
        check_rate(rate)?;
        let batch = self.prepare(rows)?;
        self.step(&batch, rate)
    }

    /// Take one Adam step and return the mean loss before that step. Each call builds a fresh gradient history for the current weights.
    ///
    /// # Errors
    ///
    /// Rejects incompatible widths, objectives, or active device layouts. A failed loss or gradient check leaves the optimizer and weights unchanged.
    pub fn update_prepared(&mut self, batch: &PreparedBatch) -> Result<f32, Error> {
        self.update_prepared_with_rate(batch, self.rate)
    }

    /// Override the learning rate for this update with retained tensors. Keep the same Adam state and configured default as [`Self::update_with_rate`].
    ///
    /// # Errors
    ///
    /// As [`Self::update_prepared`]. The rate must be positive and finite in f32.
    pub fn update_prepared_with_rate(
        &mut self,
        batch: &PreparedBatch,
        rate: f64,
    ) -> Result<f32, Error> {
        check_rate(rate)?;
        self.compatible(batch)?;
        self.step(batch, rate)
    }

    fn compatible(&self, batch: &PreparedBatch) -> Result<(), Error> {
        if batch.dimensions != self.dimensions() || batch.objective != self.objective {
            return Err(Error::Dimensions);
        }
        batch.data.check(&self.devices)
    }

    // Each caller has just built or checked this partition on these devices.
    fn step(&mut self, batch: &PreparedBatch, rate: f64) -> Result<f32, Error> {
        let objective = &self.objective;
        batch.data.step(
            &self.devices,
            &mut self.network,
            &mut self.optimizer,
            rate,
            move |data, model| objective.loss(data, model),
        )
    }

    /// Train on a bounded group of retained batches at the default rate. Take one Adam step per batch in order and return the loss before each step. One device queues the steps and reads the losses together. Multiple devices reduce gradients after each batch.
    ///
    /// This keeps a private copy of the model and optimizer until all checks pass. As with replicas, the network must have no other mutable state.
    ///
    /// # Errors
    ///
    /// Rejects an empty group or any error of [`Self::update_prepared`]. An error leaves both model weights and optimizer state unchanged.
    pub fn fit_prepared<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a PreparedBatch>,
    ) -> Result<Vec<f32>, Error> {
        let data = batches
            .into_iter()
            .map(|batch| {
                self.compatible(batch)?;
                Ok(&batch.data)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let objective = &self.objective;
        self.devices.fit(
            &mut self.network,
            &mut self.optimizer,
            self.rate,
            &data,
            move |data, model| objective.loss(data, model),
        )
    }

    fn spec(&self) -> Spec {
        self.objective.spec(self.model(), self.rate)
    }

    /// Save the weights and Adam state for the next update.
    ///
    /// # Errors
    ///
    /// Returns any Burn record encoding error.
    pub fn checkpoint(&self) -> Result<Checkpoint, RecordError> {
        Checkpoint::capture(self.spec(), self.model(), &self.optimizer, None, 0)
    }

    /// Resume on the current devices with the same architecture, feature meanings, objective, and learning rate.
    ///
    /// # Errors
    ///
    /// A configuration or record mismatch leaves the learner unchanged.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<(), RecordError> {
        let state = checkpoint.restore(self.spec(), self.model())?;
        self.network = state.model;
        self.optimizer = state.optimizer;
        Ok(())
    }
}

impl<M: Network, S: AsRef<[f32]>, Y: AsRef<[f32]>> Learner<(S, Y)> for Supervised<M> {
    type Report = f32;
    type Error = Error;

    fn update(&mut self, rows: &[&(S, Y)]) -> Result<f32, Error> {
        self.update_with_rate(rows, self.rate)
    }
}

/// Inference snapshot independent of subsequent training or restores.
#[derive(Clone, Debug)]
pub struct Predictor<M>(Inference<M>);

#[cfg(feature = "cuda-graph")]
impl<M: crate::_capture::Snapshot> crate::PrepareCudaGraph for Predictor<M> {
    type Prepared = Predictor<crate::Captured<M>>;

    fn prepare_cuda_graph(self, ordinal: usize, rows: usize) -> Result<Self::Prepared, Error> {
        Ok(Predictor(self.0.capture(ordinal, rows)?))
    }
}

/// Dense predictions stored together in input order. Borrow the batch to iterate over one slice per row. This also supplies the borrowed outputs used by [`arbolearn::learning::evaluate_batches`].
#[derive(Debug, PartialEq)]
pub struct Predictions {
    values: Vec<f32>,
    width: usize,
}

impl Predictions {
    /// Read all outputs as one contiguous row-major slice, without padding.
    #[must_use]
    pub fn as_flattened(&self) -> &[f32] {
        &self.values
    }

    /// Read one slice per input, with all heads in their configured order.
    pub fn iter(&self) -> std::slice::ChunksExact<'_, f32> {
        self.values.chunks_exact(self.width)
    }
}

impl<'a> IntoIterator for &'a Predictions {
    type Item = &'a [f32];
    type IntoIter = std::slice::ChunksExact<'a, f32>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<M> Predictor<M> {
    /// Use a fixed number of rows per forward pass. This requires a model with independent rows. Larger requests run in order. The last block repeats valid inputs to fill the batch and discards the extra outputs. The default runs one forward pass for the entire nonempty request.
    ///
    /// # Errors
    ///
    /// Rejects zero rows, input or output blocks larger than `i32::MAX` elements, or a change to the batch size of a recorded graph.
    pub fn with_batch_size(mut self, rows: usize) -> Result<Self, Error> {
        self.0.set_batch_size(rows)?;
        Ok(self)
    }

    /// Return a contiguous batch of logits or regression outputs. Project features directly from borrowed examples with `rows.iter().map(...)`. An empty request returns no outputs and skips inference.
    ///
    /// # Errors
    ///
    /// Rejects malformed inputs, non-finite values, and inconsistent output dimensions.
    pub fn predict_batch<S: AsRef<[f32]>>(
        &self,
        rows: impl IntoIterator<Item = S, IntoIter: ExactSizeIterator>,
    ) -> Result<Predictions, Error> {
        let values = self.0.features(rows.into_iter().map(Ok))?;
        Ok(Predictions {
            values,
            width: self.0.outputs,
        })
    }

    /// Return one separately owned vector per input. Use [`Self::predict_batch`] to read the same scores without a separate allocation per row.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::predict_batch`].
    pub fn predict<S: AsRef<[f32]>>(&self, rows: &[S]) -> Result<Vec<Vec<f32>>, Error> {
        Ok(self
            .predict_batch(rows)?
            .iter()
            .map(<[f32]>::to_vec)
            .collect())
    }
}
