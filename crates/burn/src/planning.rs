//! Train a policy and a value together on search results.
//!
//! Output columns start with action logits followed by one value per player in the fixed coordinates of [`arbolearn::utility::Utility`]. For two-player zero-sum games `PolicyValue::for_mover` also accepts one value relative to the current player. Train directly on [`Target`] rows or enable `search` for game-specific encoders, sparse targets and a frozen evaluator for `arbolearn::rl::planning::Planner`.

use crate::_inference::Inference;
use crate::_network::{check_rate, check_width};
use crate::{Device, Error, Network};
use arbolearn::rl::training::Learner;
use burn::optim::ModuleOptimizer;

mod _batch;
#[cfg(feature = "profile-rolling")]
#[doc(hidden)]
pub use _batch::student as profile;
mod _prepared;
#[cfg(feature = "resident")]
mod _resident;
pub use _prepared::PreparedBatch;
#[cfg(feature = "resident")]
pub use _resident::CudaPositions;
#[cfg(feature = "search")]
mod _game;
#[cfg(feature = "search")]
pub use _game::{Encoding, PolicySample, ValueSample};
mod _indexed;
mod _mixed;
pub(crate) use _indexed::append_policy;
pub use _indexed::{Estimate, Position, Target};
#[cfg(feature = "search")]
mod _prediction;
#[cfg(feature = "search")]
#[cfg(test)]
mod _tests;
#[cfg(all(
    test,
    feature = "profile-rolling",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
mod window;
pub(crate) use _batch::Encoded;
#[cfg(all(test, feature = "cpu-fast"))]
pub(crate) use _batch::RootValues;
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
mod _average;
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
pub use _average::TailAverage;
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
mod _distillation;
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
pub use _distillation::{Distillation, ResidualFit};

// Some teachers and datasets supply probabilities rounded to single precision.
pub(crate) const POLICY_TOLERANCE: f64 = 1e-6;

/// A snapshot for batched inference. Use [`Self::predict_indexed`] for fixed slots. With `search` enabled, an encoded snapshot also implements the game evaluator.
#[derive(Clone, Debug)]
pub struct Prediction<M, C> {
    head: Inference<M>,
    encoding: C,
    actions: usize,
    #[cfg(feature = "search")]
    mover: bool,
    #[cfg(feature = "search")]
    error: Option<Error>,
}

impl<M, C> Prediction<M, C> {
    /// The encoder used when freezing this model, or `()` for indexed inputs.
    pub fn encoding(&self) -> &C {
        &self.encoding
    }

    /// Run inference with a fixed number of rows per forward pass. Split larger requests in order and repeat valid rows to fill the last batch. Ignore those extra outputs. Empty requests and terminal states still skip inference.
    ///
    /// This can reuse device buffers and compiled kernels when searches finish at different times. It requires independent rows. Padding can cost more than changing shapes on small requests. The default uses one pass with the exact number of live rows.
    ///
    /// # Errors
    ///
    /// Rejects zero rows or a batch whose input or output element count exceeds `i32::MAX`. An already recorded graph keeps its original row count.
    pub fn with_batch_size(mut self, rows: usize) -> Result<Self, Error> {
        self.head.set_batch_size(rows)?;
        Ok(self)
    }

    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    fn with_head<N>(self, head: Inference<N>) -> Prediction<N, C> {
        Prediction {
            head,
            encoding: self.encoding,
            actions: self.actions,
            #[cfg(feature = "search")]
            mover: self.mover,
            #[cfg(feature = "search")]
            error: None,
        }
    }
}

#[cfg(feature = "cuda-graph")]
impl<M: crate::_capture::Snapshot, C> crate::PrepareCudaGraph for Prediction<M, C> {
    type Prepared = Prediction<crate::Captured<M>, C>;

    fn prepare_cuda_graph(self, ordinal: usize, rows: usize) -> Result<Self::Prepared, Error> {
        let head = self.head.capture(ordinal, rows)?;
        Ok(self.with_head(head))
    }
}

impl<C> Prediction<crate::ResidualNet, C> {
    /// Replace the tensor model with frozen Winograd filters for CPU inference. Both indexed and game predictions keep their masks and value conventions. Clones share the filters.
    ///
    /// # Errors
    ///
    /// Fails if the device weights cannot be read or packed.
    #[cfg(feature = "cpu-fast")]
    pub fn prepare_cpu(self) -> Result<Prediction<std::sync::Arc<crate::CpuResidual>, C>, Error> {
        let packed = std::sync::Arc::new(self.head.model.prepare_cpu()?);
        let head = self.head.prepared(packed, |m, x, _| m.predict(&x));
        Ok(self.with_head(head))
    }

    /// Search with a newly fitted CUDA checkpoint using this snapshot's
    /// encoder, legal slots, value coordinates and padding. The weights
    /// stay on the training device. Drop all such predictions before
    /// preparing another run with the same trainer.
    ///
    /// # Errors
    ///
    /// Rejects mismatched architectures, including different channel
    /// layouts with the same flattened size.
    #[cfg(feature = "cuda-fast")]
    pub fn with_cuda_checkpoint<'a>(
        self,
        checkpoint: &'a crate::CudaCheckpoint<'_>,
    ) -> Result<Prediction<&'a crate::CudaResidual, C>, Error> {
        if self.head.model.config() != checkpoint.config() {
            return Err(Error::Dimensions);
        }
        let head = self
            .head
            .prepared(checkpoint.model(), |m, x, _| m.predict(&x));
        Ok(self.with_head(head))
    }

    /// Freeze the weights on CUDA device `ordinal` for cuDNN and cuBLAS inference. Clones share the handles and work buffers on one thread.
    ///
    /// # Errors
    ///
    /// Fails if the weights, device, or required libraries are unavailable.
    #[cfg(feature = "cuda-fast")]
    pub fn prepare_cuda(
        self,
        ordinal: usize,
    ) -> Result<Prediction<std::rc::Rc<crate::CudaResidual>, C>, Error> {
        let packed = std::rc::Rc::new(self.head.model.prepare_cuda(ordinal)?);
        let head = self.head.prepared(packed, |m, x, _| m.predict(&x));
        Ok(self.with_head(head))
    }
}

/// One policy loss and one value loss per position. Learning uses their sum averaged over rows. Inference snapshots are independent of subsequent updates.
pub struct PolicyValue<M, C = ()> {
    network: M,
    encoding: C,
    device: Device,
    actions: usize,
    rate: f64,
    optimizer: ModuleOptimizer,
    mover: bool,
    devices: crate::_parallel::Devices,
}

impl<M: Network, C> PolicyValue<M, C> {
    fn build(
        network: M,
        encoding: C,
        players: usize,
        device: &Device,
        learning_rate: f64,
    ) -> Result<Self, Error> {
        if network
            .value_outputs()
            .is_some_and(|width| width != players)
        {
            return Err(Error::Dimensions);
        }
        let actions = network
            .outputs()
            .checked_sub(players)
            .ok_or(Error::Dimensions)?;
        for n in [network.inputs(), network.outputs(), actions, players] {
            check_width(n)?;
        }
        check_rate(learning_rate)?;
        let device = device.clone().without_autodiff();
        Ok(Self {
            devices: crate::_parallel::Devices::new(&device),
            network: crate::_network::train(network, &device)?,
            encoding,
            device,
            actions,
            rate: learning_rate,
            optimizer: crate::_adam::optimizer(),
            mover: false,
        })
    }

    /// Distribute each optimizer step across the primary and these additional devices.
    /// An empty slice disables replicas. See the [crate documentation](crate) for model assumptions.
    pub fn set_replicas(&mut self, devices: &[Device]) {
        self.devices.set_replicas(devices);
    }

    /// Return the current trainable network.
    pub fn model(&self) -> &M {
        &self.network
    }

    /// Freeze a copy of the weights and encoding for search or evaluation.
    pub fn evaluator(&self) -> Prediction<M, C>
    where
        C: Clone,
    {
        Prediction {
            head: Inference::new(&self.network, &self.device),
            encoding: self.encoding.clone(),
            actions: self.actions,
            #[cfg(feature = "search")]
            mover: self.mover,
            #[cfg(feature = "search")]
            error: None,
        }
    }
}

impl<M: Network, C> PolicyValue<M, C> {
    fn spec(&self) -> crate::_checkpoint::Spec {
        crate::_checkpoint::Spec::new(
            if self.mover {
                crate::_checkpoint::Kind::PolicyValueMover
            } else {
                crate::_checkpoint::Kind::PolicyValue
            },
            self.model(),
            &[("actions", self.actions.into()), ("rate", self.rate.into())],
        )
    }

    /// Save the state needed for the next update, including Adam moments.
    ///
    /// # Errors
    ///
    /// Reports any failure while encoding a Burn record.
    pub fn checkpoint(&self) -> Result<crate::Checkpoint, crate::RecordError> {
        crate::Checkpoint::capture(self.spec(), self.model(), &self.optimizer, None, 0)
    }

    /// Resume from a compatible learner checkpoint.
    ///
    /// # Errors
    ///
    /// On a configuration or record mismatch the learner stays unchanged.
    pub fn restore(&mut self, checkpoint: &crate::Checkpoint) -> Result<(), crate::RecordError> {
        let restored = checkpoint.restore(self.spec(), self.model())?;

        self.network = restored.model;
        self.optimizer = restored.optimizer;
        Ok(())
    }
}
