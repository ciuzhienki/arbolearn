//! Reuse a supervised Burn tape on a fixed layout. Only the private
//! input slots, forward/backward and gradient validation enter the graph.
//! Parameter IDs, optimizer state, model updates and labels remain live.
mod group;
mod labelled;
pub(crate) use labelled::{Labelled, Private, record};

use super::{Recording, Snapshot};
use crate::{
    _cube::{raw, refresh::Inputs},
    Device, Error,
};
use burn::{
    module::{ModuleVisitor, Param, ParamId},
    optim::{GradientsParams, ModuleOptimizer},
    tensor::Tensor,
};
use burn_cubecl::tensor::CubeTensor;

fn mask(x: &Tensor<2, burn::tensor::Bool>) -> Result<CubeTensor, Error> {
    use crate::_cube::Import;
    use burn::backend::Cuda;
    Cuda::mask(
        x.clone()
            .inner()
            .try_into_primitive::<Cuda>()
            .map_err(|_| Error::Dimensions)?,
    )
    .ok_or(Error::Dimensions)
}

pub(crate) fn matrix(x: &Tensor<2>) -> Result<CubeTensor, Error> {
    raw(&x.clone().inner()).ok_or(Error::Dimensions)
}

// Training batches keep their original tensors. Only the recorded inputs
// need eager handles, always in the same order as the private example.
pub(crate) fn policy_inputs(
    observations: &Tensor<2>,
    policy: &Tensor<2>,
    values: &Tensor<2>,
    illegal: Option<&Tensor<2, burn::tensor::Bool>>,
    root_values: Option<&Tensor<2>>,
) -> Result<Vec<CubeTensor>, Error> {
    let mut slots =
        Vec::with_capacity(3 + usize::from(illegal.is_some()) + usize::from(root_values.is_some()));
    slots.extend([matrix(observations)?, matrix(policy)?, matrix(values)?]);
    if let Some(x) = illegal {
        slots.push(mask(x)?);
    }
    if let Some(x) = root_values {
        slots.push(matrix(x)?);
    }
    Ok(slots)
}

/// Record the supervised part of one training step on an eager CUDA device.
///
/// Available for [`crate::supervised::Supervised`], [`crate::Dqn`],
/// and [`crate::PolicyValue`] with [`crate::Mlp`]
/// or [`crate::ResidualNet`]. Use fully trainable parameters without
/// reparameterizations. Enable `cuda-graph`, `cube-loss`, and `cube-adam`.
/// Prepare the recording once per layout. Call [`CudaUpdate::update`] with a
/// learner, a prepared batch, and the learning rate for that step. The
/// learner keeps its Adam state, target network, and training clock.
///
/// The example supplies only the layout. Model weights, observations,
/// masks, actions, and labels can change between calls. Q targets still
/// use the learner's current networks. A policy batch must preserve the
/// number of rows, head widths, pairing, and auxiliary loss weight.
///
/// Recording takes exclusive access to the CubeCL CUDA service. Keep the
/// runner on the same thread and CubeCL stream. Its private buffers
/// consume device memory until the runner is dropped. Keep Burn's native
/// distributed sync service off during capture and replay. Its collectives
/// also run on unrelated host backward passes. Use eager
/// updates for multiple replicas, fusion, or changing batch sizes.
///
/// ```no_run
/// use arbolearn_burn::{CudaUpdate, Dqn, Error, Mlp, PrepareCudaUpdate, dqn::PreparedBatch};
///
/// fn train(learner: &mut Dqn<Mlp>, batches: &[PreparedBatch]) -> Result<(), Error> {
///     let sample = batches.first().ok_or(Error::EmptyBatch)?;
///     let mut graph = learner.prepare_cuda_update(sample)?;
///     for batch in batches {
///         let report = graph.update(learner, batch, 0.001)?;
///         println!("loss {}", report.loss);
///     }
///     Ok(())
/// }
/// ```
pub trait PrepareCudaUpdate: Sized {
    /// Device tensors prepared by this learner.
    type Batch;
    /// The same result as an ordinary prepared update.
    type Report;

    /// Record a reusable update without training on the example.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch, device, or capture is incompatible.
    fn prepare_cuda_update(
        &self,
        example: &Self::Batch,
    ) -> Result<impl CudaUpdate<Self> + use<Self>, Error>;
}

/// A reusable training step created by [`PrepareCudaUpdate`].
pub trait CudaUpdate<L: PrepareCudaUpdate> {
    /// Take one step using the current parameters and Adam moments.
    ///
    /// # Errors
    ///
    /// Checks the stream, device, input layout, and rate before updating.
    /// Rejects active native distributed synchronization, even if it
    /// started after preparation.
    /// A failed gradient check or loss read leaves the learner unchanged.
    fn update(&mut self, learner: &mut L, batch: &L::Batch, rate: f64) -> Result<L::Report, Error>;

    /// Apply a nonempty sequence of batches and learning rates as a single
    /// transaction. Continue from the current model, Adam moments and target
    /// clock. Each update sees the result of the previous one. Reports
    /// follow input order. All batches must match the recorded layout.
    ///
    /// The built-in recordings collect the losses together on the
    /// host. Keep groups bounded. Each step needs a separate loss slot.
    /// Host-side prior projection and parameter checks at extreme learning
    /// rates can introduce additional synchronization.
    ///
    /// # Errors
    ///
    /// Rejects an empty group or a failed update. A failed group leaves
    /// the learner unchanged. The default implementation accepts only
    /// one step, so existing implementations retain their update contract.
    fn fit(
        &mut self,
        learner: &mut L,
        steps: &[(&L::Batch, f64)],
    ) -> Result<Vec<L::Report>, Error> {
        match steps {
            [] => Err(Error::EmptyBatch),
            [(batch, rate)] => Ok(vec![self.update(learner, batch, *rate)?]),
            _ => Err(Error::Cuda(
                "grouped updates unavailable for this recording",
            )),
        }
    }
}

type Backward = (Tensor<1>, GradientsParams);

#[derive(Default)]
struct Slots(Vec<(ParamId, Option<CubeTensor>)>);

impl Slots {
    fn of(model: &impl Snapshot) -> Result<Self, Error> {
        let mut slots = Slots::default();
        model.visit(&mut slots);
        if slots.0.is_empty() || slots.0.iter().any(|(_, dst)| dst.is_none()) {
            return Err(Error::Dimensions);
        }
        Ok(slots)
    }
}

impl ModuleVisitor for Slots {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.0.push((param.id, raw(&param.val().inner())));
    }
}

// Both models have the same sealed type and layout. Visit in field order.
// Each new fit gets its own parameter identifiers and optimizer state.
struct Stage<'a> {
    inputs: Inputs,
    slots: std::slice::Iter<'a, (ParamId, Option<CubeTensor>)>,
    source: &'a GradientsParams,
    target: GradientsParams,
}

impl Stage<'_> {
    fn copy<const D: usize>(&mut self, id: ParamId, value: Tensor<D>) -> Result<(), Error> {
        let (slot, Some(dst)) = self.slots.next().ok_or(Error::Dimensions)? else {
            return Err(Error::Dimensions);
        };
        self.inputs
            .push(dst, raw(&value.inner()).ok_or(Error::Dimensions)?)?;
        let grad = self.source.get::<D>(*slot).ok_or(Error::NoGradient)?;
        self.target.register(id, grad);
        Ok(())
    }
}

// Burn visits a bare parameter before entering a reparameterization.
// Even a transform with no parameters of its own can change the forward
// pass and the derivative. Reject it before any device writes.
struct Inspect<'a, 'b> {
    stage: Option<&'a mut Stage<'b>>,
    error: Option<Error>,
}

impl ModuleVisitor for Inspect<'_, '_> {
    fn enter_module(&mut self, _: &str, kind: &str) {
        if kind == "Reparameterization" {
            self.error = Some(Error::Dimensions);
        }
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.error.is_some() {
            return;
        }
        let value = param.val();
        if !value.is_require_grad() {
            self.error = Some(Error::NoGradient);
        } else if let Some(stage) = &mut self.stage {
            self.error = stage.copy(param.id, value).err();
        }
    }
}

fn inspect(model: &impl Snapshot, stage: Option<&mut Stage<'_>>) -> Result<(), Error> {
    let mut visitor = Inspect { stage, error: None };
    model.visit(&mut visitor);
    visitor.error.map_or(Ok(()), Err)
}

// Burn 0.22.1 registers each newly trainable tensor as a root. Its host
// backward pass collects unused roots. Replaying CUDA commands bypasses
// that pass while the eager optimizer keeps registering fresh parameters.
// Bound the interval in parameter tensors, independent of batch size.
// Remove this workaround when Burn reclaims roots on registration.
const ROOT_INTERVAL: usize = 256;

// Native synchronization is global for this backend. Check on entry even
// if it was disabled when the caller prepared the recording.
pub(crate) fn local_training() -> Result<(), Error> {
    if burn::backend::distributed::get_distributed_sync_client::<burn::backend::Cuda>().is_some() {
        return Err(Error::Cuda(
            "using a recorded gradient during distributed synchronization",
        ));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct PendingRoots(usize);

impl PendingRoots {
    // Count staged roots even when output validation later fails.
    fn optimize<M: Snapshot>(
        &mut self,
        model: &M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        grads: GradientsParams,
        loss: &Tensor<1>,
    ) -> Result<(M, Option<CubeTensor>), Error> {
        let count = grads.len();
        let next = optimizer.step(rate, model.clone(), grads);
        let seed = self
            .account(count, loss)?
            .map(|tensor| raw(&tensor).ok_or(Error::Output))
            .transpose()?;
        Ok((next, seed))
    }

    pub(super) fn account(
        &mut self,
        count: usize,
        loss: &Tensor<1>,
    ) -> Result<Option<Tensor<1>>, Error> {
        self.0 = self.0.saturating_add(count);
        if self.0 < ROOT_INTERVAL {
            return Ok(None);
        }
        // A backward on this backend would also enter a native collective.
        // The framework's own replica path uses no such service.
        local_training()?;
        // A fresh leaf is independent of the model and unfinished caller
        // tapes. Validate its unit seed with the other device writes.
        let leaf = loss.clone().without_autodiff().autodiff().require_grad();
        let seed = leaf
            .grad_remove(&mut leaf.backward())
            .ok_or(Error::NoGradient)?;
        self.0 = 0;
        Ok(Some(seed))
    }
}

pub(crate) struct Gradient<M> {
    roots: PendingRoots,
    run: Recording<Backward>,
    slots: Slots,
    inputs: Vec<CubeTensor>,
    model: M,
}

impl<M: Snapshot> Gradient<M> {
    /// Build the tape on a deep, private snapshot. Retain every input
    /// allocation. A replay must provide one fresh source for each slot.
    pub(crate) fn record(
        device: &Device,
        template: &M,
        inputs: impl Into<Vec<CubeTensor>>,
        objective: impl Fn(&M) -> Result<Tensor<1>, Error> + Send,
    ) -> Result<Self, Error> {
        let inputs = inputs.into();
        if inputs.is_empty() || !crate::_cube::eager_cuda(device) {
            return Err(Error::Dimensions);
        }
        local_training()?;
        inspect(template, None)?;
        let mut model = crate::_network::train(template.snapshot(device)?, device)?;
        let slots = Slots::of(&model)?;
        let snapshot = &mut model;
        let run = Recording::new(device, move || {
            let loss = objective(snapshot)?;
            crate::_adam::backward(snapshot, loss).map(|(value, gradients, _)| (value, gradients))
        })?;
        Ok(Self {
            roots: PendingRoots::default(),
            run,
            slots,
            inputs,
            model,
        })
    }

    pub(crate) fn check(&self, device: &Device) -> Result<(), Error> {
        self.run.check_stream()?;
        if *device != self.run.device {
            return Err(Error::Dimensions);
        }
        local_training()
    }

    fn prepare(
        &self,
        model: &M,
        sources: impl IntoIterator<Item = CubeTensor>,
    ) -> Result<(Inputs, GradientsParams), Error> {
        self.run.check_stream()?;
        if model.layout() != self.model.layout() {
            return Err(Error::Dimensions);
        }
        let mut inputs = Inputs::default();
        let mut sources = sources.into_iter();
        for dst in &self.inputs {
            inputs.push(dst, sources.next().ok_or(Error::Dimensions)?)?;
        }
        if sources.next().is_some() {
            return Err(Error::Dimensions);
        }
        let mut stage = Stage {
            inputs,
            slots: self.slots.0.iter(),
            source: &self.run.output.1,
            target: GradientsParams::new(),
        };
        inspect(model, Some(&mut stage))?;
        if stage.slots.next().is_some() {
            return Err(Error::Dimensions);
        }
        Ok((stage.inputs, stage.target))
    }

    /// Commit both weights and Adam state only after a successful host read.
    pub(crate) fn update(
        &mut self,
        model: &mut M,
        optimizer: &mut ModuleOptimizer,
        rate: f64,
        sources: impl IntoIterator<Item = CubeTensor>,
    ) -> Result<f32, Error> {
        let (inputs, grads) = self.prepare(model, sources)?;
        let mut staged = optimizer.clone();
        // SAFETY: Input and gradient buffers stay owned by this thread-local
        // runner. Eager Adam only reads the gradients and writes fresh outputs.
        // The loss read completes all work on the same stream before reuse.
        let (next, loss) = unsafe {
            self.run.read_with(
                |start| inputs.upload(|| start.submit()),
                |(loss, _)| {
                    let (next, seed) =
                        self.roots.optimize(model, &mut staged, rate, grads, loss)?;
                    // The fused kernel writes both moments with the parameter.
                    // Burn's fallback computes the parameter from both new
                    // moments, propagating a rejected launch in either one.
                    let parameters = Slots::of(&next)?;
                    let outputs = parameters.0.iter().filter_map(|(_, v)| v.as_ref());
                    let value = crate::_cube::refresh::finish(loss, outputs.chain(seed.iter()))?;
                    Ok((next, value))
                },
            )?
        };
        // The slot inspection above accepts only eager f32 parameters.
        if crate::_adam::parameters::needs_check(rate, false) {
            crate::_adam::parameters::validate(&next)?;
        }
        *model = next;
        *optimizer = staged;
        Ok(loss)
    }
}

#[cfg(test)]
mod constraints;
