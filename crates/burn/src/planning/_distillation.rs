//! A sequence of validated, fixed search targets shared by independent student fits.

use super::{_indexed, Encoded, Error, Network, PolicyValue, Target};
use crate::{_residual::Regularization, ResidualNet};

/// A fit from a fresh optimizer, in [`ResidualNet::from_weights`] order. Losses precede the corresponding updates. No optimizer moments are exported.
#[derive(Debug)]
pub struct ResidualFit {
    pub weights: Vec<f32>,
    pub losses: Vec<f32>,
}

/// Encode search results once for fitting several students. Each call to a fitting method starts from the supplied weights and **empty** Adam moments. The original agent and its optimizer are unchanged. Use [`PolicyValue::fit_prepared`] for continuing training with the agent's current optimizer.
pub struct Distillation<'a, C> {
    agent: &'a PolicyValue<ResidualNet, C>,
    batches: Vec<Encoded>,
    rates: Vec<f32>,
    regularization: Regularization,
}

impl<C> PolicyValue<ResidualNet, C> {
    /// Start a schedule with this agent's encoder, input layout, value convention, and learning rate.
    pub fn distillation(&self) -> Distillation<'_, C> {
        Distillation {
            agent: self,
            batches: Vec::new(),
            rates: Vec::new(),
            regularization: Regularization::default(),
        }
    }
}

impl<C> Distillation<'_, C> {
    /// Append one mini-batch with dense action slots. For a mover head the caller supplies one value in the value position's mover coordinates.
    ///
    /// # Errors
    ///
    /// Applies the data checks of [`PolicyValue::prepare_indexed`].
    pub fn push_indexed(
        &mut self,
        rows: &[&Target<'_>],
        value_features: Option<&[&[f32]]>,
    ) -> Result<(), Error> {
        let agent = self.agent;
        let data = _indexed::encode(
            rows,
            value_features,
            agent.network.inputs(),
            agent.actions,
            agent.network.outputs() - agent.actions,
        )?;
        self.append(data)
    }

    /// Append a paired batch with value supervision on both groups.
    ///
    /// # Errors
    ///
    /// As [`PolicyValue::prepare_mixed_indexed`]. Leaves the schedule
    /// unchanged on error.
    pub fn push_mixed_indexed(
        &mut self,
        rows: &[&Target<'_>],
        values: &[(&[f32], &[f64])],
        root_weight: f32,
    ) -> Result<(), Error> {
        self.append(self.agent.mixed_indexed(rows, values, root_weight)?)
    }

    fn append(&mut self, batch: Encoded) -> Result<(), Error> {
        let rate = self.agent.rate as f32;
        self.regularization.check(1, &[rate])?;
        self.batches.push(batch);
        self.rates.push(rate);
        Ok(())
    }

    /// Tie the eight square orientations in subsequent packed CPU and CUDA fits.
    ///
    /// This is opt-in. The caller must ensure the observation channels are
    /// scalar fields, the first `side²` policy slots are row-major cells,
    /// and every other output is invariant. Each fit initializes as in
    /// [`crate::ResidualConfig::tie_square`] and sums the derivatives for
    /// each shared coefficient before updating a single pair of Adam moments.
    /// Exported weights also work with the ordinary inference backends.
    /// Previously prepared CUDA schedules retain their original behavior.
    ///
    /// # Errors
    ///
    /// Rejects non-square images, hidden widths not divisible by eight,
    /// or action heads with fewer slots than grid cells.
    pub fn tie_square(&mut self) -> Result<(), Error> {
        self.regularization.square = Some(crate::_residual::square::Square::new(
            self.agent.network.config(),
        )?);
        Ok(())
    }

    /// Apply decoupled weight decay to the final policy matrix.
    ///
    /// At each step subtract `rate * decay * old_weight` from the Adam
    /// result before sampling any weight average. The moments see only
    /// the loss gradient. Shared coefficients decay once. The trunk and
    /// value matrix receive no direct penalty. Setting zero (the default)
    /// restores ordinary Adam. An uploaded schedule retains its settings.
    ///
    /// # Errors
    ///
    /// Decay must be finite, nonnegative and representable in `f32`.
    /// The product with each learning rate must be at most one. This
    /// also applies to rate changes and subsequent batch appends.
    /// A failed change leaves the original schedule intact.
    pub fn set_policy_decay(&mut self, decay: f64) -> Result<(), Error> {
        let policy_decay = decay as f32;
        if decay != 0. && policy_decay == 0. {
            return Err(Error::InvalidDecay);
        }
        let next = Regularization {
            policy_decay,
            ..self.regularization
        };
        next.check(self.steps(), &self.rates)?;
        self.regularization = next;
        Ok(())
    }

    /// Assign one positive learning rate to each existing mini-batch.
    /// Further appends use the agent's original rate. An uploaded CUDA
    /// schedule keeps the rates it had at upload. Changing the rate
    /// preserves Adam moments and step numbers within a fit.
    ///
    /// Use [`arbolearn::rl::training::cosine_decay`] for a smooth decrease.
    ///
    /// # Errors
    ///
    /// The length must match [`Self::steps`]. Every rate must remain
    /// finite and positive after conversion to `f32`. Failure leaves the
    /// previous schedule intact.
    pub fn set_learning_rates(&mut self, rates: &[f64]) -> Result<(), Error> {
        if rates.len() != self.steps() {
            return Err(Error::Dimensions);
        }
        let rates = rates.iter().map(|&x| x as f32).collect::<Vec<_>>();
        self.regularization.check(self.steps(), &rates)?;
        self.rates = rates;
        Ok(())
    }

    /// Number of gradient steps in each fit.
    pub fn steps(&self) -> usize {
        self.batches.len()
    }

    /// Upload this fixed schedule once for independent CUDA fits. Each batch must have the same shape, including the choice of joint or separate inputs. See [`crate::CudaDistillation`].
    ///
    /// # Errors
    ///
    /// Reports an empty or mixed schedule, invalid dimensions or rate, missing libraries and device failures.
    #[cfg(feature = "cuda-fast")]
    pub fn prepare_cuda(&self, ordinal: usize) -> Result<crate::CudaDistillation, Error> {
        self.prepare_cuda_with(ordinal, crate::CudaFitOptions::default())
    }

    /// Pick a concrete float32 plan for an 8×8 training schedule without
    /// touching a CUDA device. Width 16 uses fused direct convolutions,
    /// widths 32 and 64 use Winograd with a direct stem gradient. At width
    /// 32 each hidden convolution uses fused 2×2 output tiles. These
    /// choices were measured on T4. Record the result for reproducible runs.
    ///
    /// # Errors
    ///
    /// The first batch must contain 32, 64 or 128 images with 1–8 input
    /// channels. Paired inputs count twice. Width 16 requires a residual
    /// block. Other schedules can use [`Self::prepare_cuda`].
    #[cfg(feature = "cuda-fast")]
    pub fn cuda_board_plan(&self) -> Result<crate::CudaFitPlan, Error> {
        crate::CudaFitPlan::for_boards(self.agent.network.config(), &self.batches)
    }

    /// Upload a schedule with the requested plan. The plan stays fixed
    /// across fits and graph captures. See [`Self::cuda_board_plan`] for
    /// an opt-in choice based on the shape.
    ///
    /// # Errors
    ///
    /// The checks in [`Self::prepare_cuda`] apply. An unsupported plan or
    /// shape fails without falling back to different arithmetic.
    #[cfg(feature = "cuda-fast")]
    pub fn prepare_cuda_plan(
        &self,
        ordinal: usize,
        plan: crate::CudaFitPlan,
    ) -> Result<crate::CudaDistillation, Error> {
        crate::CudaDistillation::build(
            self.agent.network.config(),
            &self.batches,
            &self.rates,
            ordinal,
            plan,
            self.regularization,
        )
    }

    /// Choose convolution precision and backward algorithms explicitly. See [`Self::prepare_cuda`].
    ///
    /// # Errors
    ///
    /// The checks in [`Self::prepare_cuda`] apply. The installed cuDNN library must support the requested algorithms for this network.
    #[cfg(feature = "cuda-fast")]
    pub fn prepare_cuda_with(
        &self,
        ordinal: usize,
        options: crate::CudaFitOptions,
    ) -> Result<crate::CudaDistillation, Error> {
        self.prepare_cuda_plan(ordinal, crate::CudaFitPlan::Direct(options))
    }

    /// Fit with cuDNN's non-fused Winograd transforms for 3×3 residual
    /// layers. The input, filters and readout use contiguous channel planes
    /// internally. The public data and weight order are unchanged. This
    /// float32 method can round differently from [`Self::prepare_cuda`].
    ///
    /// # Errors
    ///
    /// As for [`Self::prepare_cuda`]. An unsupported plan or an unavailable
    /// temporary workspace gives an error before any fit is returned.
    #[cfg(feature = "cuda-fast")]
    pub fn prepare_cuda_winograd(&self, ordinal: usize) -> Result<crate::CudaDistillation, Error> {
        self.prepare_cuda_plan(ordinal, crate::CudaFitPlan::Winograd)
    }

    /// As [`Self::prepare_cuda_winograd`], using a fixed row reduction for
    /// the first convolution's filter gradient. The input has shape 8×8
    /// with one to eight channels. Width must be 16, 32 or 64. Each step
    /// requires 32, 64 or 128 images, including both halves of a paired batch.
    /// Changing the sum order can change the fitted model.
    ///
    /// # Errors
    ///
    /// As for [`Self::prepare_cuda_winograd`], plus the shape restrictions above.
    #[cfg(feature = "cuda-fast")]
    pub fn prepare_cuda_winograd_rows(
        &self,
        ordinal: usize,
    ) -> Result<crate::CudaDistillation, Error> {
        self.prepare_cuda_plan(ordinal, crate::CudaFitPlan::WinogradRows)
    }

    /// Use float32 multiply-add for a 16-channel residual network on 8×8
    /// inputs. The hidden convolutions fuse the residual and activation,
    /// and reuse the same weights for the input gradient. Summation order
    /// can differ from [`Self::prepare_cuda`].
    ///
    /// # Errors
    ///
    /// As for [`Self::prepare_cuda`]. Requires one to eight input channels,
    /// at least one residual block and 32, 64 or 128 images per step after
    /// counting both halves of any paired batch.
    #[cfg(feature = "cuda-fast")]
    pub fn prepare_cuda_board(&self, ordinal: usize) -> Result<crate::CudaDistillation, Error> {
        self.prepare_cuda_plan(ordinal, crate::CudaFitPlan::Board)
    }

    /// Fit with the CPU Winograd kernels using the same joint or paired objective as the Burn learner. Each batch takes one Adam step. Floating-point reduction order can change the fitted parameters.
    ///
    /// # Errors
    ///
    /// Rejects invalid starting weights, an empty schedule, invalid dimensions, a rate outside the positive float32 range, non-finite results, or unavailable buffers.
    #[cfg(feature = "cpu-fast")]
    pub fn fit_cpu(&self, weights: &[f32]) -> Result<ResidualFit, Error> {
        self.fit_cpu_averaged(weights, super::TailAverage::default())
    }

    /// Fit as in [`Self::fit_cpu`] and return the mean of the selected
    /// post-update weights. Losses still describe the actual Adam trajectory.
    ///
    /// # Errors
    ///
    /// Also rejects a window longer than this schedule.
    #[cfg(feature = "cpu-fast")]
    pub fn fit_cpu_averaged(
        &self,
        weights: &[f32],
        average: super::TailAverage,
    ) -> Result<ResidualFit, Error> {
        crate::_residual::fit_cpu(
            self.agent.network.config(),
            weights,
            &self.batches,
            &self.rates,
            average,
            self.regularization,
        )
    }
}

#[cfg(feature = "search")]
impl<C: super::Encoding> Distillation<'_, C> {
    /// Keep both the root values and a separate batch of value labels.
    ///
    /// # Errors
    ///
    /// As [`PolicyValue::prepare_mixed_targets`]. Invalid rows do not
    /// append an update.
    pub fn push_mixed_targets(
        &mut self,
        rows: &[super::PolicySample<'_, C::State>],
        values: &[super::ValueSample<'_, C::State>],
        root_weight: f32,
    ) -> Result<(), Error> {
        self.append(self.agent.mixed_targets(rows, values, root_weight)?)
    }

    /// Append a mini-batch of sparse policy labels. The optional value examples use fixed coordinates, including for mover training.
    ///
    /// # Errors
    ///
    /// Applies the data checks of [`PolicyValue::prepare_targets`] before storing any part of this batch.
    pub fn push_targets(
        &mut self,
        rows: &[super::PolicySample<'_, C::State>],
        values: Option<&[super::ValueSample<'_, C::State>]>,
    ) -> Result<(), Error> {
        self.append(self.agent.encode_targets(rows, values)?)
    }
}
