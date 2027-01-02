//! A finite replay schedule for fresh MLP fits. The generic learner
//! retains responsibility for online training and arbitrary root rules.

use super::{
    _batch::{Replay, Roots},
    DqnConfig, Row, Rule, Update,
};
use crate::{Error, MlpWeights};
use arbolearn::root;

#[cfg(feature = "cpu-fast")]
mod cpu;
#[cfg(feature = "cpu-fast")]
pub use cpu::decision::{CpuCheckpoint, CpuRun, DecisionLoss, DecisionPlan, Losses};
#[cfg(feature = "cuda-fast")]
mod cuda;
#[cfg(feature = "cuda-fast")]
pub use cuda::CudaMlpSchedule;

#[derive(Clone, Copy)]
struct Shape {
    input: usize,
    width: usize,
    output: usize,
}

#[allow(
    clippy::indexing_slicing,
    reason = "checked packed parameter lengths and model dimensions"
)]
impl Shape {
    // The hidden projection is row-major. Transpose only the head,
    // so projections and gradients can skip all unused actions.
    fn pack(self, weights: &MlpWeights) -> Vec<f32> {
        let mut data = weights.data.iter().map(|&w| w as f32).collect::<Vec<_>>();
        let offset = (self.input + 1) * self.width;
        for a in 0..self.output {
            for h in 0..self.width {
                data[offset + a * self.width + h] =
                    weights.data[offset + h * self.output + a] as f32;
            }
        }
        data
    }

    fn export(self, weights: &[f32]) -> Result<MlpWeights, Error> {
        let mut data = weights.iter().copied().map(f64::from).collect::<Vec<_>>();
        let offset = (self.input + 1) * self.width;
        for a in 0..self.output {
            for h in 0..self.width {
                data[offset + h * self.output + a] =
                    f64::from(weights[offset + a * self.width + h]);
            }
        }
        let model = MlpWeights {
            data,
            inputs: self.input,
            hidden: self.width,
            outputs: self.output,
        };
        model.validate()?;
        Ok(model)
    }
}

/// Both networks and every pre-update mean Huber loss from one fit.
/// The last target can precede the final step.
#[derive(Clone, Debug, PartialEq)]
pub struct MlpFit {
    pub online: MlpWeights,
    pub target: MlpWeights,
    pub updates: Vec<Update>,
}

/// Immutable replay inputs, in optimizer order. Reuse for independent
/// fits from different initializations. Batches may have different sizes,
/// mix fixed returns and bootstraps, and use different action masks.
/// Each fit starts with a fresh Adam state and a copy of the online
/// network as its target. Use [`super::Dqn`] for incremental training,
/// prioritized replay, checkpoints or a custom selector.
pub struct MlpSchedule {
    inputs: usize,
    outputs: usize,
    config: DqnConfig,
    batches: Vec<Replay>,
}

impl MlpSchedule {
    /// Check the observation width, action head and training parameters.
    pub fn new(inputs: usize, outputs: usize, config: DqnConfig) -> Result<Self, Error> {
        config.validate(inputs, outputs)?;
        crate::_network::check_rate(f64::from(config.learning_rate as f32))?;
        Ok(Self {
            inputs,
            outputs,
            config,
            batches: Vec::new(),
        })
    }

    /// Append one DQN or Double DQN step with greedy root selection.
    /// The order of legal actions resolves ties in Double DQN.
    pub fn push<S: AsRef<[f32]>, I>(&mut self, rows: &[&Row<S, I>]) -> Result<(), Error> {
        let replay = Replay::new(
            rows,
            self.inputs,
            self.outputs,
            self.config,
            root::Rule::Argmax,
        )?;
        self.batches.push(replay);
        Ok(())
    }

    /// Append one regression step with complete returns. No successor is
    /// read. This step counts towards the same target sync interval.
    pub fn push_returns<S: AsRef<[f32]>, I>(
        &mut self,
        rows: &[&Row<S, I>],
        targets: &[f64],
    ) -> Result<(), Error> {
        let replay = Replay::returns(rows, targets, self.inputs, self.outputs)?;
        self.batches.push(replay);
        Ok(())
    }

    #[cfg(feature = "cpu-fast")]
    fn validate(&self, weights: &MlpWeights) -> Result<(), Error> {
        if self.inputs != weights.inputs || self.outputs != weights.outputs {
            return Err(Error::Dimensions);
        }
        if self.batches.is_empty() {
            return Err(Error::EmptyBatch);
        }
        weights.validate()?;
        i32::try_from(self.batches.len()).map_err(|_| Error::Dimensions)?;
        Ok(())
    }

    /// Fit a two-layer ReLU Q-network with the same loss, greedy root
    /// and target synchronization as [`super::Dqn::fit_prepared`].
    /// Input parameters and recorded rows are unchanged on any error.
    /// Floating-point projection order can affect near-ties. The fit
    /// rejects non-finite losses, parameters and overflowing moments.
    #[cfg(feature = "cpu-fast")]
    pub fn fit_cpu(&self, initial: &MlpWeights) -> Result<MlpFit, Error> {
        self.fit_cpu_groups(initial, self.batches.len(), |_| Ok(()))
    }

    /// Pause after each group of updates for a synchronous host read.
    /// The observer sees just that group's reports. It can stop the fit
    /// with an error. The next fit always starts from its own inputs.
    #[cfg(feature = "cpu-fast")]
    pub fn fit_cpu_groups(
        &self,
        initial: &MlpWeights,
        width: usize,
        observe: impl FnMut(&[Update]) -> Result<(), Error>,
    ) -> Result<MlpFit, Error> {
        self.validate(initial)?;
        if width == 0 || !self.batches.len().is_multiple_of(width) {
            return Err(Error::InvalidInterval);
        }
        cpu::fit(self, initial, width, observe)
    }
}
