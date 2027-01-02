//! Clipped proximal policy optimization and search distillation for discrete or bounded continuous actions.
//!
//! To teach a policy from root targets, use [`Ppo::distill`] or [`CategoricalPpo::distill`]. Both use the same model and optimizer as on-policy updates. Use [`ActorCritic::distiller`] to train on stored targets with a [replay trainer](arbolearn::rl::training::ReplayTrainer). With `search` enabled, policy snapshots can also propose actions for `SampledPlanner` and `Candidates`.
//!
//! Collect with [`Ppo::policy`] or [`CategoricalPpo::policy`] and [`arbolearn::rl::collect_batch`]. Each lane is a chronological sequence from a single policy version. Use a new snapshot after each [`Ppo::update`].
//!
//! On-policy updates use [generalized advantage estimation](arbolearn::rl::returns::gae) by default. To apply a [calibrated mixture of horizons](arbolearn::rl::returns::ReturnFit), use [`Ppo::update_with_plan`] or [`CategoricalPpo::update_with_plan`].
//!
//! With [`CategoricalPpo`], the final output is a baseline and the others are logits. The policy normalizes only over legal actions. With [`Ppo`], the first `D` outputs are independent normal locations and the last is a scalar baseline. Exploration uses a fixed standard deviation in each coordinate. The environment sees the hyperbolic tangent of each draw.

use crate::_checkpoint::Kind;
use crate::_network::{check_rate, check_width};
use crate::{Device, Error, Network};
use arbolearn::rl::returns::ReturnPlan;
use arbolearn::rng::Rng;
use burn::optim::ModuleOptimizer;
use std::sync::Arc;

mod _batch;
mod _categorical;
pub use _categorical::{Categorical, CategoricalDraw, CategoricalEstimate, CategoricalRow};
#[cfg(test)]
mod _categorical_tests;
mod _distill;
mod _policy;
#[cfg(all(feature = "cuda-graph", feature = "cube-adam", feature = "cube-loss"))]
pub use _distill::replay::CudaDistiller;
pub use _distill::{Distiller, LatentAction};
#[cfg(feature = "search")]
mod _proposals;
#[cfg(test)]
mod _tests;
use _batch::Dataset;
pub use _policy::{Draw, Estimate, Gaussian};

/// One decision taken under a frozen continuous policy.
pub type Row<S, const D: usize> = arbolearn::rl::Transition<S, [f32; D], f64, Draw<D>>;

/// Fixed parameters shared by policy snapshots and updates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PpoConfig {
    /// Discount in `[0,1]`, multiplied by the environment discount.
    pub gamma: f64,
    /// Default trace decay for advantage estimates, in `[0,1]`. A [`ReturnPlan`] overrides it for one update.
    pub lambda: f64,
    /// Maximum fractional change rewarded in the probability ratio, in `(0,1)`.
    pub clip: f32,
    /// Standard deviation in the unconstrained action coordinates. Categorical policies ignore this field and store the default.
    pub deviation: f32,
    /// Positive multiplier of the mean squared value error.
    pub value_weight: f32,
    pub learning_rate: f64,
    /// Full passes over the fresh rollout or a batch of teacher labels. Training rejects a step count above `usize::MAX` before shuffling.
    pub epochs: usize,
    /// Number of decisions per optimizer step. The final batch may be shorter.
    pub batch_size: usize,
    /// Center and scale advantages jointly over all lanes when the spread exceeds `1e-8`.
    pub normalize: bool,
}
impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            deviation: 0.4,
            value_weight: 0.5,
            learning_rate: 0.0003,
            epochs: 4,
            batch_size: 64,
            normalize: true,
        }
    }
}

impl PpoConfig {
    fn validate(&self) -> Result<(), Error> {
        check_rate(self.learning_rate)?;
        if !(0.0..=1.0).contains(&self.gamma)
            || !(0.0..=1.0).contains(&self.lambda)
            || !(0.0 < self.clip && self.clip < 1.0)
            || !self.deviation.is_finite()
            || self.deviation <= 0.0
            || !self.deviation.recip().is_finite()
            || !self.value_weight.is_finite()
            || self.value_weight <= 0.0
            || self.epochs == 0
            || self.batch_size == 0
        {
            return Err(Error::PpoConfig);
        }
        Ok(())
    }

    // Construction validates both counts. Round up within each epoch because a short batch never carries over to the next pass.
    fn optimizer_steps(&self, samples: usize) -> Result<usize, Error> {
        if samples == 0 {
            return Err(Error::EmptyBatch);
        }
        samples
            .div_ceil(self.batch_size)
            .checked_mul(self.epochs)
            .ok_or(Error::PpoConfig)
    }
}

/// Summary for one rollout or distillation call, including partial final batches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Update {
    /// Input decisions before repeating the data across epochs.
    pub samples: usize,
    /// Optimizer steps in this call, `epochs * ceil(samples / batch_size)`.
    pub steps: usize,
    /// Combined loss before each optimizer step, averaged over all samples and passes.
    pub mean_loss: f64,
}

/// Bounded continuous PPO. Each action is a vector with `D` coordinates.
pub type Ppo<M, const D: usize> = ActorCritic<M, [f32; D]>;

/// Discrete PPO. Only the action slots in the current legal list are eligible for sampling and training.
pub type CategoricalPpo<M> = ActorCritic<M, usize>;

/// A shared actor and critic with Adam. Construct a [`Ppo`] for continuous actions or a [`CategoricalPpo`] for discrete ones.
pub struct ActorCritic<M, A> {
    network: M,
    optimizer: ModuleOptimizer,
    devices: crate::_parallel::Devices,
    config: PpoConfig,
    device: Device,
    version: Arc<()>,
    kind: Kind,
    action: std::marker::PhantomData<fn() -> A>,
}

// Keep the two public row types explicit and their distribution machinery private.
macro_rules! rollout_updates {
    ($state:ident => $row:ty) => {
        /// Fit the current rollout. Each pass uses every sample once in a fresh random order. Bootstraps at cuts and time limits come from the original snapshot, with no gradient.
        ///
        /// # Errors
        ///
        /// Checks all rows before shuffling or applying updates. Rejects mismatched adjacent observations, deterministic actions, and samples from other learners or earlier updates. A numerical failure during optimization leaves earlier steps in effect, so collect again if training already advanced.
        pub fn update<$state: AsRef<[f32]>>(
            &mut self,
            lanes: &[Vec<$row>],
            rng: &mut Rng,
        ) -> Result<Update, Error> {
            self.update_with_rate(lanes, rng, self.config.learning_rate)
        }

        /// Use one rate for all optimizer steps on this rollout, keeping Adam moments and the configured default rate.
        ///
        /// # Errors
        ///
        /// Same checks as [`Self::update`]. Requires a finite rate above zero before shuffling or consuming the rollout.
        pub fn update_with_rate<$state: AsRef<[f32]>>(
            &mut self,
            lanes: &[Vec<$row>],
            rng: &mut Rng,
            rate: f64,
        ) -> Result<Update, Error> {
            self.fit(lanes, rng, rate, None)
        }

        /// Use a frozen state-return mixture in place of [`PpoConfig::lambda`] for this rollout.
        /// Pass the configured learning rate or a scheduled rate. The plan and rate remain
        /// local to this call and are omitted from learner checkpoints.
        ///
        /// Use [`ReturnFit::freeze`](arbolearn::rl::returns::ReturnFit::freeze) before collection.
        /// Calibrate on separate paths and independent state returns with the same discount,
        /// policy and critic. Each decision starts the full mixture anew. Time limits and
        /// live lane ends bootstrap from the frozen critic. The rollout must still be on-policy.
        ///
        /// # Errors
        ///
        /// Same checks as [`Self::update_with_rate`]. Rejects non-finite active returns.
        pub fn update_with_plan<$state: AsRef<[f32]>>(
            &mut self,
            lanes: &[Vec<$row>],
            rng: &mut Rng,
            plan: &ReturnPlan,
            rate: f64,
        ) -> Result<Update, Error> {
            self.fit(lanes, rng, rate, Some(plan))
        }
    };
}

impl<M: Network, const D: usize> Ppo<M, D> {
    /// Use `D` normal locations and one scalar value. Actions have type `[f32; D]`.
    ///
    /// # Errors
    ///
    /// Rejects incompatible dimensions and invalid training parameters.
    pub fn new(network: M, device: &Device, config: PpoConfig) -> Result<Self, Error> {
        check_width(D)?;
        if network.outputs() != D + 1 {
            return Err(Error::Dimensions);
        }
        Self::build(network, device, config, Kind::Ppo)
    }

    /// A fixed snapshot for collecting training data.
    pub fn policy(&self) -> Gaussian<M, D> {
        Gaussian {
            head: crate::_inference::Inference::new(&self.network, &self.device),
            deviation: self.config.deviation,
            version: Some(self.version.clone()),
        }
    }

    /// Use `tanh(location)` deterministically. These actions consume no random draws and cannot be used as training data.
    pub fn greedy(&self) -> Gaussian<M, D> {
        Gaussian {
            version: None,
            ..self.policy()
        }
    }

    rollout_updates!(S => Row<S, D>);
}

impl<M: Network> CategoricalPpo<M> {
    /// Use a network with one logit per possible action slot and one final column for the baseline.
    ///
    /// # Errors
    ///
    /// Rejects incompatible dimensions and invalid training parameters.
    pub fn new(network: M, device: &Device, config: PpoConfig) -> Result<Self, Error> {
        let config = PpoConfig {
            deviation: PpoConfig::default().deviation,
            ..config
        };
        Self::build(network, device, config, Kind::CategoricalPpo)
    }

    /// A fixed snapshot for collecting training data with a categorical distribution.
    pub fn policy(&self) -> Categorical<M> {
        Categorical {
            head: crate::_inference::Inference::new(&self.network, &self.device),
            version: Some(self.version.clone()),
        }
    }

    /// Choose the most likely legal action without consuming randomness. Ties use legal order. Deterministic actions cannot enter training.
    pub fn greedy(&self) -> Categorical<M> {
        Categorical {
            version: None,
            ..self.policy()
        }
    }

    rollout_updates!(S => CategoricalRow<S>);
}

impl<M: Network, A> ActorCritic<M, A> {
    fn build(network: M, device: &Device, config: PpoConfig, kind: Kind) -> Result<Self, Error> {
        check_width(network.inputs())?;
        check_width(network.outputs())?;
        if network.outputs() < 2 {
            return Err(Error::Dimensions);
        }
        config.validate()?;
        let device = device.clone().without_autodiff();
        Ok(Self {
            devices: crate::_parallel::Devices::new(&device),
            network: crate::_network::train(network, &device)?,
            optimizer: crate::_adam::optimizer(),
            config,
            device,
            version: Arc::new(()),
            kind,
            action: std::marker::PhantomData,
        })
    }

    pub fn config(&self) -> PpoConfig {
        self.config
    }
    /// Distribute each optimizer step across the primary and these additional devices.
    /// An empty slice disables replicas. See the [crate documentation](crate) for model assumptions.
    pub fn set_replicas(&mut self, devices: &[Device]) {
        self.devices.set_replicas(devices);
    }

    pub fn model(&self) -> &M {
        &self.network
    }

    fn fit<O, I>(
        &mut self,
        lanes: &[Vec<arbolearn::rl::Transition<O, A, f64, I>>],
        rng: &mut Rng,
        rate: f64,
        plan: Option<&ReturnPlan>,
    ) -> Result<Update, Error>
    where
        A: _batch::Distribution<O, I>,
    {
        check_rate(rate)?;
        let data = Dataset::prepare(lanes, self, plan)?;
        let inputs = self.network.inputs();
        let outputs = self.network.outputs();
        let config = self.config;
        self.optimize(data.len(), rng, rate, |indices, device| {
            let batch = data.batch(inputs, outputs, indices, device)?;
            Ok(move |model: &M| batch.loss(model, config))
        })
    }

    // Both objectives share the optimizer, shuffling, replica weights, and rollout version.
    fn optimize<Job>(
        &mut self,
        samples: usize,
        rng: &mut Rng,
        rate: f64,
        mut prepare: impl FnMut(&[usize], &Device) -> Result<Job, Error>,
    ) -> Result<Update, Error>
    where
        Job: FnOnce(&M) -> Result<burn::tensor::Tensor<1>, Error> + Send,
    {
        self.epochs(samples, rng, |agent, indices| {
            agent.eager(indices, rate, &mut prepare)
        })
    }

    fn eager<Job>(
        &mut self,
        indices: &[usize],
        rate: f64,
        mut prepare: impl FnMut(&[usize], &Device) -> Result<Job, Error>,
    ) -> Result<f32, Error>
    where
        Job: FnOnce(&M) -> Result<burn::tensor::Tensor<1>, Error> + Send,
    {
        self.devices.optimize(
            &mut self.network,
            &mut self.optimizer,
            rate,
            indices.len(),
            |range, device| {
                let indices = indices.get(range).ok_or(Error::Dimensions)?;
                prepare(indices, &device.clone().autodiff())
            },
        )
    }

    // Each call must publish one complete step or leave that step untouched.
    // Shuffle only after the preceding epoch has committed its final batch.
    fn epochs(
        &mut self,
        samples: usize,
        rng: &mut Rng,
        mut apply: impl FnMut(&mut Self, &[usize]) -> Result<f32, Error>,
    ) -> Result<Update, Error> {
        let planned = self.config.optimizer_steps(samples)?;
        let mut order =
            arbolearn::rl::training::EpochOrder::flat(samples).map_err(|_| Error::Dimensions)?;
        let mut steps = 0;
        let mut total = 0.0;
        for _ in 0..self.config.epochs {
            for indices in order.shuffle(rng).chunks(self.config.batch_size) {
                let scalar = apply(self, indices)?;
                if steps == 0 {
                    self.version = Arc::new(());
                }
                total += f64::from(scalar) * indices.len() as f64;
                steps += 1;
            }
        }
        debug_assert_eq!(steps, planned);
        Ok(Update {
            samples,
            steps,
            mean_loss: total / samples as f64 / self.config.epochs as f64,
        })
    }
}

impl<M: Network, A> ActorCritic<M, A> {
    fn spec(&self) -> crate::_checkpoint::Spec {
        let c = self.config;
        crate::_checkpoint::Spec::new(
            self.kind,
            self.model(),
            &[
                ("actions", (self.network.outputs() - 1).into()),
                ("gamma", c.gamma.into()),
                ("lambda", c.lambda.into()),
                ("clip", c.clip.into()),
                ("deviation", c.deviation.into()),
                ("value_weight", c.value_weight.into()),
                ("rate", c.learning_rate.into()),
                ("epochs", c.epochs.into()),
                ("batch_size", c.batch_size.into()),
                ("normalize", c.normalize.into()),
            ],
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

    /// Resume from a compatible learner checkpoint. Collect fresh rollouts after restoring.
    ///
    /// # Errors
    ///
    /// On a configuration or record mismatch the learner stays unchanged.
    pub fn restore(&mut self, checkpoint: &crate::Checkpoint) -> Result<(), crate::RecordError> {
        let restored = checkpoint.restore(self.spec(), self.model())?;
        self.version = Arc::new(());
        self.network = restored.model;
        self.optimizer = restored.optimizer;
        Ok(())
    }
}
