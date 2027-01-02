//! Masked DQN and Double DQN over replay rows. The training loop owns sampling and exploration.
//!
//! Action identifiers are output slots. Their order in a legal list can change at every step.

use crate::_network::{check_rate, check_width, matrix, read};
pub use crate::ScorePolicy as QPolicy;
use crate::{Device, Error, Network};
use arbolearn::rl::control::{Behavior, DecisionRule, Error as DataError};
use arbolearn::rl::{Discrete, Transition};
use arbolearn::root::Rule as RootRule;
use burn::optim::ModuleOptimizer;

mod _batch;
mod _clone;
mod _prepared;
mod _prior;
#[cfg(all(feature = "cuda-graph", feature = "cube-loss", feature = "cube-adam"))]
mod _replay;
mod _returns;
mod _root;
// Benchmark experiments need private access to the batch and optimizer.
// Neither is built by the CPU or CUDA learner features alone.
mod _step;
mod _weighted;
#[cfg(all(feature = "mlp-plan", any(feature = "cpu-fast", feature = "cuda-fast")))]
#[doc(hidden)]
#[path = "../bench/q_control/plan/mod.rs"]
pub mod plan;
#[cfg(feature = "profile-graph")]
#[doc(hidden)]
#[path = "../bench/q_control/graph.rs"]
pub mod profile;
#[cfg(feature = "profile-rolling")]
#[doc(hidden)]
#[path = "../bench/q_control/rolling.rs"]
pub mod rolling;
pub use _prepared::PreparedBatch;
pub use _step::DqnStep;
use _weighted::Feedback;
pub use _weighted::WeightedUpdate;
#[cfg(test)]
mod _tests;
use _batch::Batch;

/// A replay row with numeric action slots and arbitrary behavior data.
pub type Row<S, I = Behavior> = Transition<Discrete<S, usize>, usize, f64, I>;

// Both selector networks break ties by the first maximum in legal order.
const DEFAULT_BACKUP: RootRule = RootRule::Argmax;

/// Which model selects the maximizing legal action for the backup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Maximize the frozen target network.
    Dqn,
    /// Select with the online network and evaluate with the frozen target network.
    Double,
}

/// Parameters shared by all updates. Intervals count optimizer steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DqnConfig {
    pub rule: Rule,
    pub gamma: f64,
    pub learning_rate: f64,
    pub sync_every: u64,
}

impl Default for DqnConfig {
    fn default() -> Self {
        Self {
            rule: Rule::Double,
            gamma: 0.99,
            learning_rate: 0.001,
            sync_every: 100,
        }
    }
}

impl DqnConfig {
    fn validate(self, inputs: usize, outputs: usize) -> Result<(), Error> {
        check_width(inputs)?;
        check_width(outputs)?;
        if !(0.0..=1.0).contains(&self.gamma) {
            return Err(DataError::InvalidDiscount.into());
        }
        check_rate(self.learning_rate)?;
        if self.sync_every == 0 {
            return Err(Error::InvalidInterval);
        }
        Ok(())
    }
}

/// Diagnostics after one batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Update {
    /// Mean Huber loss before this step.
    pub loss: f32,
    /// Total completed optimizer steps.
    pub step: u64,
    /// Whether the target was synchronized after this step.
    pub synced: bool,
}

impl Update {
    fn new(step: u64, interval: u64, loss: f32) -> Self {
        Self {
            step,
            loss,
            synced: step.is_multiple_of(interval),
        }
    }
}

/// Online and target networks with Adam and Huber loss. Replay storage stays with the caller. With [`Mlp`](crate::Mlp), cloning forks the training graph and retains the target, Adam history and update count.
pub struct Dqn<M> {
    device: Device,
    config: DqnConfig,
    online: M,
    target: M,
    optimizer: ModuleOptimizer,
    devices: crate::_parallel::Devices,
    updates: u64,
}

impl<M: Network> Dqn<M> {
    /// Move the model to the training device. The initial target is an exact frozen copy.
    ///
    /// # Errors
    ///
    /// Rejects invalid model dimensions, duplicate or non-finite weights, discounts, rates and update intervals outside their domains.
    pub fn new(network: M, device: &Device, config: DqnConfig) -> Result<Self, Error> {
        config.validate(network.inputs(), network.outputs())?;
        let device = device.clone().without_autodiff();
        let online = crate::_network::train(network, &device)?;
        Ok(Self {
            devices: crate::_parallel::Devices::new(&device),
            device,
            config,
            target: online.valid(),
            online,
            optimizer: crate::_adam::optimizer(),
            updates: 0,
        })
    }

    /// Obtain a frozen copy for evaluation or collection.
    pub fn policy<R>(&self, exploration: R) -> QPolicy<M, R> {
        QPolicy::snapshot(&self.online, &self.device, exploration)
    }

    /// Distribute each optimizer step across the primary and these additional devices.
    /// An empty slice disables replicas. See the [crate documentation](crate) for model assumptions.
    pub fn set_replicas(&mut self, devices: &[Device]) {
        self.devices.set_replicas(devices);
    }

    /// The online model after the most recent optimizer update.
    pub fn model(&self) -> &M {
        &self.online
    }

    /// The model used for bootstrap values.
    pub fn target(&self) -> &M {
        &self.target
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    pub fn config(&self) -> DqnConfig {
        self.config
    }

    fn batch<S: AsRef<[f32]>, I>(
        &self,
        rows: &[&Row<S, I>],
        root: impl DecisionRule<Discrete<S, usize>, usize>,
    ) -> Result<Batch, Error> {
        Batch::new(
            rows,
            self.online.inputs(),
            self.online.outputs(),
            self.config,
            root,
            &self.device,
        )
    }

    /// Inspect targets in row order without applying an update. Use [`arbolearn::root::Rule::Argmax`] in the legal action order at the successor, including when Double DQN encounters a tie.
    ///
    /// # Errors
    ///
    /// Same input validation as [`Self::update`].
    pub fn targets<S: AsRef<[f32]>, I>(&self, rows: &[&Row<S, I>]) -> Result<Vec<f32>, Error> {
        self.targets_with_rule(rows, DEFAULT_BACKUP)
    }

    /// Train on a nonempty batch, usually the borrowed output of [`arbolearn::rl::Replay::sample`]. Computation of targets on the device uses only inference-mode networks. The Huber loss has threshold one. A terminal or zero continuation needs no successor action or features.
    ///
    /// # Errors
    ///
    /// Checks action slots and masks, feature lengths, finite data, and loss before the optimizer step.
    pub fn update<S: AsRef<[f32]>, I>(&mut self, rows: &[&Row<S, I>]) -> Result<Update, Error> {
        self.update_with_rate(rows, self.config.learning_rate)
    }

    /// Override the learning rate for this optimizer step. Keeps Adam moments, the target sync schedule, and the configured default rate. Use [`Self::updates`] as a clock for a repeatable schedule.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::update`]. Requires a finite rate above zero before processing the batch.
    pub fn update_with_rate<S: AsRef<[f32]>, I>(
        &mut self,
        rows: &[&Row<S, I>],
        rate: f64,
    ) -> Result<Update, Error> {
        self.at_rate(rate).bootstrap(rows, DEFAULT_BACKUP)
    }

    fn finish(&mut self, loss: f32, sync: Option<bool>) -> Update {
        self.updates += 1;
        let mut report = Update::new(self.updates, self.config.sync_every, loss);
        if let Some(copy) = sync {
            report.synced = copy;
        }
        if report.synced {
            self.target = self.online.valid();
        }
        report
    }
}

impl<M: Network> DqnStep<'_, M> {
    fn optimize<S: AsRef<[f32]>, I>(
        self,
        rows: &[&Row<S, I>],
        root: impl DecisionRule<Discrete<S, usize>, usize>,
        feedback: Feedback<'_>,
    ) -> Result<Update, Error> {
        let [inputs, outputs] = self.agent.dimensions();
        let config = self.agent.config;
        self.train(rows.len(), feedback, |range, device| {
            let rows = rows.get(range).ok_or(Error::Dimensions)?;
            Batch::new(rows, inputs, outputs, config, &root, device)
        })
    }

    fn validate(&self) -> Result<(), Error> {
        check_rate(self.rate)?;
        if self.agent.updates == u64::MAX {
            return Err(Error::InvalidInterval);
        }
        Ok(())
    }

    // Successor decisions, complete returns, and retained tensors share the Huber objective and Adam clock.
    fn train<B: std::borrow::Borrow<Batch> + Send>(
        self,
        count: usize,
        mut feedback: Feedback<'_>,
        mut prepare: impl FnMut(std::ops::Range<usize>, &Device) -> Result<B, Error>,
    ) -> Result<Update, Error> {
        self.validate()?;
        let Self { agent, rate, sync } = self;
        let target = &agent.target;
        let scalar = agent.devices.optimize(
            &mut agent.online,
            &mut agent.optimizer,
            rate,
            count,
            |range, device| {
                let weighted = feedback.shard(range.clone(), device)?;
                let batch = prepare(range, device)?;
                // Networks need only Send. Keep all forks and clones on the caller and skip them for fixed or terminal-only targets.
                let frozen = batch.borrow().uses_target().then(|| {
                    if device == &agent.device {
                        target.clone()
                    } else {
                        target.clone().fork(device)
                    }
                });
                Ok(move |online: &M| {
                    batch.borrow().loss(
                        online,
                        frozen.as_ref().map(_batch::Target::Independent),
                        weighted,
                    )
                })
            },
        )?;
        Ok(agent.finish(scalar, sync))
    }
}

impl<S: AsRef<[f32]>, I, M: Network> arbolearn::rl::training::Learner<Row<S, I>> for Dqn<M> {
    type Report = Update;
    type Error = Error;

    fn update(&mut self, rows: &[&Row<S, I>]) -> Result<Update, Error> {
        Dqn::update(self, rows)
    }
}

impl<M: Network> Dqn<M> {
    fn spec(&self) -> crate::_checkpoint::Spec {
        let c = self.config;
        crate::_checkpoint::Spec::new(
            crate::_checkpoint::Kind::Dqn,
            self.model(),
            &[
                ("double", (c.rule == Rule::Double).into()),
                ("rate", c.learning_rate.into()),
                ("gamma", c.gamma.into()),
                ("sync_every", c.sync_every.into()),
            ],
        )
    }

    /// Save the state needed for the next update, including Adam, target weights, and the update counter.
    ///
    /// # Errors
    ///
    /// Reports encoding errors and Adam moments that cannot be restored at their saved precision.
    pub fn checkpoint(&self) -> Result<crate::Checkpoint, crate::RecordError> {
        crate::Checkpoint::capture(
            self.spec(),
            self.model(),
            &self.optimizer,
            Some(&self.target),
            self.updates,
        )
    }

    /// Resume from a compatible learner checkpoint.
    ///
    /// # Errors
    ///
    /// On a configuration or record mismatch the learner stays unchanged.
    pub fn restore(&mut self, checkpoint: &crate::Checkpoint) -> Result<(), crate::RecordError> {
        let restored = checkpoint.restore(self.spec(), self.model())?;
        let target = restored
            .target
            .ok_or_else(|| crate::RecordError::Validation("missing target network".to_owned()))?;
        self.target = target.valid();
        self.updates = restored.updates;
        self.online = restored.model;
        self.optimizer = restored.optimizer;
        Ok(())
    }
}
