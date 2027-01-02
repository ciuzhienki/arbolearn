//! Train a recurrent MCTS model on recorded episodes.
//!
//! Encode real observations up to the start of a replay sequence. From there, predict along the recorded actions without feeding in the future observations. Fit policy and value at each decision, plus reward and continuation on the executed action. The caller can provide labels from returns, demonstrations, or a frozen search teacher.
//!
//! Use [`Trainer::snapshot`] for a pure Rust policy or a recurrent MCTS model. See [`arbolearn::rl::latent`] for the parameter layout and the actor and legal-action predictions inside simulated paths.

use crate::_network::{check_rate, layer, read, train};
use crate::_parallel::Devices;
use crate::{Checkpoint, Device, Error, RecordError};
use _batch::Targets;
pub use arbolearn::rl::latent::{Shape, Turn, Weights};
use arbolearn::rl::{
    Discrete, Sequence, Transition,
    training::{Learner, SequenceLabels},
};
use arbolearn::rng::Rng;
use arbolearn::utility::Utility;
use burn::module::Module;
use burn::nn::Linear;
use burn::optim::ModuleOptimizer;

mod _batch;
#[cfg(test)]
mod _tests;
#[cfg(test)]
mod _turn_tests;

/// Dense probabilities over action slots and a return in fixed player coordinates for the state before the action. Use zero probability on every illegal slot.
#[derive(Debug, Clone, PartialEq)]
pub struct Target<U = f64> {
    pub policy: Vec<f64>,
    pub value: U,
}

impl<U: Utility> Target<U> {
    /// Map sparse root probabilities to slot order. This works without the optional `search` feature. Keep the recorded action and outcome when changing a teacher label.
    ///
    /// # Errors
    ///
    /// Rejects missing values, invalid distributions, and repeated or unknown slots.
    pub fn from_search(
        actions: usize,
        target: &arbolearn::root::TrainingTargets<usize, U>,
    ) -> Result<Self, Error> {
        let value = target
            .value
            .filter(|v| (0..U::PLAYERS).all(|p| (v.of(p) as f32).is_finite()))
            .ok_or(Error::ValueTarget)?;
        target
            .policy_mass_with_tolerance(crate::planning::POLICY_TOLERANCE)
            .map_err(|_| Error::PolicyTarget)?;
        if actions > isize::MAX as usize / size_of::<f64>() {
            return Err(Error::Dimensions);
        }
        let mut policy = vec![0.; actions];
        let mut used = vec![false; actions];
        for &(i, p) in &target.policy {
            let slot = used.get_mut(i).ok_or(Error::ActionSlot)?;
            if std::mem::replace(slot, true) {
                return Err(Error::DuplicateSlot);
            }
            *policy.get_mut(i).ok_or(Error::ActionSlot)? = p;
        }
        Ok(Self { policy, value })
    }
}

/// Real transitions in chronological order. Keep one stream per replay buffer.
/// With online reanalysis `I` can be any behavior metadata, including `()`.
pub type Sample<F, U = f64, I = Target<U>> = Transition<Discrete<F, usize>, usize, U, I>;

/// A recorded multiplayer decision. The actor belongs to the observation,
/// so the next row can be checked against the previous transition.
pub type TurnSample<F, U, I = Target<U>> = Sample<Turn<F>, U, I>;

#[derive(Debug, Module)]
struct Model {
    encoder: Linear,
    dynamics: Linear,
    prediction: Linear,
}

/// Typical sizes of a single reward and a return, in the units stored in replay.
/// Each regression target is divided by its own unit before computing the squared error. A snapshot folds the units back into its final layer, so the environment, the history encoder and the planner always use the original units. Policy and continuation probabilities are unaffected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Units {
    pub reward: f32,
    pub value: f32,
}

impl Default for Units {
    fn default() -> Self {
        Self {
            reward: 1.,
            value: 1.,
        }
    }
}

/// Train all layers together by computing gradients through the observation history and the imagined trajectory. One optimizer step gives every sequence equal weight, including short tails.
pub struct Trainer<U = f64> {
    model: Model,
    optimizer: ModuleOptimizer,
    devices: Devices,
    shape: Shape<U>,
    rate: f64,
    units: Units,
}

/// Borrow a trainer as a [`Learner`] over replay windows that carry the
/// player to move. This keeps the scalar [`Trainer::update`] interface
/// available for observations without an actor.
pub struct TurnLearner<'a, U>(&'a mut Trainer<U>);

impl<U: Utility, F: AsRef<[f32]>> Learner<Sequence<'_, TurnSample<F, U>>> for TurnLearner<'_, U> {
    type Report = f32;
    type Error = Error;
    fn update(&mut self, batch: &[&Sequence<'_, TurnSample<F, U>>]) -> Result<f32, Error> {
        self.0.update_turns(batch)
    }
}

impl<U: Utility> Trainer<U> {
    /// Borrow the same optimizer for a generic replay training loop.
    pub fn turn_learner(&mut self) -> TurnLearner<'_, U> {
        TurnLearner(self)
    }

    /// Build a recurrent model with local seeded initialization and Adam.
    ///
    /// # Errors
    ///
    /// Requires a positive finite learning rate and representable parameter sizes.
    pub fn new(shape: Shape<U>, device: &Device, rate: f64, seed: u64) -> Result<Self, Error> {
        Self::new_with_units(shape, device, rate, seed, Units::default())
    }

    /// Fit rewards and values in separate units. For example, for a typical step of one point and a return of 25 points, use
    /// `Units { reward: 1., value: 25. }`.
    ///
    /// # Errors
    ///
    /// Both units must also be finite and positive.
    pub fn new_with_units(
        shape: Shape<U>,
        device: &Device,
        rate: f64,
        seed: u64,
        units: Units,
    ) -> Result<Self, Error> {
        check_rate(rate)?;
        if [units.reward, units.value]
            .iter()
            .any(|u| !u.is_finite() || *u <= 0.)
        {
            return Err(Error::InvalidUnits);
        }
        let mut rng = Rng::new(seed);
        let device = device.clone().without_autodiff();
        let mut make = |(i, o)| layer(i, o, &device, &mut rng);
        let [encoder, dynamics, prediction] = shape.layers();
        let model = Model {
            encoder: make(encoder)?,
            dynamics: make(dynamics)?,
            prediction: make(prediction)?,
        };
        Ok(Self {
            model: train(model, &device)?,
            optimizer: crate::_adam::optimizer(),
            devices: Devices::new(&device),
            shape,
            rate,
            units,
        })
    }

    pub fn units(&self) -> Units {
        self.units
    }

    pub fn shape(&self) -> Shape<U> {
        self.shape
    }

    /// Split independent sequences across devices, keeping the optimizer on the primary.
    pub fn set_replicas(&mut self, others: &[Device]) {
        self.devices.set_replicas(others);
    }

    /// Update the model from recorded turns. Fit the current actor,
    /// the legal slots, every value coordinate and the reward on the
    /// executed action in addition to the policy and continuation.
    /// Use a finite planning depth for imperfect predictions.
    ///
    /// # Errors
    ///
    /// Rejects invalid actors, discontinuous turns, invalid labels and
    /// non-finite updates before changing the parameters.
    pub fn update_turns<F: AsRef<[f32]>>(
        &mut self,
        batch: &[&Sequence<'_, TurnSample<F, U>>],
    ) -> Result<f32, Error> {
        self.fit(batch, None, Targets::Stored(|t| t), Turn::view)
    }

    /// As [`Self::update_turns`], with an importance factor per starting
    /// row. Average the steps of each window before applying its weight.
    /// Divide by the number of draws, including repeated and zero-weight
    /// draws. [`arbolearn::rl::training::PrioritySample::uniform_weight`]
    /// corrects a proportional draw to uniform replay starts.
    ///
    /// # Errors
    ///
    /// As for [`Self::update_turns`]. Also requires one nonnegative
    /// finite weight per window, at least one positive weight, and
    /// positive weights that stay positive in the step loss.
    pub fn update_weighted_turns<F: AsRef<[f32]>>(
        &mut self,
        batch: &[&Sequence<'_, TurnSample<F, U>>],
        weights: &[f64],
    ) -> Result<f32, Error> {
        self.fit(batch, Some(weights), Targets::Stored(|t| t), Turn::view)
    }

    /// Learn from a fresh search at each selected step. Use the labels
    /// from [`arbolearn::rl::training::ReplayTrainer::update_reanalyzed_sequences`]
    /// or its priority counterpart, converting decisions with
    /// [`SequenceLabels::try_map`] and [`Target::from_search`]. The recorded
    /// actions, actors, payoffs and continuations stay in the batch.
    /// `weights` follow [`Self::update_weighted_turns`] when supplied.
    ///
    /// # Errors
    ///
    /// As for [`Self::update_turns`]. Also rejects mismatched window
    /// counts, start offsets or learning lengths, and invalid weights.
    pub fn update_reanalyzed_turns<F: AsRef<[f32]>, I>(
        &mut self,
        batch: &[&Sequence<'_, TurnSample<F, U, I>>],
        labels: &SequenceLabels<Target<U>>,
        weights: Option<&[f64]>,
    ) -> Result<f32, Error> {
        self.fit(batch, weights, Targets::Fresh(labels), Turn::view)
    }

    fn fit<F, I>(
        &mut self,
        batch: &[&Sequence<'_, Sample<F, U, I>>],
        weights: Option<&[f64]>,
        targets: Targets<U, I, &SequenceLabels<Target<U>>>,
        decode: fn(&F) -> Turn<&[f32]>,
    ) -> Result<f32, Error> {
        if matches!(&targets, Targets::Fresh(labels) if labels.len() != batch.len()) {
            return Err(Error::Dimensions);
        }
        if let Some(weights) = weights {
            crate::_parallel::check_weights(batch.len(), weights)?;
        }
        let shape = self.shape;
        let units = self.units;
        let supervision = _batch::Supervision { weights, targets };
        self.devices.optimize(
            &mut self.model,
            &mut self.optimizer,
            self.rate,
            batch.len(),
            |range, device| {
                let offset = range.start;
                let rows = batch.get(range).ok_or(Error::Dimensions)?;
                let shard =
                    _batch::Batch::new(shape, units, rows, device, offset, decode, &supervision)?;
                Ok(move |model: &Model| shard.loss(model))
            },
        )
    }

    /// Copy parameters to a new immutable CPU snapshot, independent of the training device.
    ///
    /// # Errors
    ///
    /// Rejects missing biases or non-finite parameters.
    pub fn snapshot(&self) -> Result<Weights<U>, Error> {
        let model = self.model.valid();
        let mut params = Vec::with_capacity(self.shape.parameters());
        for layer in [&model.encoder, &model.dynamics, &model.prediction] {
            let bias = layer.bias.as_ref().ok_or(Error::Dimensions)?;
            params.extend(read(layer.weight.val())?);
            params.extend(read(bias.val())?);
        }
        if self.units != Units::default() {
            let [_, _, (input, width)] = self.shape.layers();
            let heads = self.shape.heads();
            for row in params.rchunks_exact_mut(width).take(input + 1) {
                for x in row.get_mut(heads.value.clone()).ok_or(Error::Dimensions)? {
                    *x *= self.units.value;
                }
                for x in row.get_mut(heads.reward.clone()).ok_or(Error::Dimensions)? {
                    *x *= self.units.reward;
                }
            }
        }
        Weights::new(self.shape, params).map_err(|_| Error::Output)
    }

    fn spec(&self) -> crate::_checkpoint::Spec {
        let mut settings = vec![
            ("features", self.shape.features().into()),
            ("actions", self.shape.actions().into()),
            ("hidden", self.shape.hidden().into()),
            ("gated", usize::from(self.shape.has_gate()).into()),
            ("rate", self.rate.into()),
            ("reward_unit", f64::from(self.units.reward).into()),
            ("value_unit", f64::from(self.units.value).into()),
        ];
        // Keep the original single-agent specification byte-for-byte.
        // The multiplayer layout also distinguishes zero and general sum.
        if U::PLAYERS > 1 {
            settings.push(("players", usize::from(U::PLAYERS).into()));
            if let Some(sum) = U::fixed_sum() {
                settings.push(("fixed_sum", sum.into()));
            }
        }
        crate::_checkpoint::Spec::named(crate::_checkpoint::Kind::Latent, &settings)
    }

    /// Save the network and Adam moments.
    ///
    /// # Errors
    ///
    /// Reports any failure to encode the model or optimizer.
    pub fn checkpoint(&self) -> Result<Checkpoint, RecordError> {
        Checkpoint::capture(self.spec(), &self.model, &self.optimizer, None, 0)
    }

    /// Resume at an update boundary with matching dimensions and learning rate.
    ///
    /// # Errors
    ///
    /// On a record or configuration mismatch the learner stays unchanged.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<(), RecordError> {
        let state = checkpoint.restore(self.spec(), &self.model)?;
        self.model = state.model;
        self.optimizer = state.optimizer;
        Ok(())
    }
}

impl Trainer {
    /// Apply one update. Rebuild the observation state from each [`Sequence::history`] prefix, initializing missing context with zeros. The observed reward already includes any final payoff. A time limit retains its task continuation.
    ///
    /// # Errors
    ///
    /// Rejects empty batches, inconsistent trajectories, invalid targets, and non-finite losses before changing the parameters.
    pub fn update<F: AsRef<[f32]>>(
        &mut self,
        batch: &[&Sequence<'_, Sample<F>>],
    ) -> Result<f32, Error> {
        self.fit(batch, None, Targets::Stored(|t| t), |features| Turn {
            player: 0,
            features: features.as_ref(),
        })
    }

    /// Fit fresh teacher decisions on the original single-player
    /// trajectories. The recorded metadata may have any type. Pass
    /// `None` for uniform weights.
    ///
    /// # Errors
    ///
    /// See [`Self::update_reanalyzed_turns`] for the alignment and weight checks.
    pub fn update_reanalyzed<F: AsRef<[f32]>, I>(
        &mut self,
        batch: &[&Sequence<'_, Sample<F, f64, I>>],
        labels: &SequenceLabels<Target>,
        weights: Option<&[f64]>,
    ) -> Result<f32, Error> {
        self.fit(batch, weights, Targets::Fresh(labels), |features| Turn {
            player: 0,
            features: features.as_ref(),
        })
    }

    /// Train sampled windows with one importance weight per draw.
    /// See [`Self::update_weighted_turns`] for the reduction and
    /// [`arbolearn::rl::training::PrioritizedTrainer::update_sequences`]
    /// for the corresponding sampler.
    ///
    /// # Errors
    ///
    /// As for [`Self::update`], plus the weight checks in [`Self::update_weighted_turns`].
    pub fn update_weighted<F: AsRef<[f32]>>(
        &mut self,
        batch: &[&Sequence<'_, Sample<F>>],
        weights: &[f64],
    ) -> Result<f32, Error> {
        self.fit(batch, Some(weights), Targets::Stored(|t| t), |features| {
            Turn {
                player: 0,
                features: features.as_ref(),
            }
        })
    }
}

impl<F: AsRef<[f32]>> Learner<Sequence<'_, Sample<F>>> for Trainer {
    type Report = f32;
    type Error = Error;
    fn update(&mut self, batch: &[&Sequence<'_, Sample<F>>]) -> Result<f32, Error> {
        Trainer::update(self, batch)
    }
}
