//! Supervised policy improvement from sparse root targets. No behavior likelihood is needed.

use super::{ActorCritic, CategoricalPpo, Device, Error, Network, Ppo, PpoConfig, Rng, Update};
use crate::_loss::{categorical_regression, mean, mean_squared_error};
use crate::_network::{check_features, matrix};
use crate::planning::{POLICY_TOLERANCE, append_policy};
use arbolearn::rl::{Discrete, Transition, training::Learner};
use arbolearn::root::TrainingTargets;
use burn::tensor::{Bool, Tensor, TensorData};

#[cfg(all(feature = "cuda-graph", feature = "cube-adam", feature = "cube-loss"))]
pub(super) mod replay;

/// A candidate in the original Gaussian coordinates. Two distinct draws can have identical bounded actions in floating point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentAction<const D: usize>([f32; D]);

impl<const D: usize> LatentAction<D> {
    /// Construct from a finite sample before applying `tanh`. Keep this sample with its probability when saving a teacher distribution.
    pub fn new(latent: [f32; D]) -> Result<Self, Error> {
        if latent.iter().any(|x| !x.is_finite()) {
            return Err(Error::PolicyTarget);
        }
        Ok(Self(latent))
    }

    pub fn latent(self) -> [f32; D] {
        self.0
    }

    /// The control in `[-1, 1]^D`, before any environment-specific rescaling.
    pub fn action(self) -> [f32; D] {
        self.0.map(f32::tanh)
    }
}

/// A [`Learner`] for stored search labels. Borrowed from [`ActorCritic::distiller`]. Replay supplies the observations and root targets. The caller supplies the shuffle stream, which remains independent of replay sampling.
///
/// Each successful replay call draws [`Update::samples`] rows once. The distiller shuffles these rows each epoch and reports [`Update::steps`] optimizer steps. With default settings, 65 draws give four passes of two batches each, for eight steps and one completed replay call.
pub struct Distiller<'a, M, A> {
    agent: &'a mut ActorCritic<M, A>,
    rng: &'a mut Rng,
}

impl<M: Network, A> ActorCritic<M, A> {
    /// Pair each observation with the root policy and value in [`Transition::info`]. This uses [`Ppo::distill`] or [`CategoricalPpo::distill`], ignoring the executed action and subsequent reward. Continuous labels must retain [`LatentAction`] coordinates even if the environment sees bounded actions.
    ///
    /// On-policy PPO rollouts expire at the first optimizer step. Only search targets may be reused by this adapter.
    pub fn distiller<'a>(&'a mut self, rng: &'a mut Rng) -> Distiller<'a, M, A> {
        Distiller { agent: self, rng }
    }
}

type Labelled<O, X, R, A> = Transition<O, X, R, TrainingTargets<A>>;

impl<M: Network, S: AsRef<[f32]>, X, R, const D: usize> Learner<Labelled<S, X, R, LatentAction<D>>>
    for Distiller<'_, M, [f32; D]>
{
    type Report = Update;
    type Error = Error;

    fn update(&mut self, rows: &[&Labelled<S, X, R, LatentAction<D>>]) -> Result<Update, Error> {
        self.agent.distill(
            rows.iter().map(|row| (&row.observation, &row.info)),
            self.rng,
        )
    }
}

impl<M: Network, S: AsRef<[f32]>, X, R> Learner<Labelled<Discrete<S, usize>, X, R, usize>>
    for Distiller<'_, M, usize>
{
    type Report = Update;
    type Error = Error;

    fn update(
        &mut self,
        rows: &[&Labelled<Discrete<S, usize>, X, R, usize>],
    ) -> Result<Update, Error> {
        self.agent.distill(
            rows.iter().map(|row| (&row.observation, &row.info)),
            self.rng,
        )
    }
}

#[derive(Default)]
struct Labels<'a> {
    states: Vec<&'a [f32]>,
    policy: Vec<f32>,
    illegal: Option<Vec<bool>>,
    values: Vec<f32>,
}

impl<'a> Labels<'a> {
    fn append<C>(
        &mut self,
        inputs: usize,
        features: &'a [f32],
        target: &TrainingTargets<C>,
    ) -> Result<(), Error> {
        check_features(features, inputs)?;
        let value = target.value.ok_or(Error::ValueTarget)? as f32;
        if !value.is_finite() {
            return Err(Error::ValueTarget);
        }
        self.states.push(features);
        self.values.push(value);
        Ok(())
    }

    fn batch(
        &self,
        inputs: usize,
        width: usize,
        indices: &[usize],
        device: &Device,
    ) -> Result<Batch, Error> {
        let n = indices.len();
        let size = width.checked_mul(n).ok_or(Error::Dimensions)?;
        let mut features = Vec::with_capacity(n.checked_mul(inputs).ok_or(Error::Dimensions)?);
        let mut policy = Vec::with_capacity(size);
        let mut illegal = self.illegal.as_ref().map(|_| Vec::with_capacity(size));
        let mut values = Vec::with_capacity(n);
        for &i in indices {
            features.extend_from_slice(self.states.get(i).ok_or(Error::Dimensions)?);
            let range = i * width..(i + 1) * width;
            policy.extend_from_slice(self.policy.get(range.clone()).ok_or(Error::Dimensions)?);
            if let (Some(from), Some(to)) = (&self.illegal, &mut illegal) {
                to.extend_from_slice(from.get(range).ok_or(Error::Dimensions)?);
            }
            values.push(*self.values.get(i).ok_or(Error::Dimensions)?);
        }
        Ok(Batch {
            states: matrix(features, inputs, device),
            policy: matrix(policy, width, device),
            illegal: illegal
                .map(|mask| Tensor::from_data(TensorData::new(mask, [n, width]), device)),
            values: matrix(values, 1, device),
        })
    }
}

#[derive(Clone)]
struct Batch {
    states: Tensor<2>,
    policy: Tensor<2>,
    illegal: Option<Tensor<2, Bool>>,
    values: Tensor<2>,
}

impl Batch {
    fn loss(self, model: &impl Network, config: PpoConfig) -> Result<Tensor<1>, Error> {
        let (scores, values) = crate::_network::heads::actor_critic(model, self.states)?;
        if let Some(mask) = self.illegal {
            return Ok(categorical_regression(
                (scores, values),
                (self.policy, self.values),
                Some(mask),
                config.value_weight,
            ));
        }
        let actor = mean(
            ((scores - self.policy) / config.deviation)
                .square()
                .sum_dim(1)
                * 0.5,
        );
        Ok(actor + mean_squared_error(values, self.values) * config.value_weight)
    }
}

impl<M: Network, A> ActorCritic<M, A> {
    fn teach(&mut self, data: Labels<'_>, rng: &mut Rng) -> Result<Update, Error> {
        self.epochs(data.states.len(), rng, |agent, ids| {
            agent.teach_batch(&data, ids)
        })
    }

    fn teach_batch(&mut self, data: &Labels<'_>, ids: &[usize]) -> Result<f32, Error> {
        let config = self.config;
        let inputs = self.network.inputs();
        let width = self.network.outputs() - 1;
        self.eager(ids, config.learning_rate, |indices, device| {
            let batch = data.batch(inputs, width, indices, device)?;
            Ok(move |model: &M| batch.loss(model, config))
        })
    }
}

impl<M: Network, const D: usize> Ppo<M, D> {
    /// Train on search or reanalysis targets. Pair each observation with the complete `decision.info` from a planner using [`Self::policy`]. The executed action is irrelevant.
    ///
    /// With fixed deviation `σ`, the actor loss is `||location - E[latent]||² / (2σ²)`. It has the same gradient as the expected negative log likelihood of the samples. The omitted variance and transform terms are constant during the fit. The critic regresses to the root value with `value_weight`. Shuffling, epochs, batch size, replicas and Adam state are shared with [`Self::update`]. Collect fresh PPO data after either kind of update.
    ///
    /// # Errors
    ///
    /// Validates all observations, target masses, and values before shuffling. The input must contain a decision. A numerical failure during training can leave earlier steps in effect.
    pub fn distill<'a, S: AsRef<[f32]> + 'a>(
        &mut self,
        rows: impl IntoIterator<Item = (&'a S, &'a TrainingTargets<LatentAction<D>>)>,
        rng: &mut Rng,
    ) -> Result<Update, Error> {
        self.teach(self.labels(rows)?, rng)
    }

    fn labels<'a, S: AsRef<[f32]> + 'a>(
        &self,
        rows: impl IntoIterator<Item = (&'a S, &'a TrainingTargets<LatentAction<D>>)>,
    ) -> Result<Labels<'a>, Error> {
        let mut data = Labels::default();
        for (state, target) in rows {
            data.append(self.network.inputs(), state.as_ref(), target)?;
            let mass = target
                .policy_mass_with_tolerance(POLICY_TOLERANCE)
                .map_err(|_| Error::PolicyTarget)?;
            let mut mean = [0.; D];
            for &(action, p) in &target.policy {
                for (mu, z) in mean.iter_mut().zip(action.latent()) {
                    *mu += p * f64::from(z);
                }
            }
            data.policy.extend(mean.map(|x| (x / mass) as f32));
        }
        Ok(data)
    }
}

impl<M: Network> CategoricalPpo<M> {
    /// Fit masked cross entropy to a sparse teacher distribution and the critic to its value. Slot labels are absolute action indices. Sum the masses of repeated proposals and keep unvisited legal actions in the softmax denominator.
    ///
    /// Uses the epochs, batch size, value weight, replicas and Adam state of [`Self::update`]. Collect fresh PPO data after the first optimizer step. Search targets can be reused.
    ///
    /// # Errors
    ///
    /// Rejects empty input, invalid features, masks, probabilities, illegal mass, or missing values before shuffling. A numerical failure during training can leave earlier steps in effect.
    pub fn distill<'a, S: AsRef<[f32]> + 'a>(
        &mut self,
        rows: impl IntoIterator<Item = (&'a Discrete<S, usize>, &'a TrainingTargets<usize>)>,
        rng: &mut Rng,
    ) -> Result<Update, Error> {
        self.teach(self.labels(rows)?, rng)
    }

    fn labels<'a, S: AsRef<[f32]> + 'a>(
        &self,
        rows: impl IntoIterator<Item = (&'a Discrete<S, usize>, &'a TrainingTargets<usize>)>,
    ) -> Result<Labels<'a>, Error> {
        let mut data = Labels::default();
        let width = self.network.outputs() - 1;
        let mut dense = vec![0.; width];
        let mut mask = vec![false; width];
        for (state, target) in rows {
            data.append(self.network.inputs(), state.state.as_ref(), target)?;
            target
                .write_policy_with_tolerance(&mut dense, |_, &slot| Some(slot), POLICY_TOLERANCE)
                .map_err(|e| match e {
                    arbolearn::root::Error::Dimensions => Error::ActionSlot,
                    _ => Error::PolicyTarget,
                })?;
            append_policy(&state.actions, &dense, &mut mask, &mut data.policy)?;
            data.illegal
                .get_or_insert_with(Vec::new)
                .extend_from_slice(&mask);
        }
        Ok(data)
    }
}
