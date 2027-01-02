//! Prepare a new set of roots without repacking the recurrent layers.

use super::{Discrete, Error, Latent, Projections, Recurrent, State, Weights, parameters};
use crate::{Prediction, Table, table::size};
use arbolearn::utility::Utility;
use std::sync::Arc;

/// Frozen encoder, dynamics, and prediction head for a stream of decisions.
/// [`Self::prepare`] packs fresh roots while sharing the widened search layers.
/// A clone keeps the same snapshot identity and shares all parameter buffers.
#[derive(Clone)]
pub struct LatentNetwork<U = f64> {
    pub(crate) weights: Weights<U>,
    pub(crate) parameters: Arc<super::Parameters>,
    pub(crate) limit: Option<Projections>,
}

impl<U: Utility> LatentNetwork<U> {
    /// Pack dynamics and prediction weights once, skipping the observation encoder.
    ///
    /// # Errors
    ///
    /// Rejects a discount outside `[0, 1]` and arrays too large for the search kernel.
    pub fn new(weights: &Weights<U>, gamma: f64) -> Result<Self, Error> {
        if !(0.0..=1.).contains(&gamma) {
            return Err(Error::Config);
        }
        let shape = weights.shape();
        let [(i, o), _, _] = shape.layers();
        let p = weights
            .parameters()
            .get((i + 1) * o..)
            .ok_or(Error::Dimensions)?;
        let multi = U::PLAYERS > 1;
        size(p.len() + if multi { 3 } else { 1 }, 1)?;
        let sum = U::fixed_sum();
        if sum.is_some_and(|s| !multi || !s.is_finite()) {
            return Err(Error::Config);
        }
        let packed = if multi {
            super::turns::parameters(
                p,
                shape.hidden(),
                shape.actions(),
                shape.heads().legal.end,
                gamma,
                sum,
            )
        } else {
            parameters(p, shape.hidden(), gamma)
        };
        Ok(Self {
            weights: weights.clone(),
            parameters: Arc::new(packed),
            limit: (!multi).then_some(if gamma > 0. {
                Projections::Auto
            } else {
                Projections::Limit(0)
            }),
        })
    }

    /// The original snapshot for encoding new real observations.
    pub fn weights(&self) -> &Weights<U> {
        &self.weights
    }

    /// Set the single-player projection cache size per tree. Multiplayer
    /// batches use the general dynamics kernel and ignore this hint.
    #[must_use]
    pub fn with_projection_limit(mut self, limit: usize) -> Self {
        self.limit = self.limit.map(|_| Projections::Limit(limit));
        self
    }

    /// Prepare independent MCTS roots with the observed action masks. Empty
    /// masks are terminals. Imagined states use predicted actors and
    /// legal actions for multiple players, or all slots for one player.
    ///
    /// # Errors
    ///
    /// Rejects an empty batch, invalid masks, and states from other snapshots.
    pub fn prepare<'a>(
        &self,
        observations: impl IntoIterator<
            Item = &'a Discrete<State<U>, usize>,
            IntoIter: ExactSizeIterator,
        >,
    ) -> Result<Recurrent<Latent>, Error>
    where
        U: 'a,
    {
        let (table, initial) = inputs(&self.weights, observations.into_iter())?;
        Ok(
            Recurrent::from_inputs(table, initial, self.parameters.clone(), self.limit)
                .with_shared_roots(true),
        )
    }

    /// As [`Self::prepare`] with a single-precision tree and the original
    /// dynamics and state vectors.
    ///
    /// # Errors
    ///
    /// As for [`Self::prepare`] and [`Recurrent::into_f32`].
    pub fn prepare_f32<'a>(
        &self,
        observations: impl IntoIterator<
            Item = &'a Discrete<State<U>, usize>,
            IntoIter: ExactSizeIterator,
        >,
    ) -> Result<Recurrent<Latent, f32>, Error>
    where
        U: 'a,
    {
        self.prepare(observations)?.into_f32()
    }
}

pub(crate) fn inputs<'a, U: Utility + 'a>(
    weights: &Weights<U>,
    observations: impl ExactSizeIterator<Item = &'a Discrete<State<U>, usize>>,
) -> Result<(Table, Vec<f64>), Error> {
    let shape = weights.shape();
    let capacity = size(observations.len(), shape.hidden())?;
    let mut initial = Vec::with_capacity(capacity);
    let mut roots = Vec::with_capacity(observations.len());
    for (state, obs) in observations.enumerate() {
        let error = Error::Model { state };
        if !weights.owns(&obs.state) {
            return Err(error);
        }
        let mut priors = vec![None; shape.actions()];
        let mut value = U::zero();
        if !obs.actions.is_empty() {
            let p = obs.state.policy(&obs.actions).map_err(|_| error.clone())?;
            for (&slot, weight) in obs.actions.iter().zip(p) {
                *priors.get_mut(slot).ok_or_else(|| error.clone())? = Some(f64::from(weight));
            }
            value = obs.state.value();
        }
        initial.extend(obs.state.hidden().iter().copied().map(f64::from));
        roots.push(Prediction {
            state: (),
            player: usize::from(obs.state.player()),
            chance: false,
            value: (0..U::PLAYERS).map(|p| value.of(p)).collect(),
            priors,
        });
    }
    Ok((Table::predictions(&roots)?, initial))
}

#[test]
fn prepared_roots_share_only_the_frozen_parameters() {
    use arbolearn::rl::latent::Shape;
    let shape = Shape::new(1, 4, 2).unwrap();
    let weights = Weights::new(shape, vec![0.25; shape.parameters()]).unwrap();
    let network = LatentNetwork::new(&weights, 0.95).unwrap();
    let row = |x| Discrete::new(weights.encode(&[x], None).unwrap(), [1, 0]);
    let first = network.prepare(&[row(-0.5)]).unwrap();
    let second = network.clone().prepare(&[row(0.5)]).unwrap();
    assert!(Arc::ptr_eq(&first.parameters, &second.parameters));
    assert_ne!(first.initial, second.initial);
}
