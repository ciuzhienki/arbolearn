//! Recurrent state estimation and planning with frozen weights, without a tensor runtime.
//!
//! The observation encoder reads the previous state, current features, previous action, and previous reward. The dynamics predict the next state from the current state and a proposed action alone. Both use a tanh layer. An optional gate lets the encoder retain part of its last state. A shared linear head predicts policy logits, a value and one reward per player, and a continuation logit per action. Multiplayer models also predict the next actor and legal moves at each imagined state.
//!
//! The optional `arbolearn-burn` learner trains this layout. A snapshot is immutable. Start a new history when changing weights. Latent vectors from two different fits need not use the same coordinates.

use super::{Discrete, Policy};
use crate::rng::Rng;
use crate::utility::{Player, Utility};
use std::sync::Arc;

mod _batch;
pub use _batch::Frame;
mod _observations;
pub use _observations::{Encoded, ObservationError};
#[cfg(feature = "search")]
mod _model;
#[cfg(feature = "search")]
pub use _model::Dynamics;
#[cfg(test)]
mod _tests;
#[cfg(test)]
mod _turn_tests;

/// Invalid parameters or inputs to a frozen recurrent model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Dimensions,
    NonFinite,
    Action,
    Discount,
    Snapshot,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Dimensions => "invalid model, feature, or hidden state dimensions",
            Self::NonFinite => "nonfinite parameters, features, rewards, or predictions",
            Self::Action => "missing, repeated, or out-of-range action slot",
            Self::Snapshot => "rebuild the observed history after changing weights",
            Self::Discount => "expected a finite discount from zero to one",
        })
    }
}

impl std::error::Error for Error {}

mod _shape;
pub use _shape::{Heads, Shape};

/// Real observation with its known actor in fixed player coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Turn<F> {
    pub player: Player,
    pub features: F,
}

impl<F: AsRef<[f32]>> Turn<F> {
    /// Borrow the features without copying the observation.
    pub fn view(&self) -> Turn<&[f32]> {
        Turn {
            player: self.player,
            features: self.features.as_ref(),
        }
    }
}

// Identify an immutable snapshot without retaining the entire network in each old state.
#[derive(Clone, Debug)]
struct Origin(Arc<()>);

impl PartialEq for Origin {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Hidden coordinates and predictions for a real history or an imagined path.
/// Cloning only shares an immutable buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct State<U = f64> {
    shape: Shape<U>,
    observed_player: Option<Player>,
    origin: Origin,
    data: Arc<[f32]>,
}

impl<U: Utility> State<U> {
    pub fn hidden(&self) -> &[f32] {
        self.data.split_at(self.shape.hidden).0
    }

    /// Unnormalized model outputs in [head order](Shape::heads).
    pub fn outputs(&self) -> &[f32] {
        self.data.split_at(self.shape.hidden).1
    }

    /// The current predicted return in fixed player coordinates.
    pub fn value(&self) -> U {
        self.vector(self.shape.actions)
    }

    #[allow(clippy::indexing_slicing)]
    fn vector(&self, offset: usize) -> U {
        // Each head has one score for each player.
        U::from_estimates(|p| f64::from(self.outputs()[offset + usize::from(p)]))
    }

    /// The real actor at an observation and the model's actor after an
    /// imagined transition. Resolve equal logits in slot order.
    pub fn player(&self) -> Player {
        self.observed_player.unwrap_or_else(|| {
            let scores = self
                .outputs()
                .get(self.shape.heads().actor)
                .unwrap_or_default();
            argmax(scores) as Player
        })
    }

    /// Predicted support at an imagined decision. Retain all slots with
    /// nonnegative logits. If all fall below threshold retain the most
    /// likely slot. A task's continuation is learned separately.
    /// At a real root the supplied actions always take precedence.
    pub fn predicted_actions(&self) -> Vec<usize> {
        let scores = self
            .outputs()
            .get(self.shape.heads().legal)
            .unwrap_or_default();
        if scores.is_empty() {
            return (0..self.shape.actions).collect();
        }
        let mut actions = scores
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| (x >= 0.).then_some(i))
            .collect::<Vec<_>>();
        if actions.is_empty() {
            actions.push(argmax(scores));
        }
        actions
    }

    /// Probabilities in the order of the supplied legal actions. Illegal logits never enter the normalizer.
    ///
    /// # Errors
    ///
    /// Rejects missing, repeated, or out-of-range actions.
    pub fn policy(&self, legal: &[usize]) -> Result<Vec<f32>, Error> {
        let mut result = Vec::with_capacity(legal.len().min(self.shape.actions));
        for logit in self.legal_logits(legal)? {
            result.push(logit?);
        }
        crate::root::softmax_priors(&mut result).map_err(|_| Error::NonFinite)?;
        Ok(result)
    }

    // An f32 softmax can turn distinct logits into the same probability.
    // Select on the original scores, validating even the slots after the winner.
    fn greedy_slot(&self, legal: &[usize]) -> Result<usize, Error> {
        let scores = self
            .legal_logits(legal)?
            .enumerate()
            .map(|(i, x)| x.map(|v| (i, v)));
        crate::root::try_first_max(scores)?
            .map(|(i, _)| i)
            .ok_or(Error::Action)
    }

    fn legal_logits<'a>(
        &'a self,
        legal: &'a [usize],
    ) -> Result<impl Iterator<Item = Result<f32, Error>> + 'a, Error> {
        let (logits, _) = self.outputs().split_at(self.shape.actions);
        if legal.is_empty() || legal.len() > logits.len() {
            return Err(Error::Action);
        }
        // Keep the common small action heads allocation-free on a greedy rollout.
        let mut inline = [false; 64];
        let mut rest = vec![false; logits.len().saturating_sub(inline.len())];
        Ok(legal.iter().map(move |&slot| {
            let logit = *logits.get(slot).ok_or(Error::Action)?;
            let used = if slot < inline.len() {
                inline.get_mut(slot)
            } else {
                rest.get_mut(slot - inline.len())
            }
            .ok_or(Error::Action)?;
            if std::mem::replace(used, true) {
                return Err(Error::Action);
            }
            logit.is_finite().then_some(logit).ok_or(Error::NonFinite)
        }))
    }

    /// Predicted reward and task continuation for a proposed action, before applying the learner's discount.
    ///
    /// # Errors
    ///
    /// Rejects unknown action slots.
    pub fn outcome(&self, action: usize) -> Result<(U, f64), Error> {
        if action >= self.shape.actions {
            return Err(Error::Action);
        }
        let heads = self.shape.heads();
        let reward = self.vector(heads.reward.start + action * heads.value.len());
        let logit = f64::from(
            *self
                .outputs()
                .get(heads.continuation.start + action)
                .ok_or(Error::Action)?,
        );
        Ok((reward, 1. / (1. + (-logit).exp())))
    }
}

fn argmax(scores: &[f32]) -> usize {
    crate::root::first_max(scores.iter().copied()).map_or(0, |(i, _)| i)
}

mod _policy;
pub use _policy::{Greedy, Prior};

/// Frozen parameters. The same model can encode observations in several environments and evaluate simulated paths concurrently.
#[derive(Clone, Debug)]
pub struct Weights<U = f64> {
    shape: Shape<U>,
    origin: Origin,
    data: Arc<[f32]>,
}

// Input rows followed by one bias row. Zero inputs include padding and all unselected action slots.
fn affine(
    weights: &[f32],
    input: impl Iterator<Item = f32>,
    output: &mut [f32],
) -> Result<(), Error> {
    let (matrix, bias) = weights.split_at(weights.len() - output.len());
    output.copy_from_slice(bias);
    accumulate(matrix, input, output)
}

fn accumulate(
    matrix: &[f32],
    input: impl Iterator<Item = f32>,
    output: &mut [f32],
) -> Result<(), Error> {
    for (x, row) in input.zip(matrix.chunks_exact(output.len())) {
        if x != 0. {
            for (y, &w) in output.iter_mut().zip(row) {
                *y += x * w;
            }
        }
    }
    if output.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

impl<U: Utility> Weights<U> {
    /// Each of the three [layers](Shape::layers) stores its row-major `[input, output]`
    /// matrix followed by its bias. Actions use one-hot encoding.
    ///
    /// # Errors
    ///
    /// The length must equal [`Shape::parameters`] and every parameter must be finite.
    pub fn new(shape: Shape<U>, data: Vec<f32>) -> Result<Self, Error> {
        Self::check_parameters(shape, &data)?;
        Ok(Self::from_valid(shape, data.into()))
    }

    /// Copy a borrowed parameter buffer directly into an immutable snapshot.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions and non-finite values as in [`Self::new`].
    pub fn from_slice(shape: Shape<U>, data: &[f32]) -> Result<Self, Error> {
        Self::check_parameters(shape, data)?;
        Ok(Self::from_valid(shape, Arc::from(data)))
    }

    fn check_parameters(shape: Shape<U>, data: &[f32]) -> Result<(), Error> {
        if data.len() != shape.parameters() {
            return Err(Error::Dimensions);
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    fn from_valid(shape: Shape<U>, data: Arc<[f32]>) -> Self {
        Self {
            origin: Origin(Arc::new(())),
            shape,
            data,
        }
    }

    pub fn shape(&self) -> Shape<U> {
        self.shape
    }

    pub fn parameters(&self) -> &[f32] {
        &self.data
    }

    /// Check that a state belongs to this snapshot. Cloning the weights preserves their identity.
    pub fn owns(&self, state: &State<U>) -> bool {
        self.origin == state.origin
    }

    fn predict(
        &self,
        previous: Option<&[f32]>,
        input: impl Iterator<Item = f32>,
    ) -> Result<State<U>, Error> {
        let shape = self.shape;
        let [(i, encoded), (j, h), (_, out)] = shape.layers();
        let (encoder, rest) = self.data.split_at((i + 1) * encoded);
        let (dynamics, head) = rest.split_at((j + 1) * h);
        let (layer, width) = if previous.is_some() {
            // At reset the hidden vector is all zeros. Skip its input rows.
            let skip = if previous.is_some_and(<[f32]>::is_empty) {
                h * encoded
            } else {
                0
            };
            (encoder.split_at(skip).1, encoded)
        } else {
            (dynamics, h)
        };
        let mut data = vec![0.; (h + out).max(width)];
        affine(layer, input, data.split_at_mut(width).0)?;
        self.finish(data, previous, width, head)
    }

    fn finish(
        &self,
        mut data: Vec<f32>,
        previous: Option<&[f32]>,
        width: usize,
        head: &[f32],
    ) -> Result<State<U>, Error> {
        let shape = self.shape;
        let h = shape.hidden;
        let [_, _, (_, out)] = shape.layers();
        let (hidden, aux) = data.split_at_mut(h);
        if width > h {
            let old = previous
                .unwrap_or_default()
                .iter()
                .copied()
                .chain(std::iter::repeat(0.));
            for ((x, logit), carry) in hidden.iter_mut().zip(aux).zip(old) {
                let gate = 1. / (1. + (1. - *logit).exp());
                *x = carry + gate * (x.tanh() - carry);
            }
        } else if U::PLAYERS > 1 && previous.is_none() {
            // An imagined actor or mask may depend on a single bit.
            // Match the packed model's activation before the f32 head.
            for x in hidden.iter_mut() {
                *x = f64::from(*x).tanh() as f32;
            }
        } else {
            for x in hidden.iter_mut() {
                *x = x.tanh();
            }
        }
        data.truncate(h + out);
        let (hidden, scores) = data.split_at_mut(h);
        affine(head, hidden.iter().copied(), scores)?;
        Ok(State {
            shape,
            observed_player: None,
            origin: self.origin.clone(),
            data: data.into(),
        })
    }

    /// Encode a real observation, including the known actor. The input
    /// order after the old hidden state is features, previous one-hot
    /// action, previous reward coordinates and (for multiplayer models)
    /// a one-hot actor. At reset both feedback fields are zero.
    ///
    /// # Errors
    ///
    /// Rejects invalid actors, shapes, slots, features, rewards, snapshots
    /// and numerical overflow.
    pub fn encode_turn(
        &self,
        turn: Turn<&[f32]>,
        previous: Option<(&State<U>, usize, U)>,
    ) -> Result<State<U>, Error> {
        if turn.player >= U::PLAYERS {
            return Err(Error::Dimensions);
        }
        let frame = Frame {
            features: turn.features,
            previous,
        };
        frame.validate(self)?;
        let hidden = frame.hidden();
        let input = hidden
            .iter()
            .copied()
            .chain(frame.tail(self.shape, turn.player));
        let mut state = self.predict(Some(hidden), input)?;
        if U::PLAYERS > 1 {
            state.observed_player = Some(turn.player);
        }
        Ok(state)
    }

    /// Predict a successor without reading any real observations.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent dimensions, unknown actions, or numerical overflow.
    pub fn imagine(&self, state: &State<U>, action: usize) -> Result<State<U>, Error> {
        if !self.owns(state) {
            return Err(Error::Snapshot);
        }
        if action >= self.shape.actions {
            return Err(Error::Action);
        }
        self.predict(
            None,
            state
                .hidden()
                .iter()
                .copied()
                .chain((0..self.shape.actions).map(|i| f32::from(i == action))),
        )
    }
}

impl Weights {
    /// Encode the next real frame. Use `None` at reset. Otherwise supply the previous encoded state, the actual action, and the observed reward.
    ///
    /// # Errors
    ///
    /// Rejects invalid shapes, slots, features, rewards, or numerical overflow.
    pub fn encode(
        &self,
        features: &[f32],
        previous: Option<(&State, usize, f64)>,
    ) -> Result<State, Error> {
        self.encode_turn(
            Turn {
                player: 0,
                features,
            },
            previous,
        )
    }
}
