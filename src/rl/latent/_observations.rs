//! Keep one memory per real environment, isolated from imagined transitions.

use super::{Discrete, Error, Rng, State, Turn, Utility, Weights};
use crate::rl::{Env, Step};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservationError<E> {
    Environment(E),
    Encoder(Error),
    ResetRequired,
}

impl<E: std::fmt::Debug> std::fmt::Display for ObservationError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Environment(e) => write!(f, "environment error ({e:?})"),
            Self::Encoder(e) => e.fmt(f),
            Self::ResetRequired => f.write_str("reset before encoding another step"),
        }
    }
}
impl<E: std::fmt::Debug> std::error::Error for ObservationError<E> {}

/// Real observations with a recurrent state attached. Keep the original stream for training. A different set of weights can encode that stream afresh.
#[derive(Clone, Debug)]
pub struct Encoded<E: Env, U = f64> {
    pub inner: E,
    weights: Weights<U>,
    previous: Option<State<U>>,
    decode: fn(&E::Observation) -> Turn<&[f32]>,
}

impl Weights {
    /// Give the same observation history to a direct policy, one-step inference, or a planner. A failed step must be followed by a reset.
    pub fn environment<E, F: AsRef<[f32]>>(&self, env: E) -> Encoded<E>
    where
        E: Env<Observation = Discrete<F, usize>, Action = usize, Reward = f64>,
    {
        Encoded {
            inner: env,
            weights: self.clone(),
            previous: None,
            decode: |obs| Turn {
                player: 0,
                features: obs.state.as_ref(),
            },
        }
    }
}

impl<U: Utility> Weights<U> {
    /// Encode the real actor, observations and rewards for an environment
    /// with a known player at every turn. Keep one history per environment.
    pub fn turn_environment<E, F: AsRef<[f32]>>(&self, env: E) -> Encoded<E, U>
    where
        E: Env<Observation = Discrete<Turn<F>, usize>, Action = usize, Reward = U>,
    {
        Encoded {
            inner: env,
            weights: self.clone(),
            previous: None,
            decode: |obs| obs.state.view(),
        }
    }
}

impl<E, F, U: Utility> Env for Encoded<E, U>
where
    E: Env<Observation = Discrete<F, usize>, Action = usize, Reward = U>,
{
    type Observation = Discrete<State<U>, usize>;
    type Action = usize;
    type Reward = U;
    type Error = ObservationError<E::Error>;

    fn step_reward_sum(&self) -> Option<crate::utility::Continuation<U>> {
        self.inner.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.previous = None;
        let obs = self
            .inner
            .reset(rng)
            .map_err(ObservationError::Environment)?;
        let state = self
            .weights
            .encode_turn((self.decode)(&obs), None)
            .map_err(ObservationError::Encoder)?;
        self.previous = Some(state.clone());
        Ok(Discrete::new(state, obs.actions))
    }

    fn step(
        &mut self,
        action: &usize,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, U>, Self::Error> {
        let previous = self
            .previous
            .take()
            .ok_or(ObservationError::ResetRequired)?;
        let row = self
            .inner
            .step(action, rng)
            .map_err(ObservationError::Environment)?;
        let state = self
            .weights
            .encode_turn(
                (self.decode)(&row.observation),
                Some((&previous, *action, row.reward)),
            )
            .map_err(ObservationError::Encoder)?;
        if !row.end.done() {
            self.previous = Some(state.clone());
        }
        Ok(row.map_observation(|obs| Discrete::new(state, obs.actions)))
    }
}
