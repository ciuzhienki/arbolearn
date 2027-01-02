//! Composable transformations around a real environment. Import [`EnvExt`] to chain them. Each wrapper owns its inner task. Inspect `inner` to compute metrics from the original state.
//!
//! `map_observation` changes every observation, including the last one before a reset. `map_action` leaves the policy's action in replay. `map_reward` changes the training signal and the reward that evaluation reports. Use a separate unmodified environment to measure the original reward.

mod _policy;
pub(in crate::rl) use _policy::mapped_batch;
pub use _policy::{MapError, MappedPolicy};

use super::{Env, Step, returns};
use crate::rng::Rng;
use crate::utility::{Continuation, Utility};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::num::NonZeroUsize;

#[cfg(test)]
mod _tests;

/// Convenient adapters available on every [`Env`].
pub trait EnvExt: Env + Sized {
    /// Choose the initial state with a custom reset function. Steps, rewards, and boundaries still come from the same environment. The function must leave the environment ready for the first action matching the returned observation. Place stateful wrappers such as [`Self::with_memory`] *outside* this one.
    ///
    /// For paired evaluation, draw from the supplied reset stream and avoid depending on how long the previous episode lasted.
    fn reset_with<F>(self, reset: F) -> ResetWith<Self, F>
    where
        F: FnMut(&mut Self, &mut Rng) -> Result<Self::Observation, Self::Error>,
    {
        ResetWith { inner: self, reset }
    }

    /// Apply a transform at reset and on every step. Use a separate wrapper per environment.
    fn map_observation<O, F: FnMut(Self::Observation) -> O>(
        self,
        map: F,
    ) -> MapObservation<Self, F> {
        MapObservation { inner: self, map }
    }

    /// Fold each new observation into per-environment memory. On reset the memory returns to `initial` and the previous action and reward are absent.
    /// Keep episode state in the supplied memory so the same encoder also works for truncated episodes and independent batch lanes.
    ///
    /// ```
    /// use arbolearn::rl::{Env,EnvExt};
    /// fn deltas<E: Env<Observation=f64>>(env: E) -> impl Env<Observation=f64> {
    ///     env.with_memory(None, |previous, _, x| {
    ///         let change = x - previous.unwrap_or(x);
    ///         *previous = Some(x);
    ///         change
    ///     })
    /// }
    /// ```
    fn with_memory<M: Clone, O, F>(self, initial: M, encode: F) -> WithMemory<Self, M, F>
    where
        F: FnMut(&mut M, Option<(&Self::Action, &Self::Reward)>, Self::Observation) -> O,
    {
        WithMemory {
            inner: self,
            memory: initial.clone(),
            initial,
            encode,
        }
    }

    /// Convert policy actions to the environment's units or representation. Only the converted value reaches the wrapped task.
    fn map_action<A, F: FnMut(&A) -> Self::Action>(self, map: F) -> MapAction<Self, A, F> {
        MapAction {
            inner: self,
            map,
            input: PhantomData,
        }
    }

    /// Change the reward type or scale without changing discounts or episode boundaries.
    fn map_reward<R, F: FnMut(Self::Reward) -> R>(self, map: F) -> MapReward<Self, F> {
        MapReward { inner: self, map }
    }

    /// Shift each return by the negative potential of its initial observation. Use the learner's `gamma` and a fixed finite potential in reward units. At a time limit bootstrap with the original value minus the potential of the final observation. Evaluate raw rewards on an unmodified environment.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite discount or a discount outside `[0, 1]`.
    fn shape_reward<F>(
        self,
        gamma: f64,
        potential: F,
    ) -> Result<ShapedRewards<Self, F>, returns::Error>
    where
        Self::Reward: Utility,
        F: Fn(&Self::Observation) -> Self::Reward,
    {
        returns::discount(gamma)?;
        Ok(ShapedRewards {
            inner: self,
            current: Self::Reward::zero(),
            gamma,
            potential,
        })
    }

    /// Expose the last `depth` observations in chronological order. At reset the initial observation fills the window. Large frames can use shared storage such as [`std::sync::Arc`].
    fn stack(self, depth: NonZeroUsize) -> FrameStack<Self>
    where
        Self::Observation: Clone,
    {
        FrameStack {
            inner: self,
            depth,
            frames: VecDeque::new(),
        }
    }

    /// Apply the same action up to `count` times, stopping immediately at a boundary. The action must stay legal while it repeats. Put a stack outside this wrapper for one frame per decision, inside it for one per environment step.
    ///
    /// Evaluation counts one decision and sums the actual rewards without discounting. Place a reward transformation inside `repeat` to score each inner step, or outside to score the transformed decision reward.
    ///
    /// Pass the learner discount `gamma` per inner step. The returned reward already discounts the internal rewards. The outer learner applies one more `gamma` to [`Step::continuation`] as usual. Use `1.0` to sum undiscounted rewards in tasks with unit discount. A runner's time limit counts outer decisions.
    ///
    /// # Errors
    ///
    /// Rejects a non-finite discount or one outside `[0,1]`.
    fn repeat(self, count: NonZeroUsize, gamma: f64) -> Result<Repeat<Self>, returns::Error>
    where
        Self::Reward: Utility,
    {
        returns::discount(gamma)?;
        Ok(Repeat {
            inner: self,
            last: None,
            count,
            gamma,
        })
    }
}

impl<E: Env> EnvExt for E {}

/// An environment with a custom initial state distribution.
/// See [`EnvExt::reset_with`].
#[derive(Clone, Debug)]
pub struct ResetWith<E, F> {
    pub inner: E,
    reset: F,
}

impl<E: Env, F> Env for ResetWith<E, F>
where
    F: FnMut(&mut E, &mut Rng) -> Result<E::Observation, E::Error>,
{
    type Observation = E::Observation;
    type Action = E::Action;
    type Reward = E::Reward;
    type Error = E::Error;

    fn step_reward_sum(&self) -> Option<Continuation<Self::Reward>> {
        self.inner.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        (self.reset)(&mut self.inner, rng)
    }

    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, Self::Reward>, Self::Error> {
        self.inner.step(action, rng)
    }
}

/// An environment with a different observation type.
#[derive(Clone, Debug)]
pub struct MapObservation<E, F> {
    pub inner: E,
    map: F,
}

impl<E: Env, O, F: FnMut(E::Observation) -> O> Env for MapObservation<E, F> {
    type Observation = O;
    type Action = E::Action;
    type Reward = E::Reward;
    type Error = E::Error;

    fn step_reward_sum(&self) -> Option<Continuation<Self::Reward>> {
        self.inner.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<O, Self::Error> {
        self.inner.reset(rng).map(&mut self.map)
    }

    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<O, Self::Reward>, Self::Error> {
        let row = self.inner.step(action, rng)?;
        Ok(row.map_observation(&mut self.map))
    }
}

/// A stateful observation encoder. See [`EnvExt::with_memory`].
#[derive(Clone, Debug)]
pub struct WithMemory<E, M, F> {
    pub inner: E,
    /// Save this alongside the wrapped environment when resuming within an episode.
    pub memory: M,
    initial: M,
    encode: F,
}

impl<E: Env, M: Clone, F, O> Env for WithMemory<E, M, F>
where
    F: FnMut(&mut M, Option<(&E::Action, &E::Reward)>, E::Observation) -> O,
{
    type Observation = O;
    type Action = E::Action;
    type Reward = E::Reward;
    type Error = E::Error;

    fn step_reward_sum(&self) -> Option<Continuation<Self::Reward>> {
        self.inner.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<O, Self::Error> {
        let obs = self.inner.reset(rng)?;
        self.memory.clone_from(&self.initial);
        Ok((self.encode)(&mut self.memory, None, obs))
    }

    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<O, Self::Reward>, Self::Error> {
        let row = self.inner.step(action, rng)?;
        let observation = (self.encode)(
            &mut self.memory,
            Some((action, &row.reward)),
            row.observation,
        );
        Ok(Step {
            observation,
            reward: row.reward,
            discount: row.discount,
            end: row.end,
        })
    }
}

/// Convert a borrowed policy action into one action of the wrapped environment.
#[derive(Clone, Debug)]
pub struct MapAction<E, A, F> {
    pub inner: E,
    map: F,
    input: PhantomData<fn(&A)>,
}

impl<E: Env, A, F: FnMut(&A) -> E::Action> Env for MapAction<E, A, F> {
    type Observation = E::Observation;
    type Action = A;
    type Reward = E::Reward;
    type Error = E::Error;

    fn step_reward_sum(&self) -> Option<Continuation<Self::Reward>> {
        self.inner.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.inner.reset(rng)
    }

    fn step(
        &mut self,
        action: &A,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, Self::Reward>, Self::Error> {
        self.inner.step(&(self.map)(action), rng)
    }
}

/// An environment with a different reward type.
#[derive(Clone, Debug)]
pub struct MapReward<E, F> {
    pub inner: E,
    map: F,
}

impl<E: Env, R, F: FnMut(E::Reward) -> R> Env for MapReward<E, F> {
    type Observation = E::Observation;
    type Action = E::Action;
    type Reward = R;
    type Error = E::Error;

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.inner.reset(rng)
    }

    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, R>, Self::Error> {
        let row = self.inner.step(action, rng)?;
        Ok(row.map_reward(&mut self.map))
    }
}

/// Potential-based reward shaping. Call `reset` first or restore `current` along with the wrapped task. See [`EnvExt::shape_reward`].
#[derive(Clone, Debug)]
pub struct ShapedRewards<E: Env, F> {
    pub inner: E,
    /// The potential of the pending observation.
    pub current: E::Reward,
    gamma: f64,
    potential: F,
}

impl<E: Env, F: Fn(&E::Observation) -> E::Reward> Env for ShapedRewards<E, F>
where
    E::Reward: Utility,
{
    type Observation = E::Observation;
    type Action = E::Action;
    type Reward = E::Reward;
    type Error = E::Error;

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        let obs = self.inner.reset(rng)?;
        self.current = (self.potential)(&obs);
        Ok(obs)
    }

    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, Self::Reward>, Self::Error> {
        let mut step = self.inner.step(action, rng)?;
        let next = if step.end == super::End::Terminated {
            Self::Reward::zero()
        } else {
            (self.potential)(&step.observation)
        };
        step.reward = step.backup(self.gamma).td_error(self.current, next);
        self.current = next;
        Ok(step)
    }
}

/// A fixed-length history of observations, oldest first. A reset discards the entire previous history.
#[derive(Clone, Debug)]
pub struct FrameStack<E: Env> {
    pub inner: E,
    depth: NonZeroUsize,
    frames: VecDeque<E::Observation>,
}

impl<E: Env> FrameStack<E> {
    /// The frames kept by the wrapper, oldest first. Empty before the first successful reset.
    pub fn history(&self) -> impl ExactSizeIterator<Item = &E::Observation> {
        self.frames.iter()
    }

    /// Resume mid-episode with the matching inner environment and saved frames. The nonempty frame count sets the history length. Use [`EnvExt::stack`] for a fresh episode.
    pub fn from_history(
        inner: E,
        frames: impl IntoIterator<Item = E::Observation>,
    ) -> Option<Self> {
        let frames: VecDeque<_> = frames.into_iter().collect();
        let depth = NonZeroUsize::new(frames.len())?;
        Some(Self {
            inner,
            depth,
            frames,
        })
    }
}

impl<E: Env<Observation: Clone>> Env for FrameStack<E> {
    type Observation = Vec<E::Observation>;
    type Action = E::Action;
    type Reward = E::Reward;
    type Error = E::Error;

    fn step_reward_sum(&self) -> Option<Continuation<Self::Reward>> {
        self.inner.step_reward_sum()
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.frames.clear();
        let first = self.inner.reset(rng)?;
        self.frames.resize(self.depth.get(), first);
        Ok(self.frames.iter().cloned().collect())
    }

    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, Self::Reward>, Self::Error> {
        let row = self.inner.step(action, rng)?;
        Ok(row.map_observation(|observation| {
            self.frames.pop_front();
            self.frames.push_back(observation);
            self.frames.iter().cloned().collect()
        }))
    }
}

/// A repeated action failed. As with any step error, discard the episode before retrying.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RepeatError<E> {
    Environment(E),
    Return(returns::Error),
}

impl<E: std::fmt::Debug> std::fmt::Display for RepeatError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Environment(e) => write!(f, "wrapped environment failed ({e:?})"),
            Self::Return(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl<E: std::fmt::Debug> std::error::Error for RepeatError<E> {}

/// Hold an action over multiple real steps. Each returned observation is the last one actually reached. Both the discounted reward and the undiscounted sum must stay finite.
#[derive(Clone, Debug)]
pub struct Repeat<E: Env> {
    pub inner: E,
    last: Option<Continuation<E::Reward>>,
    count: NonZeroUsize,
    gamma: f64,
}

impl<E: Env<Reward: Utility>> Env for Repeat<E> {
    type Observation = E::Observation;
    type Action = E::Action;
    type Reward = E::Reward;
    type Error = RepeatError<E::Error>;

    fn step_reward_sum(&self) -> Option<Continuation<Self::Reward>> {
        self.last
    }

    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.last = None;
        self.inner.reset(rng).map_err(RepeatError::Environment)
    }

    fn step(
        &mut self,
        action: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation, Self::Reward>, Self::Error> {
        self.last = None;
        let mut path = super::options::Segment::new(self.gamma);
        let mut remaining = self.count.get();
        loop {
            let row = self
                .inner
                .step(action, rng)
                .map_err(RepeatError::Environment)?;
            path.push(&row, row.score(&self.inner))
                .map_err(RepeatError::Return)?;
            remaining -= 1;
            if row.end.done() || remaining == 0 {
                self.last = Some(path.raw);
                return Ok(path.finish(row.observation, row.end));
            }
        }
    }
}
