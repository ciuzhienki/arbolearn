//! Interaction with independent streams for resets, environment dynamics, and action selection.

use super::state::{ResumeError, RunnerState, stream};
use super::{Decision, End, Env, Policy, Step, Transition};
use crate::rng::Rng;
use crate::utility::{Continuation, Utility};
use std::num::NonZeroUsize;

mod _batch;
#[cfg(feature = "search")]
pub(super) use _batch::reanalyze_with_costs;
pub use _batch::{
    BatchError, BatchInput, BatchPolicy, BatchSample, PerLane, PoolError, RunnerPool, WorkerError,
    collect_batch, collect_batch_with, reanalyze, reanalyze_in_batches, step_batch,
};
pub(super) use _batch::{reanalyze_indexed, step_indexed};

#[cfg(test)]
mod _tests;

/// One training row from a particular environment and policy.
pub type Sample<E, P> = Transition<
    <E as Env>::Observation,
    <E as Env>::Action,
    <E as Env>::Reward,
    <P as Policy<<E as Env>::Observation>>::Info,
>;

type Experience<E, I> =
    Transition<<E as Env>::Observation, <E as Env>::Action, <E as Env>::Reward, I>;

type Next<E> = Step<<E as Env>::Observation, <E as Env>::Reward>;
type ScoredStep<E> = (Continuation<<E as Env>::Reward>, Option<Next<E>>);

// A decision can describe a pair of actions. Commit the stream only when this environment takes an action.
pub(super) type Proposal<E, P> = (
    <E as Env>::Observation,
    Decision<
        <P as Policy<<E as Env>::Observation>>::Action,
        <P as Policy<<E as Env>::Observation>>::Info,
    >,
    Rng,
);

/// A failed interaction. Policy failures leave the current observation open for a retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunError<E, P> {
    /// Environment initialization failed.
    Reset(E),
    /// No action was taken.
    Policy(P),
    /// The environment failed during a step. The next call starts a fresh episode.
    Step(E),
    /// The environment returned a discount outside `[0, 1]`. The episode was discarded.
    InvalidDiscount,
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::fmt::Display for RunError<E, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reset(error) => write!(f, "environment reset failed ({error:?})"),
            Self::Policy(error) => write!(f, "policy rejected the observation ({error:?})"),
            Self::Step(error) => write!(f, "environment step failed ({error:?})"),
            Self::InvalidDiscount => f.write_str("environment discount must be in [0, 1]"),
        }
    }
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::error::Error for RunError<E, P> {}

/// A resumable collection stream. Cloning it also copies the random streams when the environment supports it.
#[derive(Clone, Debug)]
pub struct Runner<E: Env> {
    env: E,
    current: Option<E::Observation>,
    reset_policy: bool,
    seeds: Rng,
    dynamics: Rng,
    actions: Rng,
    limit: Option<NonZeroUsize>,
    elapsed: usize,
}

impl<E: Env> Runner<E> {
    /// The same seed reproduces the same sequence of episode seeds regardless of episode lengths.
    pub fn new(env: E, seed: u64) -> Self {
        Self::from_seeds(env, Rng::new(seed))
    }

    pub(super) fn from_seeds(env: E, seeds: Rng) -> Self {
        Self {
            env,
            current: None,
            reset_policy: false,
            seeds,
            dynamics: Rng::new(0),
            actions: Rng::new(0),
            limit: None,
            elapsed: 0,
        }
    }

    /// Truncate a continuing task after this many steps per episode. The default has no limit.
    #[must_use]
    pub fn with_time_limit(mut self, limit: NonZeroUsize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// The input to the next decision within an episode. Between episodes, reset is lazy.
    #[must_use]
    pub fn current(&self) -> Option<&E::Observation> {
        self.current.as_ref()
    }

    /// Number of steps since reset, including the final step until the next reset.
    #[must_use]
    pub fn elapsed(&self) -> usize {
        self.elapsed
    }

    /// Inspect the environment without changing the observation that the policy will see.
    #[must_use]
    pub fn env(&self) -> &E {
        &self.env
    }

    /// Snapshot the collector at a step boundary. Save the corresponding environment and any recurrent policy memory separately. The environment need not implement `Clone`.
    pub fn state(&self) -> RunnerState<E::Observation>
    where
        E::Observation: Clone,
    {
        RunnerState {
            observation: self.current.clone(),
            elapsed: self.elapsed,
            time_limit: self.limit,
            reset_policy: self.reset_policy,
            resets: self.seeds.state(),
            dynamics: self.dynamics.state(),
            actions: self.actions.state(),
        }
    }

    /// Resume with the matching environment and a snapshot from [`Self::state`]. A pending observation is used directly. Between episodes the next decision starts with a reset.
    ///
    /// # Errors
    ///
    /// Rejects invalid stream words or an inconsistent reset flag. The caller must pair the snapshot with the right environment and policy.
    pub fn from_state(env: E, state: RunnerState<E::Observation>) -> Result<Self, ResumeError> {
        if state.reset_policy && state.elapsed != 0 {
            return Err(ResumeError::PolicyReset);
        }
        Ok(Self {
            env,
            current: state.observation,
            elapsed: state.elapsed,
            limit: state.time_limit,
            reset_policy: state.reset_policy,
            seeds: stream(state.resets)?,
            dynamics: stream(state.dynamics)?,
            actions: stream(state.actions)?,
        })
    }

    /// Recover the underlying environment.
    pub fn into_env(self) -> E {
        self.env
    }

    /// Collects one transition. The first call and calls after a boundary reset before acting.
    ///
    /// # Errors
    ///
    /// A [`RunError::Policy`] leaves the observation and action stream unchanged. The policy owns its internal state on failure. An environment error requires another reset before the next action.
    pub fn step<P>(&mut self, policy: &mut P) -> Result<Sample<E, P>, RunError<E::Error, P::Error>>
    where
        E::Observation: Clone,
        P: Policy<E::Observation, Action = E::Action>,
    {
        let (observation, decision, actions) = self.propose(policy)?;
        self.apply(observation, decision, actions)
    }

    pub(super) fn propose<P: Policy<E::Observation>>(
        &mut self,
        policy: &mut P,
    ) -> Result<Proposal<E, P>, RunError<E::Error, P::Error>> {
        let observation = self.take_observation().map_err(RunError::Reset)?;
        if self.reset_policy {
            policy.reset();
            self.reset_policy = false;
        }
        let mut actions = self.actions.clone();
        let decision = match policy.act(&observation, &mut actions) {
            Ok(decision) => decision,
            Err(err) => {
                self.current = Some(observation);
                return Err(RunError::Policy(err));
            }
        };
        Ok((observation, decision, actions))
    }

    fn take_observation(&mut self) -> Result<E::Observation, E::Error> {
        if let Some(current) = self.current.take() {
            return Ok(current);
        }
        let mut episode = self.seeds.fork();
        self.dynamics = episode.fork();
        self.actions = episode.fork();
        self.elapsed = 0;
        self.reset_policy = true;
        self.env.reset(&mut episode)
    }

    pub(super) fn apply<I, P>(
        &mut self,
        observation: E::Observation,
        decision: Decision<E::Action, I>,
        actions: Rng,
    ) -> Result<Experience<E, I>, RunError<E::Error, P>>
    where
        E::Observation: Clone,
    {
        let next = self.advance(&decision.action, actions)?;
        if !next.end.done() {
            self.current = Some(next.observation.clone());
        }
        Ok(Transition {
            observation,
            action: decision.action,
            info: decision.info,
            next,
        })
    }

    // Evaluation only exposes the final transition. Move every continuing
    // observation straight into the runner for the next proposal.
    pub(super) fn score_step<P>(
        &mut self,
        action: &E::Action,
        actions: Rng,
    ) -> Result<ScoredStep<E>, RunError<E::Error, P>>
    where
        E::Reward: Utility,
    {
        let next = self.advance(action, actions)?;
        let score = next.score(&self.env);
        if next.end.done() {
            Ok((score, Some(next)))
        } else {
            self.current = Some(next.observation);
            Ok((score, None))
        }
    }

    fn advance<P>(
        &mut self,
        action: &E::Action,
        actions: Rng,
    ) -> Result<Next<E>, RunError<E::Error, P>> {
        self.reset_policy = false;
        self.actions = actions;
        let mut next = self
            .env
            .step(action, &mut self.dynamics)
            .map_err(RunError::Step)?;
        if !(0.0..=1.0).contains(&next.discount) {
            return Err(RunError::InvalidDiscount);
        }
        self.elapsed = self.elapsed.saturating_add(1);
        if !next.end.done() && self.limit.is_some_and(|limit| self.elapsed >= limit.get()) {
            next.end = End::Truncated;
        }
        Ok(next)
    }
}
