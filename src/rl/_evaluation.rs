//! Fixed-budget evaluation on fresh environment and policy streams.

use super::{BatchError, End, Env, Policy, RunError, Runner};
mod _batch;
mod _cross;
mod _fork;
pub use _cross::{CrossResult, Crossed, Intervention};
pub use _fork::{PairedEpisodes, SharedEpisodes};
#[cfg(feature = "search")]
mod _halving;
#[cfg(feature = "search")]
pub use _halving::{HalvingBudget, HalvingSelection, select_by_halving};
mod _paired;
mod _selection;
use crate::rng::Rng;
use crate::root::Samples;
use crate::utility::{Continuation, Utility};
pub use _batch::{evaluate_batch, evaluate_batch_until, evaluate_batch_with};
pub use _paired::{Comparison, PairError};
pub use _selection::{Selection, SelectionError, select_by_return};
use std::num::NonZeroUsize;

/// Undiscounted reward from real steps, with no estimated value at a time limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Episode<R = f64> {
    pub reward: R,
    /// Decisions taken by the outer policy, including the final action.
    pub steps: usize,
    pub end: End,
}

/// Random streams for one independent evaluation trial. Reuse a start to
/// compare controllers on the same task. The environment must reset from the
/// supplied randomness and the policy must reset its memory between trials.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpisodeStart(Rng);

impl EpisodeStart {
    /// The same start order as [`evaluate`] and [`evaluate_batch`]. Lengths of
    /// earlier episodes do not affect later starts.
    pub fn sequence(seed: u64) -> impl Iterator<Item = Self> {
        let mut rng = Rng::new(seed);
        std::iter::repeat_with(move || Self::take(&mut rng))
    }

    fn take(seeds: &mut Rng) -> Self {
        let start = Self(seeds.clone());
        // Runner takes one fork per reset, including the first.
        seeds.next_u64();
        start
    }

    /// Run one complete episode from this start. Useful for comparing
    /// alternatives when the number of pairs depends on earlier returns.
    ///
    /// # Errors
    ///
    /// Requires a positive time limit, successful interactions and finite rewards.
    pub fn evaluate<E, P>(
        &self,
        env: E,
        policy: &mut P,
        max_steps: usize,
    ) -> EpisodeResult<E::Reward, E::Error, P::Error>
    where
        E: Env<Reward: Utility>,
        P: Policy<E::Observation, Action = E::Action>,
    {
        let limit = NonZeroUsize::new(max_steps).ok_or(EvalError::EmptyBudget)?;
        let mut runner = Runner::from_seeds(env, self.0.clone()).with_time_limit(limit);
        episode(&mut runner, policy, |_, _, _| {})
    }
}

/// Performance over a nonempty set of episodes in seed order.
#[derive(Clone, Debug, PartialEq)]
pub struct Report<R = f64> {
    episodes: Vec<Episode<R>>,
    mean: R,
    seed: u64,
    max_steps: usize,
}

impl<R: Utility> Report<R> {
    /// Initial seed used for the sequence of episode starts.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Evaluation time limit for each episode.
    #[must_use]
    pub fn max_steps(&self) -> usize {
        self.max_steps
    }

    /// Mean of the undiscounted episode totals, with each episode weighted equally.
    /// As in [`crate::root::Branch::from_returns`], round once per coordinate.
    #[must_use]
    pub fn mean_reward(&self) -> R {
        self.mean
    }

    /// Mean number of actions taken per episode, including the final action.
    #[must_use]
    pub fn mean_length(&self) -> f64 {
        Samples::mean(&self.episodes, |row| row.steps as f64)
    }

    #[must_use]
    pub fn truncated(&self) -> usize {
        self.episodes
            .iter()
            .filter(|row| row.end == End::Truncated)
            .count()
    }

    /// Examine individual trials or pair them with trials from another evaluation at the same seed.
    #[must_use]
    pub fn episodes(&self) -> &[Episode<R>] {
        &self.episodes
    }
}

/// Why an evaluation could not produce a complete report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalError<E, P> {
    EmptyBudget,
    Interaction(RunError<E, P>),
    Batch(BatchError<E, P>),
    NonFiniteReward,
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::fmt::Display for EvalError<E, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyBudget => f.write_str("expected positive evaluation counts"),
            Self::Batch(error) => std::fmt::Display::fmt(error, f),
            Self::Interaction(error) => std::fmt::Display::fmt(error, f),
            Self::NonFiniteReward => f.write_str("reward total must be finite"),
        }
    }
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::error::Error for EvalError<E, P> {}

/// One completed evaluation episode or the first failure.
pub type EpisodeResult<R, E, P> = Result<Episode<R>, EvalError<E, P>>;

/// A complete report or the first failed evaluation.
pub type EvalResult<R, E, P> = Result<Report<R>, EvalError<E, P>>;

/// Run a fixed policy on fresh streams. Every episode gets its own reset seed, regardless of earlier lengths. Supply a fresh environment whose reset uses the provided generator for paired comparisons. Policy memory resets at each start. No learner is called.
///
/// # Errors
///
/// Both counts must be positive. A failed interaction or non-finite reward total aborts the evaluation.
pub fn evaluate<E, P>(
    env: E,
    policy: &mut P,
    seed: u64,
    episodes: usize,
    max_steps: usize,
) -> EvalResult<E::Reward, E::Error, P::Error>
where
    E: Env<Reward: Utility>,
    P: Policy<E::Observation, Action = E::Action>,
{
    evaluate_with(env, policy, seed, episodes, max_steps, |_, _, _| {})
}

/// Evaluate and inspect each finished episode before the next reset. The callback can compute task metrics such as reaching a goal from the actual final environment, summary, and transition.
///
/// # Errors
///
/// Same as [`evaluate`]. An error leaves callbacks for earlier completed episodes in effect.
pub fn evaluate_with<E, P>(
    env: E,
    policy: &mut P,
    seed: u64,
    episodes: usize,
    max_steps: usize,
    mut finish: impl FnMut(&E, &Episode<E::Reward>, &super::Sample<E, P>),
) -> EvalResult<E::Reward, E::Error, P::Error>
where
    E: Env<Reward: Utility>,
    P: Policy<E::Observation, Action = E::Action>,
{
    let limit = NonZeroUsize::new(max_steps).ok_or(EvalError::EmptyBudget)?;
    if episodes == 0 {
        return Err(EvalError::EmptyBudget);
    }
    let mut runner = Runner::new(env, seed).with_time_limit(limit);
    let mut results = Vec::new();
    for _ in 0..episodes {
        results.push(episode(&mut runner, policy, &mut finish)?);
    }
    Ok(report(results, seed, max_steps))
}

fn episode<E, P>(
    runner: &mut Runner<E>,
    policy: &mut P,
    finish: impl FnOnce(&E, &Episode<E::Reward>, &super::Sample<E, P>),
) -> EpisodeResult<E::Reward, E::Error, P::Error>
where
    E: Env<Reward: Utility>,
    P: Policy<E::Observation, Action = E::Action>,
{
    continue_episode(runner, policy, Continuation::new(E::Reward::zero()), finish)
}

fn continue_episode<E, P>(
    runner: &mut Runner<E>,
    policy: &mut P,
    mut total: Continuation<E::Reward>,
    finish: impl FnOnce(&E, &Episode<E::Reward>, &super::Sample<E, P>),
) -> EpisodeResult<E::Reward, E::Error, P::Error>
where
    E: Env<Reward: Utility>,
    P: Policy<E::Observation, Action = E::Action>,
{
    loop {
        let (observation, decision, actions) =
            runner.propose(policy).map_err(EvalError::Interaction)?;
        let (score, last) = runner
            .score_step(&decision.action, actions)
            .map_err(EvalError::Interaction)?;
        total = record(total, score)?;
        if let Some(next) = last {
            let summary = Episode {
                reward: total.value(),
                steps: runner.elapsed(),
                end: next.end,
            };
            let row = super::Transition {
                observation,
                action: decision.action,
                info: decision.info,
                next,
            };
            finish(runner.env(), &summary, &row);
            return Ok(summary);
        }
    }
}

// Episode summaries are undiscounted. A task discount of zero alone does not end an episode.
fn record<R: Utility, E, P>(
    total: Continuation<R>,
    reward: Continuation<R>,
) -> Result<Continuation<R>, EvalError<E, P>> {
    let result = total.plus(reward);
    if !crate::root::finite(result.value()) {
        return Err(EvalError::NonFiniteReward);
    }
    Ok(result)
}

// Keep seed order for pairing. Equal multisets of returns must tie,
// even when they occur in different orders across candidates.
fn report<R: Utility>(episodes: Vec<Episode<R>>, seed: u64, max_steps: usize) -> Report<R> {
    let mean = R::from_coordinates(|p| Samples::mean(&episodes, |row| row.reward.of(p)));
    Report {
        episodes,
        mean,
        seed,
        max_steps,
    }
}
