//! Independent episodes with bounded inference width. Observations keep stable memory slots as finished lanes drop out.

use super::{Episode, EpisodeStart, EvalError, EvalResult, Report, record, report};
use crate::rl::{_runner::step_indexed, BatchPolicy, BatchSample, Env, Runner};
use crate::rng::Rng;
use crate::utility::{Continuation, Utility};
use std::{convert::Infallible, num::NonZeroUsize, ops::ControlFlow};

#[cfg(test)]
mod _tests;

struct Lane<R> {
    slot: usize,
    episode: usize,
    total: Continuation<R>,
}

/// Evaluate in batches up to `width`. A fresh environment is constructed per trial. The returned episodes have the same seed order as [`super::evaluate`]. Results agree when resets depend only on their random stream and the policy is independent of the other lanes.
///
/// # Errors
///
/// All three counts must be positive. A failed batch or non-finite episode total aborts evaluation.
pub fn evaluate_batch<E, P>(
    make: impl FnMut() -> E,
    policy: &mut P,
    seed: u64,
    episodes: usize,
    max_steps: usize,
    width: usize,
) -> EvalResult<E::Reward, E::Error, P::Error>
where
    E: Env<Observation: Clone, Reward: Utility>,
    P: BatchPolicy<E::Observation, Action = E::Action>,
{
    evaluate_batch_with(
        make,
        policy,
        seed,
        episodes,
        max_steps,
        width,
        |_, _, _, _| {},
    )
}

/// As [`evaluate_batch`], calling `finish` in completion order. Its first argument is the zero-based episode index in the final report. For recurrent policies use [`crate::rl::BatchInput::lane`] as the memory index and clear it when [`crate::rl::BatchInput::first`] is true.
///
/// # Errors
///
/// The same errors as [`evaluate_batch`]. Earlier callbacks stay in effect.
pub fn evaluate_batch_with<E, P>(
    make: impl FnMut() -> E,
    policy: &mut P,
    seed: u64,
    episodes: usize,
    max_steps: usize,
    width: usize,
    finish: impl FnMut(usize, &E, &Episode<E::Reward>, &BatchSample<E, P>),
) -> EvalResult<E::Reward, E::Error, P::Error>
where
    E: Env<Observation: Clone, Reward: Utility>,
    P: BatchPolicy<E::Observation, Action = E::Action>,
{
    let result = BatchPlan {
        seed,
        episodes,
        max_steps,
        width,
    }
    .run::<false, _, _, _>(make, policy, finish, |_, _| {
        ControlFlow::<Infallible>::Continue(())
    })?;
    match result {
        ControlFlow::Continue(report) => Ok(report),
        ControlFlow::Break(never) => match never {},
    }
}

type BatchResult<B, R, E, P> = Result<ControlFlow<B, Report<R>>, EvalError<E, P>>;

/// Run the same batches as [`evaluate_batch`] until a decision is final.
///
/// After every successful policy call and the corresponding environment steps, `review` receives the number of decisions just executed and the newly completed episodes. This slice can be empty. Each index is the episode's position in the final report. Completion order may differ from index order.
///
/// Return [`ControlFlow::Break`] with the decision to discard unfinished lanes and stop before creating any replacements. Every row in the last batch still counts as work. Returning [`ControlFlow::Continue`] throughout yields the ordinary complete [`Report`]. Breaking on the final batch still returns the decision.
///
/// For example, a challenger must strictly beat the first policy's score. Use a hard bound valid for every episode in any order. With start-specific bounds, first reorder the completions by index before passing them to [`crate::root::BoundedReturns::observe`].
///
/// ```
/// use arbolearn::{rl::{self, PerLane, Decision, Step, Simulator}, root::BoundedReturns};
/// use std::ops::ControlFlow;
/// use arbolearn::rng::Rng;
/// let mut scores = [BoundedReturns::uniform(8, (0.75, 0.75))?,
///                   BoundedReturns::uniform(8, (0., 1.))?];
/// let make = || Simulator::new(|_: &mut Rng| Ok::<_, ()>(()),
///     |_: &(), _: &(), _: &mut Rng| Ok(Step::terminal((), 0.)));
/// let mut policy = PerLane::new(|_| |_: &(), _: &mut Rng| Ok::<_, ()>(Decision::new(())));
/// let mut work = 0;
/// let result = rl::evaluate_batch_until(make, &mut policy, 1, 8, 1, 2, |rows, done| {
///     work += rows;
///     for (_, ep) in done {
///         if let Err(e) = scores[1].observe(ep.reward) {
///             return ControlFlow::Break(Err(e));
///         }
///     }
///     match BoundedReturns::settled_slot(&scores) {
///         Some(i) => ControlFlow::Break(Ok(i)),
///         None => ControlFlow::Continue(()),
///     }
/// })?;
/// assert_eq!(result, ControlFlow::Break(Ok(0)));
/// assert_eq!(work, 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// As for [`evaluate_batch`] on the work performed. A failure in any lane aborts the current batch before review. A skipped step might have failed.
pub fn evaluate_batch_until<E, P, B>(
    make: impl FnMut() -> E,
    policy: &mut P,
    seed: u64,
    episodes: usize,
    max_steps: usize,
    width: usize,
    review: impl FnMut(usize, &[(usize, Episode<E::Reward>)]) -> ControlFlow<B>,
) -> BatchResult<B, E::Reward, E::Error, P::Error>
where
    E: Env<Observation: Clone, Reward: Utility>,
    P: BatchPolicy<E::Observation, Action = E::Action>,
{
    BatchPlan {
        seed,
        episodes,
        max_steps,
        width,
    }
    .run::<true, _, _, _>(make, policy, |_, _, _, _| {}, review)
}

struct BatchPlan {
    seed: u64,
    episodes: usize,
    max_steps: usize,
    width: usize,
}

impl BatchPlan {
    fn run<const REVIEW: bool, E, P, B>(
        self,
        mut make: impl FnMut() -> E,
        policy: &mut P,
        mut finish: impl FnMut(usize, &E, &Episode<E::Reward>, &BatchSample<E, P>),
        mut review: impl FnMut(usize, &[(usize, Episode<E::Reward>)]) -> ControlFlow<B>,
    ) -> BatchResult<B, E::Reward, E::Error, P::Error>
    where
        E: Env<Observation: Clone, Reward: Utility>,
        P: BatchPolicy<E::Observation, Action = E::Action>,
    {
        let Self {
            seed,
            episodes,
            max_steps,
            width,
        } = self;
        let width = width.min(episodes);
        if width == 0 {
            return Err(EvalError::EmptyBudget);
        }
        let limit = NonZeroUsize::new(max_steps).ok_or(EvalError::EmptyBudget)?;
        let mut seeds = Rng::new(seed);
        let mut launch =
            || Runner::from_seeds(make(), EpisodeStart::take(&mut seeds).0).with_time_limit(limit);
        let mut runners: Vec<_> = (0..width).map(|_| launch()).collect();
        let mut lanes: Vec<_> = (0..width)
            .map(|slot| Lane {
                slot,
                episode: slot,
                total: Continuation::new(E::Reward::zero()),
            })
            .collect();
        let mut next = width;
        let mut results = Vec::new();
        let mut rows = Vec::new();
        while !runners.is_empty() {
            step_indexed(&mut runners, policy, &mut rows, |i| {
                lanes.get(i).map_or(i, |l| l.slot)
            })
            .map_err(EvalError::Batch)?;
            let previous = results.len();
            let first_new = next;
            for ((runner, lane), row) in runners.iter_mut().zip(&mut lanes).zip(&rows) {
                lane.total = record(lane.total, row.next.score(runner.env()))?;
                if !row.next.end.done() {
                    continue;
                }
                let summary = Episode {
                    reward: lane.total.value(),
                    steps: runner.elapsed(),
                    end: row.next.end,
                };
                finish(lane.episode, runner.env(), &summary, row);
                results.push((lane.episode, summary));
                lane.episode = next;
                if next < episodes {
                    // Keep the established finish/launch order in the ordinary evaluator.
                    if !REVIEW {
                        *runner = launch();
                    }
                    lane.total = Continuation::new(E::Reward::zero());
                    next += 1;
                }
            }
            if REVIEW {
                let done = results.get(previous..).unwrap_or_default();
                if let ControlFlow::Break(decision) = review(rows.len(), done) {
                    return Ok(ControlFlow::Break(decision));
                }
                if next > first_new {
                    for (runner, lane) in runners.iter_mut().zip(&lanes) {
                        if (first_new..next).contains(&lane.episode) {
                            *runner = launch();
                        }
                    }
                }
            }
            if next == episodes {
                let mut keep = lanes.iter();
                runners.retain(|_| keep.next().is_some_and(|l| l.episode < episodes));
                lanes.retain(|l| l.episode < episodes);
            }
        }
        results.sort_unstable_by_key(|&(i, _)| i);
        Ok(ControlFlow::Continue(report(
            results.into_iter().map(|(_, row)| row).collect(),
            seed,
            max_steps,
        )))
    }
}
