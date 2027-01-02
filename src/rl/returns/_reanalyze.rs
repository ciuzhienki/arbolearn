//! Re-evaluate the action actually taken, using one target policy for Q, V, and the action probability.

use super::{
    Advantage, Continuation, Error, Lambda, Trace, discount, finite, fold_path, fold_returns,
    one_step,
};
use crate::rl::{
    ActionEvaluator, ActionQuery, End, PolicyEstimate, PolicyEvaluator, Step, Transition,
};
use crate::utility::{ActionEstimate, Backup, Utility};
use std::num::NonZeroUsize;

mod _windows;
pub use _windows::reanalyze_starts;
#[cfg(test)]
mod _tests;

/// Controls the return and the cost of refreshing estimates. Each transition uses `seed + index` with wrapping arithmetic. The seeds are independent of batching and skipped rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceConfig {
    pub gamma: f64,
    pub lambda: f64,
    pub seed: u64,
    /// Limit the number of simultaneous queries, for example the number of live search trees. `None` evaluates the whole stream in one call.
    pub batch_limit: Option<NonZeroUsize>,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self {
            gamma: 1.,
            lambda: 1.,
            seed: 0,
            batch_limit: None,
        }
    }
}

/// No partial targets are returned. The evaluator owns any changes to its internal state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceError<E> {
    Prediction(E),
    /// Window offsets must refer to the same chronological stream.
    MixedReplay,
    Count {
        expected: usize,
        received: usize,
    },
    Return(Error),
}

impl<E> From<Error> for TraceError<E> {
    fn from(error: Error) -> Self {
        Self::Return(error)
    }
}

impl<E: std::fmt::Debug> std::fmt::Display for TraceError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MixedReplay => f.write_str("windows refer to different replay buffers"),
            Self::Prediction(e) => write!(f, "could not evaluate recorded actions ({e:?})"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} predictions, received {received}")
            }
            Self::Return(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug> std::error::Error for TraceError<E> {}

pub(super) fn evaluate<O, A, E, T: PolicyEvaluator<O, A, E> + ?Sized>(
    target: &mut T,
    batch: &[ActionQuery<'_, O, A>],
) -> Result<Vec<E>, TraceError<T::Error>> {
    let output = target
        .evaluate_policy(batch)
        .map_err(TraceError::Prediction)?;
    if output.len() != batch.len() {
        return Err(TraceError::Count {
            expected: batch.len(),
            received: output.len(),
        });
    }
    Ok(output)
}

/// Back up independent real or simulated steps with the expected value at each successor. This is the one-step (`lambda = 0`) case of [`reanalyze_returns`]. Pass `&steps`, or project shuffled replay rows with `batch.iter().map(|row| &row.next)`.
///
/// A live step at index `i` requests a bootstrap with seed `seed + i`. Time limits keep their last observation. Terminal and zero-discount rows need no inference. The optional limit bounds both simultaneous queries and temporary storage.
///
/// # Errors
///
/// Rejects invalid discounts, non-finite rewards or values, failed inference, and incorrect prediction counts. Steps are checked as they arrive. A failed teacher batch leaves later steps unread.
///
/// ```
/// use arbolearn::rl::{Discrete, Step, control::{EpsilonGreedy, QTable}, returns::bootstrap_returns};
/// let mut table = QTable::default();
/// table.set(7, 2, 8.)?;
/// let mut policy = table.policy(EpsilonGreedy::GREEDY);
/// let steps = [Step::new(Discrete::new(7, [2]), 1.), Step::terminal(Discrete::new(9, []), 3.)];
/// assert_eq!(bootstrap_returns(&steps, &mut policy, 0.5, 42, None)?, [5., 3.]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn bootstrap_returns<
    'a,
    O: 'a,
    A,
    R: Utility + 'a,
    E: Into<PolicyEstimate<R>>,
    T: PolicyEvaluator<O, A, E> + ?Sized,
>(
    steps: impl IntoIterator<Item = &'a Step<O, R>>,
    target: &mut T,
    gamma: f64,
    seed: u64,
    batch_limit: Option<NonZeroUsize>,
) -> Result<Vec<R>, TraceError<T::Error>> {
    discount(gamma)?;
    let steps = steps.into_iter().map(|step| {
        super::check(step.raw_edge())?;
        Ok(step)
    });
    bootstrap(steps, target, gamma, seed, batch_limit)
}

// Streams check each edge on demand. Slices pass the full check before the first prediction.
fn bootstrap<
    'a,
    O: 'a,
    A,
    R: Utility + 'a,
    E: Into<PolicyEstimate<R>>,
    T: PolicyEvaluator<O, A, E> + ?Sized,
>(
    steps: impl Iterator<Item = Result<&'a Step<O, R>, Error>>,
    target: &mut T,
    gamma: f64,
    seed: u64,
    batch_limit: Option<NonZeroUsize>,
) -> Result<Vec<R>, TraceError<T::Error>> {
    let limit = batch_limit.map_or(usize::MAX, NonZeroUsize::get);
    let size = steps.size_hint().0;
    let mut result = Vec::with_capacity(size);
    let mut queries = Vec::with_capacity(limit.min(size));
    let mut positions = Vec::with_capacity(limit.min(size));
    let mut flush =
        |inputs: &[ActionQuery<'_, O, A>], pending: &[(usize, f64)], values: &mut [R]| {
            for (&(i, d), estimate) in pending.iter().zip(evaluate(target, inputs)?) {
                let received = values.len();
                let reward = values.get_mut(i).ok_or(TraceError::Count {
                    expected: i + 1,
                    received,
                })?;
                let edge = Backup {
                    reward: *reward,
                    discount: d,
                };
                *reward = one_step(edge, estimate.into().value)?;
            }
            Ok::<_, TraceError<T::Error>>(())
        };
    for (i, step) in steps.enumerate() {
        let step = step?;
        let edge = step.backup(gamma);
        result.push(edge.reward);
        if edge.discount == 0. {
            continue;
        }
        positions.push((i, edge.discount));
        queries.push(ActionQuery {
            observation: &step.observation,
            action: None,
            seed: seed.wrapping_add(i as u64),
        });
        if queries.len() == limit {
            flush(&queries, &positions, &mut result)?;
            queries.clear();
            positions.clear();
        }
    }
    if !queries.is_empty() {
        flush(&queries, &positions, &mut result)?;
    }
    Ok(result)
}

// Check the whole slice before the first prediction so batch size cannot change the error.
pub(super) fn check_rows<O, A, R: Utility, I>(
    rows: &[Transition<O, A, R, I>],
) -> Result<(), Error> {
    rows.iter()
        .try_for_each(|row| super::check(row.next.raw_edge()))
}

/// Recompute multi-step targets for a chronological stream with a batched [`ActionEvaluator`]. Pass `|_| None` for Tree Backup or `|info| Some(info.probability)` for Retrace. The latter requires the actual probability at collection. A search uses its improved distribution for the **target** policy, regardless of how it would choose a new action.
///
/// At lambda zero this uses the same one-step targets as [`bootstrap_returns`]. Each target uses its own successor and ignores `behavior`, so the steps can come in any order. Positive lambda needs one chronological stream per call.
///
/// Each live transition needs one estimate at the following decision. At a time limit or the end of the slice only the final observation supplies a value. Closed edges cost no inference. Store all required history in the observations. For existing predictions see [`super::off_policy_returns`].
///
/// # Errors
///
/// Rejects invalid return inputs, failed inference, and incorrect prediction counts. Checks every reward and task discount in the slice before the first teacher query, including on terminal steps.
///
/// ```
/// use arbolearn::rl::{Discrete, Step, Transition, control::{EpsilonGreedy, QTable},
///     returns::{TraceConfig, reanalyze_returns}};
/// let mut table = QTable::default();
/// table.set(1, 0, 4.)?;
/// let rows = [
///     Transition { observation: Discrete::new(0, [0]), action: 0, info: 1.,
///         next: Step::new(Discrete::new(1, [0, 1]), 1.) },
///     Transition { observation: Discrete::new(1, [0, 1]), action: 0, info: 0.25,
///         next: Step::terminal(Discrete::new(2, []), 8.) },
/// ];
/// let mut target = table.policy(EpsilonGreedy::UNIFORM);
/// let cfg = TraceConfig { gamma: 0.5, ..Default::default() };
/// assert_eq!(reanalyze_returns(&rows, &mut target, cfg, |_| None)?, [3., 8.]);
/// assert_eq!(reanalyze_returns(&rows, &mut target, cfg, |&p| Some(p))?, [4., 8.]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn reanalyze_returns<O, A, R: Utility, I, T: ActionEvaluator<O, A, R> + ?Sized>(
    rows: &[Transition<O, A, R, I>],
    target: &mut T,
    config: TraceConfig,
    behavior: impl FnMut(&I) -> Option<f64>,
) -> Result<Vec<R>, TraceError<T::Error>> {
    if config.lambda == 0. {
        discount(config.gamma)?;
        check_rows(rows)?;
        return bootstrap(
            rows.iter().map(|row| Ok(&row.next)),
            target,
            config.gamma,
            config.seed,
            config.batch_limit,
        );
    }
    let lambda = Lambda::new(config.lambda)?;
    let mut estimates = predictions(rows, target, config, None)?;
    let mut behavior = behavior;
    fold_returns(rows, config.gamma, |_, _, edge, later| {
        let e = estimates.pop().ok_or_else(missing)?;
        if let Some((next, child)) = later {
            Ok(child.branch(edge, continuation(e, behavior(&next.info)), lambda)?)
        } else {
            Ok(Continuation::bootstrap(edge, e.value)?)
        }
    })
}

pub(super) fn continuation<R: Utility>(
    estimate: ActionEstimate<R>,
    behavior: Option<f64>,
) -> Trace<R> {
    match behavior {
        Some(mu) => estimate.retrace(mu),
        None => estimate.tree_backup(),
    }
}

pub(super) fn missing<E>() -> TraceError<E> {
    TraceError::Count {
        expected: 1,
        received: 0,
    }
}

/// Recompute returns and advantages relative to the same teacher's baseline at each recorded decision. Each decision is evaluated once. Supply one chronological stream even at lambda zero so an incoming edge and the next baseline can share a prediction.
///
/// The return targets follow [`reanalyze_returns`] up to rounding. A second, centered calculation on the same edges retains small differences that subtraction from a rounded target can lose. At each start, reset, or zero-discount cut the additional query uses `seed + rows.len() + index` with wrapping arithmetic. A time limit can need separate values for its final observation and the next reset.
///
/// These advantages can train action scores. Keep the complete targets for fitting absolute values. Off-policy labels cannot replace the fresh rollout and behavior probabilities required for PPO.
///
/// # Errors
///
/// Same checks as [`reanalyze_returns`]. Rejects non-finite baselines or advantages.
pub fn reanalyze_advantages<O, A, R: Utility, I, T: ActionEvaluator<O, A, R> + ?Sized>(
    rows: &[Transition<O, A, R, I>],
    target: &mut T,
    config: TraceConfig,
    behavior: impl FnMut(&I) -> Option<f64>,
) -> Result<Vec<Advantage<R>>, TraceError<T::Error>> {
    let lambda = Lambda::new(config.lambda)?;
    let mut baselines = Vec::with_capacity(rows.len());
    let mut estimates = predictions(rows, target, config, Some(&mut baselines))?;
    let mut behavior = behavior;
    fold_path(rows, config.gamma, |_, _, edge, later| {
        let current = baselines.pop().ok_or_else(missing)?;
        if edge.discount == 0. {
            return Ok(Continuation::new(edge.reward).label(current)?);
        }
        let e = estimates.pop().ok_or_else(missing)?;
        let Some((next, child)) = later.filter(|_| config.lambda > 0.) else {
            return Ok(Continuation::bootstrap_label(edge, e.value, current)?);
        };
        let result = child.branch(edge, continuation(e, behavior(&next.info)), lambda)?;
        Ok(result.label(current)?)
    })
}

pub(super) fn predictions<O, A, R: Utility, I, T: ActionEvaluator<O, A, R> + ?Sized>(
    rows: &[Transition<O, A, R, I>],
    target: &mut T,
    config: TraceConfig,
    baselines: Option<&mut Vec<R>>,
) -> Result<Vec<ActionEstimate<R>>, TraceError<T::Error>> {
    discount(config.gamma)?;
    check_rows(rows)?;
    let limit = config.batch_limit.map_or(usize::MAX, NonZeroUsize::get);
    let mut inputs = Vec::with_capacity(limit.min(rows.len()));
    let mut estimates = Vec::new();
    let mut collect = |batch: &mut Vec<ActionQuery<'_, O, A>>| {
        let output = evaluate(target, batch)?;
        batch.clear();
        if estimates.is_empty() {
            estimates = output;
        } else {
            estimates.extend(output);
        }
        Ok::<_, TraceError<T::Error>>(())
    };
    // Put any missing baselines first. The remaining predictions then line up with the reverse fold, including time limits.
    let live = |step: &Step<O, R>| step.backup(config.gamma).discount != 0.;
    let mut starts = 0;
    if baselines.is_some() {
        let mut need = true;
        for (i, row) in rows.iter().enumerate() {
            if need {
                starts += 1;
                inputs.push(ActionQuery {
                    seed: config
                        .seed
                        .wrapping_add(rows.len() as u64)
                        .wrapping_add(i as u64),
                    observation: &row.observation,
                    action: None,
                });
                if inputs.len() == limit {
                    collect(&mut inputs)?;
                }
            }
            need = row.next.end.done() || !live(&row.next);
        }
    }
    for (i, row) in rows.iter().enumerate() {
        let step = &row.next;
        if !live(step) {
            continue;
        }
        let next = rows
            .get(i + 1)
            .filter(|_| step.end == End::Continuing && config.lambda > 0.);
        inputs.push(ActionQuery {
            seed: config.seed.wrapping_add(i as u64),
            observation: next.map_or(&step.observation, |r| &r.observation),
            action: next.map(|r| &r.action),
        });
        if inputs.len() == limit {
            collect(&mut inputs)?;
        }
    }
    if !inputs.is_empty() {
        collect(&mut inputs)?;
    }

    if let Some(values) = baselines {
        let (first, following) = estimates.split_at(starts);
        let mut first = first.iter();
        let mut following = following.iter();
        let mut previous = None;
        for row in rows {
            let e = match previous {
                Some(e) => e,
                None => first.next().ok_or_else(missing)?,
            };
            values.push(finite(e.value)?);
            previous = if live(&row.next) {
                let next = following.next().ok_or_else(missing)?;
                (row.next.end == End::Continuing).then_some(next)
            } else {
                None
            };
        }
    }
    Ok(estimates)
}
