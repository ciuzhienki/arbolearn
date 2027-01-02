//! A policy call over independent collection streams. State and randomness belong to the original runner.

use super::{Experience, RunError, Runner};
use crate::rl::{Decision, Env, Policy, PricedDecisions, Transition};
use crate::rng::Rng;
use std::collections::HashMap;

/// A policy input for one lane. Use its random stream to sample an action independently of other lanes.
pub struct BatchInput<O> {
    index: usize,
    observation: O,
    first: bool,
    rng: Rng,
}

impl<O> BatchInput<O> {
    pub(in crate::rl) fn for_reanalysis<'a>(
        roots: impl IntoIterator<Item = (u64, &'a O)>,
    ) -> Vec<Self>
    where
        O: Clone + 'a,
    {
        roots
            .into_iter()
            .enumerate()
            .map(Self::independent)
            .collect()
    }

    fn independent((index, (seed, observation)): (usize, (u64, &O))) -> Self
    where
        O: Clone,
    {
        Self {
            index,
            observation: observation.clone(),
            first: true,
            rng: Rng::new(seed),
        }
    }

    // An adapter can change the view without renumbering lanes or restarting a recurrent episode. Commit the random streams only after checking every reply.
    pub(in crate::rl) fn with_observation<T>(&self, observation: T) -> BatchInput<T> {
        BatchInput {
            index: self.index,
            first: self.first,
            rng: self.rng.clone(),
            observation,
        }
    }

    /// Stable memory slot for this runner, including when a batch evaluation shrinks near its end.
    #[must_use]
    pub fn lane(&self) -> usize {
        self.index
    }

    pub fn observation(&self) -> &O {
        &self.observation
    }
    /// Whether this is the first observation of a fresh episode.
    #[must_use]
    pub fn first(&self) -> bool {
        self.first
    }
    /// Borrow the observation and its action stream together.
    pub fn parts(&mut self) -> (&O, &mut Rng) {
        (&self.observation, &mut self.rng)
    }
}

type Decisions<A, I> = Vec<Decision<A, I>>;

/// Inference across environments. Keep the input order and return one decision per row. A recurrent policy can clear per-lane memory when [`BatchInput::first`] holds.
pub trait BatchPolicy<O> {
    type Action;
    type Info;
    type Error;

    /// # Errors
    ///
    /// Reject the batch before any real actions are taken. A policy owns recovery of its internal state.
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<Decisions<Self::Action, Self::Info>, Self::Error>;

    /// As [`Self::act_batch`], keeping each charge already included in the decision value. Override for regularized policies.
    ///
    /// # Errors
    ///
    /// As for [`Self::act_batch`].
    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        self.act_batch(inputs).map(Into::into)
    }
}

/// Adapt a scalar [`Policy`] to a batch. The factory creates independent memory for each stable lane on first use. The adapter calls [`Policy::reset`] at each episode start, including after a time limit. Execution is sequential.
///
/// As with a custom [`BatchPolicy`], a failed batch can leave recurrent state ahead of some environments. Start fresh episodes with a new adapter if the states cannot be recovered.
#[derive(Clone, Debug)]
pub struct PerLane<P, F> {
    make: F,
    policies: HashMap<usize, P>,
}

impl<P, F: FnMut(usize) -> P> PerLane<P, F> {
    /// The factory receives the stable, zero-based lane number.
    pub fn new(make: F) -> Self {
        Self {
            make,
            policies: HashMap::new(),
        }
    }

    /// Inspect memory for a lane that has taken a decision.
    pub fn policy(&self, lane: usize) -> Option<&P> {
        self.policies.get(&lane)
    }
}

impl<O, P: Policy<O>, F: FnMut(usize) -> P> BatchPolicy<O> for PerLane<P, F> {
    type Action = P::Action;
    type Info = P::Info;
    type Error = P::Error;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<Decisions<Self::Action, Self::Info>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(PricedDecisions::into_estimates)
    }
    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        inputs
            .iter_mut()
            .map(|item| {
                let index = item.lane();
                let policy = self
                    .policies
                    .entry(index)
                    .or_insert_with(|| (self.make)(index));
                if item.first() {
                    policy.reset();
                }
                let (obs, rng) = item.parts();
                policy.act_with_cost(obs, rng)
            })
            .collect()
    }
}

/// One output of [`step_batch`].
pub type BatchSample<E, P> = Experience<E, <P as BatchPolicy<<E as Env>::Observation>>::Info>;

/// Failure before acting or while committing one lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchError<E, P> {
    Policy(P),
    /// The policy reordered its inputs. Rows can no longer be paired with their original runner.
    Order,
    Count {
        expected: usize,
        received: usize,
    },
    Lane {
        index: usize,
        error: RunError<E, P>,
    },
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::fmt::Display for BatchError<E, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Policy(error) => write!(f, "batch policy failed ({error:?})"),
            Self::Order => f.write_str("batch policy reordered the input lanes"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} decisions, received {received}")
            }
            Self::Lane { index, error } => write!(f, "environment {index} failed ({error})"),
        }
    }
}

impl<E: std::fmt::Debug, P: std::fmt::Debug> std::error::Error for BatchError<E, P> {}

fn restore<E: Env>(
    runners: &mut [Runner<E>],
    inputs: impl IntoIterator<Item = BatchInput<E::Observation>>,
) {
    for (runner, input) in runners.iter_mut().zip(inputs) {
        runner.current = Some(input.observation);
    }
}

/// Collect one transition per environment in a single policy call, in runner order. Clears `out` first. Only lanes at a boundary reset. Feeding a multi-step learner requires a separate queue per lane.
///
/// # Errors
///
/// A failed reset, policy failure, wrong count, or reordered batch takes no actions. Prepared observations and random streams remain available. If a real step fails, `out` contains all earlier successes. The failed lane needs a reset. Later lanes retain their observations and random streams.
pub fn step_batch<E, P>(
    runners: &mut [Runner<E>],
    policy: &mut P,
    out: &mut Vec<BatchSample<E, P>>,
) -> Result<(), BatchError<E::Error, P::Error>>
where
    E: Env<Observation: Clone>,
    P: BatchPolicy<E::Observation, Action = E::Action>,
{
    step_indexed(runners, policy, out, |index| index)
}

mod _pool;
pub use _pool::{PoolError, RunnerPool, WorkerError};

type BatchDecisions<A, I, E, P> = Result<Decisions<A, I>, BatchError<E, P>>;
#[cfg(feature = "search")]
type PricedBatch<A, I, P> = Result<PricedDecisions<A, I>, BatchError<std::convert::Infallible, P>>;

/// Evaluate independent stored observations with a fresh policy or planner, without stepping or resetting an environment.
///
/// Each pair supplies an explicit seed and an observation. Use stable seeds when splitting or shuffling a batch. Each row starts a fresh policy lane, so include any history the policy needs in the observation. The result contains new recommendations and training data in input order. Keep the original actions, rewards, and behavior probabilities with the experience that produced them.
///
/// # Errors
///
/// Rejects policy errors, input permutations, and missing or extra decisions. Returns no partial labels. The policy owns any internal state it changed.
pub fn reanalyze<'a, O: Clone + 'a, P: BatchPolicy<O>>(
    policy: &mut P,
    roots: impl IntoIterator<Item = (u64, &'a O)>,
) -> BatchDecisions<P::Action, P::Info, std::convert::Infallible, P::Error> {
    let mut inputs = BatchInput::for_reanalysis(roots);
    decide(&mut inputs, policy, 0..)
}

// Fresh roots can still belong to persistent policy slots. Replay the caller's projection to check order without allocating another lane map.
pub(in crate::rl) fn reanalyze_indexed<'a, O: Clone + 'a, P: BatchPolicy<O>>(
    policy: &mut P,
    roots: impl Iterator<Item = (usize, u64, &'a O)> + Clone,
) -> BatchDecisions<P::Action, P::Info, std::convert::Infallible, P::Error> {
    let slots = roots.clone().map(|(lane, _, _)| lane);
    let mut inputs = roots
        .map(|(lane, seed, obs)| BatchInput::independent((lane, (seed, obs))))
        .collect::<Vec<_>>();
    decide(&mut inputs, policy, slots)
}

// A nested teacher can also act at the root. Keep its charge without asking for the same sample twice.
#[cfg(feature = "search")]
pub(in crate::rl) fn reanalyze_with_costs<'a, O: Clone + 'a, P: BatchPolicy<O>>(
    policy: &mut P,
    roots: impl IntoIterator<Item = (u64, &'a O)>,
) -> PricedBatch<P::Action, P::Info, P::Error> {
    let mut inputs = BatchInput::for_reanalysis(roots);
    if inputs.is_empty() {
        return Ok(Vec::new().into());
    }
    let result = policy.act_batch_with_costs(&mut inputs);
    checked(&mut inputs, result, PricedDecisions::len, 0..)
}

/// As [`reanalyze`], with an optional upper bound on simultaneous roots. `None` evaluates all roots together.
///
/// Clone observations one group at a time. Each lane keeps its original index and random stream, including in the final partial group. A teacher that uses information across roots can still depend on the group size.
///
/// # Errors
///
/// As for [`reanalyze`]. A count error refers to the failed group. Earlier groups may have changed policy state. No partial decisions are returned.
pub fn reanalyze_in_batches<'a, O: Clone + 'a, P: BatchPolicy<O>>(
    policy: &mut P,
    roots: impl IntoIterator<Item = (u64, &'a O)>,
    limit: Option<std::num::NonZeroUsize>,
) -> BatchDecisions<P::Action, P::Info, std::convert::Infallible, P::Error> {
    let Some(limit) = limit else {
        return reanalyze(policy, roots);
    };
    let mut stream = roots.into_iter().enumerate().map(BatchInput::independent);
    let mut inputs = Vec::new();
    let mut out = Vec::new();
    loop {
        inputs.clear();
        inputs.extend(stream.by_ref().take(limit.get()));
        if inputs.is_empty() {
            break;
        }
        let start = out.len();
        let decisions = decide(&mut inputs, policy, start..)?;
        out.extend(decisions);
    }
    Ok(out)
}

fn decide<O, P: BatchPolicy<O>, E>(
    inputs: &mut [BatchInput<O>],
    policy: &mut P,
    slots: impl Iterator<Item = usize>,
) -> BatchDecisions<P::Action, P::Info, E, P::Error> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let result = policy.act_batch(inputs);
    checked(inputs, result, Vec::len, slots)
}

fn checked<O, R, E, P>(
    inputs: &mut [BatchInput<O>],
    result: Result<R, P>,
    count: impl FnOnce(&R) -> usize,
    mut slots: impl Iterator<Item = usize>,
) -> Result<R, BatchError<E, P>> {
    // A failed policy can also swap observations and random streams across lanes.
    if inputs.iter().any(|input| slots.next() != Some(input.index)) {
        inputs.sort_unstable_by_key(|input| input.index);
        return Err(BatchError::Order);
    }
    let rows = result.map_err(BatchError::Policy)?;
    let received = count(&rows);
    if received != inputs.len() {
        return Err(BatchError::Count {
            expected: inputs.len(),
            received,
        });
    }
    Ok(rows)
}

// The slot map must be strictly increasing so an accidental permutation can be undone.
pub(in crate::rl) fn step_indexed<E, P>(
    runners: &mut [Runner<E>],
    policy: &mut P,
    out: &mut Vec<BatchSample<E, P>>,
    slot: impl Fn(usize) -> usize,
) -> Result<(), BatchError<E::Error, P::Error>>
where
    E: Env<Observation: Clone>,
    P: BatchPolicy<E::Observation, Action = E::Action>,
{
    out.clear();
    if runners.is_empty() {
        return Ok(());
    }
    let mut inputs = Vec::with_capacity(runners.len());
    for (index, runner) in runners.iter_mut().enumerate() {
        let observation = match runner.take_observation() {
            Ok(obs) => obs,
            Err(error) => {
                restore(runners, inputs);
                return Err(BatchError::Lane {
                    index: slot(index),
                    error: RunError::Reset(error),
                });
            }
        };
        inputs.push(BatchInput {
            index: slot(index),
            observation,
            first: runner.elapsed == 0,
            rng: runner.actions.clone(),
        });
    }
    let decisions = match decide::<_, P, E::Error>(&mut inputs, policy, (0..).map(&slot)) {
        Ok(rows) => rows,
        Err(e) => {
            restore(runners, inputs);
            return Err(e);
        }
    };
    let mut inputs = inputs.into_iter();
    let mut lanes = runners.iter_mut();
    for (index, ((runner, input), decision)) in lanes
        .by_ref()
        .zip(inputs.by_ref())
        .zip(decisions)
        .enumerate()
    {
        match runner.apply(input.observation, decision, input.rng) {
            Ok(row) => out.push(row),
            Err(error) => {
                restore(lanes.into_slice(), inputs);
                return Err(BatchError::Lane {
                    index: slot(index),
                    error,
                });
            }
        }
    }
    Ok(())
}

/// Collect a fixed number of decisions per runner. The outer vector follows the runners and each inner vector is chronological, ready for [`crate::rl::returns::gae`] or n-step returns. Clears the previous rows while retaining buffer space. A zero horizon or no runners is valid.
///
/// # Errors
///
/// On a [`step_batch`] error every successful transition is still available, including all earlier lanes of a partially completed step. Some lanes can then have one more row.
pub fn collect_batch<E, P>(
    runners: &mut [Runner<E>],
    policy: &mut P,
    horizon: usize,
    out: &mut Vec<Vec<BatchSample<E, P>>>,
) -> Result<(), BatchError<E::Error, P::Error>>
where
    E: Env<Observation: Clone>,
    P: BatchPolicy<E::Observation, Action = E::Action>,
{
    collect_batch_with(runners, policy, horizon, out, |info, _| info)
}

fn map_info<O, A, R, I, T>(
    row: Transition<O, A, R, I>,
    map: impl FnOnce(I) -> T,
) -> Transition<O, A, R, T> {
    Transition {
        observation: row.observation,
        action: row.action,
        info: map(row.info),
        next: row.next,
    }
}

/// Collect as in [`collect_batch`] and build each row's metadata after the action.
///
/// `combine` receives the policy label and the environment after a successful step, before another step or reset can overwrite its results. Calls follow lane order within each round, including any partial final round.
///
/// For example, `|label, env| (label, env.last().copied())` retains the duration, raw reward and stop reason of an [`OptionEnv`](crate::rl::options::OptionEnv) decision.
///
/// # Errors
///
/// As for [`collect_batch`]. Failed or skipped steps never call `combine`.
pub fn collect_batch_with<E, P, I>(
    runners: &mut [Runner<E>],
    policy: &mut P,
    horizon: usize,
    out: &mut Vec<Vec<Experience<E, I>>>,
    mut combine: impl FnMut(P::Info, &E) -> I,
) -> Result<(), BatchError<E::Error, P::Error>>
where
    E: Env<Observation: Clone>,
    P: BatchPolicy<E::Observation, Action = E::Action>,
{
    out.resize_with(runners.len(), Vec::new);
    for lane in &mut *out {
        lane.clear();
    }
    if runners.is_empty() {
        return Ok(());
    }
    let mut rows = Vec::with_capacity(runners.len());
    for _ in 0..horizon {
        let result = step_batch(runners, policy, &mut rows);
        for ((lane, row), runner) in out.iter_mut().zip(rows.drain(..)).zip(runners.iter()) {
            lane.push(map_info(row, |info| combine(info, runner.env())));
        }
        result?;
    }
    Ok(())
}
