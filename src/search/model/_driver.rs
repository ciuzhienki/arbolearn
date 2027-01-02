//! Recurrent inference using the same batch scheduling as the rules drivers.

use super::{Input, ModelOutcome, ModelSearch, Prediction, Transition};
use crate::driver::{_batch, _parallel};
use crate::game::Utility;
use crate::search::{Error, Request, StepReport};
use std::fmt::Debug;

/// Evaluates batches of parent handles and actions. All evaluators driving one search must share the handle space.
pub trait Evaluator<H, A, U> {
    /// Appends one transition per input in order. The output buffer arrives empty.
    fn evaluate(&mut self, batch: &[&Input<H, A>], out: &mut Vec<Transition<H, A, U>>);

    /// Evaluate a complete expansion or part of one while the parent
    /// handles remain live. The ordering and output contract are the
    /// same as [`Self::evaluate`]. Multiple inputs may borrow one parent.
    ///
    /// The default adapts to the owned requests used by asynchronous
    /// drivers. Override this when copying a state per action is costly.
    /// Only handles returned in `out` transfer to the caller.
    fn evaluate_borrowed(&mut self, batch: &[Input<&H, A>], out: &mut Vec<Transition<H, A, U>>)
    where
        H: Clone,
        A: Copy,
    {
        let inputs: Vec<_> = batch
            .iter()
            .map(|input| Input {
                parent: input.parent.clone(),
                action: input.action,
            })
            .collect();
        self.evaluate(&inputs.iter().collect::<Vec<_>>(), out);
    }
}

/// Batches recurrent inference across searches, as [`crate::driver::lockstep`] does for games.
///
/// # Errors
///
/// Rejects outstanding requests, a wrong result count, or an invalid transition. Cancel outstanding requests before retrying a failed batch. Collect unused handles with [`ModelSearch::take_released`] on each search. The first participating search collects any surplus results.
///
/// # Panics
///
/// If the evaluator unwinds, the driver retires every handle in its output buffer before propagating the panic.
pub fn lockstep<H, A, U, E>(
    searches: &mut [ModelSearch<H, A, U>],
    evaluator: &mut E,
    k: u32,
    stop: impl FnMut() -> bool,
) -> Result<(), Error>
where
    H: Clone,
    A: Copy + Eq + Debug,
    U: Utility,
    E: Evaluator<H, A, U>,
{
    _batch::lockstep(searches, evaluator, k, usize::MAX, stop)
}

/// Limits each recurrent batch to `max_rows` inputs, as in [`crate::driver::lockstep_bounded`]. Zero means one row. The stop callback runs between complete rounds.
///
/// # Errors
///
/// Returns the same errors as [`lockstep`]. The first search in the failing batch collects any surplus handles.
///
/// # Panics
///
/// Retires outputs of an interrupted batch as in [`lockstep`]. Earlier completed batches remain committed.
pub fn lockstep_bounded<H, A, U, E>(
    searches: &mut [ModelSearch<H, A, U>],
    evaluator: &mut E,
    k: u32,
    max_rows: usize,
    stop: impl FnMut() -> bool,
) -> Result<(), Error>
where
    H: Clone,
    A: Copy + Eq + Debug,
    U: Utility,
    E: Evaluator<H, A, U>,
{
    _batch::lockstep(searches, evaluator, k, max_rows, stop)
}

#[cfg(any(feature = "rl", test))]
type OnPrediction<'a, H, A, U> = _batch::Adjust<'a, ModelSearch<H, A, U>, Transition<H, A, U>>;

// A fresh planner supplies a finite budget and has no pause callback.
// Merge only visits equivalent to the requested serial schedule.
#[cfg(any(feature = "rl", test))]
pub(crate) fn plan<H, A, U, E>(
    searches: &mut [ModelSearch<H, A, U>],
    evaluator: &mut E,
    packet: u32,
    limit: usize,
    adjust: Option<&OnPrediction<'_, H, A, U>>,
) -> Result<(), Error>
where
    H: Clone,
    A: Copy + Eq + Debug,
    U: Utility,
    E: Evaluator<H, A, U>,
{
    _batch::schedule(
        searches,
        evaluator,
        |tree| {
            if packet <= 1 {
                tree.serial_packet()
            } else {
                let bound = packet.min(tree.packet_limit());
                // A fresh planner drains the previous round and never retries a
                // cancelled leaf. Route the last slots in smaller packets so a
                // cached visit cannot jump ahead of a blocked expansion.
                match tree.core.config.node_limit {
                    Some(cap) => {
                        let used = u32::try_from(tree.core.store.nodes.len()).unwrap_or(u32::MAX);
                        bound.min(cap.saturating_sub(used).max(1))
                    }
                    None => bound,
                }
            }
        },
        limit,
        |_, _| {},
        adjust,
    )
}

/// Runs [`lockstep_bounded`] with a per-search pause test, as in [`crate::driver::lockstep_until`]. Return true to pause only the tree at the given slice index. Use [`usize::MAX`] for an unbounded batch.
///
/// # Errors
///
/// Returns the same errors as [`lockstep_bounded`]. Outstanding requests are rejected before calling `pause`.
///
/// # Panics
///
/// If `pause` unwinds, all searches remain drained. Evaluator panics retire output handles as in [`lockstep`].
pub fn lockstep_until<H, A, U, E>(
    searches: &mut [ModelSearch<H, A, U>],
    evaluator: &mut E,
    k: u32,
    max_rows: usize,
    mut pause: impl FnMut(usize, ModelOutcome<'_, A, U>) -> bool,
) -> Result<(), Error>
where
    H: Clone,
    A: Copy + Eq + Debug,
    U: Utility,
    E: Evaluator<H, A, U>,
{
    _batch::lockstep_until(searches, evaluator, k, max_rows, |i, s| {
        pause(i, s.outcome())
    })
}

/// Runs groups of independent model searches as in [`crate::driver::lockstep_parallel`]. All evaluators must share one handle space. A worker owns its group until completion or a stop.
///
/// # Errors
///
/// Returns the same errors as [`lockstep`] and [`Error::EvaluationCount`] for nonempty input without evaluators. Cancel pending requests before retrying and collect unused handles on each search.
///
/// # Panics
///
/// Retires handles in the interrupted output buffer and waits for other workers before propagating the panic.
pub fn lockstep_parallel<H, A, U, E>(
    searches: &mut [ModelSearch<H, A, U>],
    evaluators: &mut [E],
    k: u32,
    group_size: usize,
    stop: impl Fn() -> bool + Sync,
) -> Result<(), Error>
where
    H: Clone + Send,
    A: Copy + Eq + Debug + Send,
    U: Utility + Send,
    E: Evaluator<H, A, U> + Send,
{
    _parallel::run(searches, evaluators, k, group_size, stop)
}

/// Fills one batch at a time from one model search, as in [`crate::driver::single`].
///
/// # Errors
///
/// Returns the same errors as [`lockstep`].
///
/// # Panics
///
/// Retires outputs of an interrupted batch as in [`lockstep`].
pub fn single<H, A, U, E>(
    search: &mut ModelSearch<H, A, U>,
    evaluator: &mut E,
    k: u32,
    mut stop: impl FnMut() -> bool,
) -> Result<(), Error>
where
    H: Clone,
    A: Copy + Eq + Debug,
    U: Utility,
    E: Evaluator<H, A, U>,
{
    _batch::single(search, evaluator, k, |_| stop())
}

/// Runs [`single`] with a read-only check before each recurrent inference round, as in [`crate::driver::single_until`]. Return true to pause. Read [`ModelSearch::outcome`] on return for the final result.
///
/// # Errors
///
/// Returns the same errors as [`single`]. Outstanding requests are rejected before calling `stop`.
pub fn single_until<H, A, U, E>(
    search: &mut ModelSearch<H, A, U>,
    evaluator: &mut E,
    k: u32,
    mut stop: impl FnMut(ModelOutcome<'_, A, U>) -> bool,
) -> Result<(), Error>
where
    H: Clone,
    A: Copy + Eq + Debug,
    U: Utility,
    E: Evaluator<H, A, U>,
{
    _batch::single(search, evaluator, k, |s| stop(s.outcome()))
}

/// Pipelines recurrent batches and resolves them in submission order, as in [`crate::driver::threaded`]. A stop drains all outstanding batches.
///
/// # Errors
///
/// Returns the same errors as [`lockstep`] and [`Error::EvaluationCount`] when there are no evaluators.
///
/// # Panics
///
/// Propagates an evaluator or stop callback panic after collecting partial and outstanding results.
pub fn threaded<H, A, U, E>(
    search: &mut ModelSearch<H, A, U>,
    evaluators: &mut [E],
    k: u32,
    stop: impl FnMut() -> bool,
) -> Result<(), Error>
where
    H: Clone + Send,
    A: Copy + Eq + Debug + Send,
    U: Utility + Send,
    E: Evaluator<H, A, U> + Send,
{
    _batch::threaded(search, evaluators, k, _batch::Order::Submitted, stop)
}

/// Resolves recurrent batches in completion order, as in [`crate::driver::threaded_ready`].
/// Timing can change the search. All workers must share one handle space. A stop drains outstanding work.
///
/// # Errors
///
/// Returns the same errors as [`threaded`]. Cancel pending requests before retrying. Collect unused handles with [`ModelSearch::take_released`].
///
/// # Panics
///
/// Propagates an evaluator or stop callback panic after collecting partial and outstanding results.
pub fn threaded_ready<H, A, U, E>(
    search: &mut ModelSearch<H, A, U>,
    evaluators: &mut [E],
    k: u32,
    stop: impl FnMut() -> bool,
) -> Result<(), Error>
where
    H: Clone + Send,
    A: Copy + Eq + Debug + Send,
    U: Utility + Send,
    E: Evaluator<H, A, U> + Send,
{
    _batch::threaded(search, evaluators, k, _batch::Order::Ready, stop)
}

impl<H, A, U, E> _batch::Target<E> for ModelSearch<H, A, U>
where
    H: Clone,
    A: Copy + Eq + Debug,
    U: Utility,
    E: Evaluator<H, A, U>,
{
    type Input = Input<H, A>;
    type Output = Transition<H, A, U>;
    type Proof = ();

    fn drained(&self) -> bool {
        self.drained()
    }

    fn packet_limit(&self) -> u32 {
        self.packet_limit()
    }

    fn in_flight(&self) -> u32 {
        self.in_flight()
    }

    fn step(&mut self, k: u32, requests: &mut Vec<Request<Self::Input>>) -> StepReport {
        self.step(k, requests)
    }

    fn evaluate(evaluator: &mut E, batch: &[&Self::Input], out: &mut Vec<Self::Output>) {
        evaluator.evaluate(batch, out);
    }

    fn combine_root(&self, count: usize) -> bool {
        self.core.combine_root(count)
    }

    fn finish_batch(&mut self) {
        self.core.finish_batch();
    }

    fn accept(
        &mut self,
        request: &Request<Self::Input>,
        result: &Self::Output,
        _proof: Option<&Self::Proof>,
        together: bool,
    ) -> Result<(), Error> {
        self.resolve_transition(request.token, result, together)
    }

    fn discard(&mut self, result: Self::Output) {
        match result.child {
            Prediction::Decision { handle, .. } | Prediction::Chance { handle, .. } => {
                self.released.push(handle);
            }
            Prediction::Terminal(_) => {}
        }
    }
}
