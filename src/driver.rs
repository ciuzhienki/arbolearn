//! Drivers: the loops that connect searches to evaluators. The core never calls an evaluator itself.

use crate::game::{Game, Utility};
use crate::search::{Error, Evaluation, Outcome, Proof, Request, Search, StepReport};

mod _actor_critic;
pub use _actor_critic::ActorCritic;
mod _symmetry;
pub use _symmetry::{Symmetry, SymmetryEvaluator, evaluate_symmetries};
pub(crate) mod _batch;
pub(crate) mod _parallel;

/// The value of one evaluated state, its legal actions as `legal_actions` lists them, in any order, and one prior per action in the same order.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluated<A, U> {
    pub value: U,
    pub actions: Vec<A>,
    pub priors: Vec<f32>,
}

impl<A, U: Copy> Evaluated<A, U> {
    /// Borrows this row for [`Search::resolve`] or [`Search::resolve_exact`] without copying the action and prior vectors.
    #[must_use]
    pub fn as_evaluation(&self) -> Evaluation<'_, A, U> {
        Evaluation {
            value: self.value,
            actions: &self.actions,
            priors: &self.priors,
        }
    }
}

/// Evaluates batches of states: a neural network on a device, random rollouts, or an exact solver.
pub trait Evaluator<G: Game> {
    /// Writes one evaluation per state of `batch` into `out`, in order; `out` arrives cleared.
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, G::Utility>>);

    /// Returns a solver's proof for row `index` of the last batch, or `None` for an estimate. When the output count matches the input count, drivers call this once per row in order, on the same thread as [`Self::evaluate`]. A solver can keep a parallel vector and return `self.proofs.get_mut(index).and_then(Option::take)`.
    ///
    /// Only return a proof under the conditions of [`Search::resolve_exact`]. The default leaves every evaluation as an estimate.
    fn take_proof(&mut self, _index: usize) -> Option<Proof<G::Action>> {
        None
    }
}

/// A rules evaluator with equal prior weights and a zero leaf value for every player. The [`Game`] supplies terminal payoffs and chance probabilities.
///
/// ```
/// use arbolearn::driver::{self, Uniform};
/// use arbolearn::game::Game;
/// use arbolearn::search::{Config, Error, Search, Spec};
///
/// fn choose<G: Game>(position: G, visits: u32) -> Result<Option<G::Action>, Error> {
///     let mut tree = Search::new(position, Config::default());
///     tree.begin(Spec::halving(visits))?;
///     driver::single(&mut tree, &mut Uniform, 1, || false)?;
///     Ok(tree.outcome().played_action())
/// }
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Uniform;

impl Uniform {
    /// Evaluate a single request in the order returned by [`Game::legal_actions`]. Use [`Evaluated::as_evaluation`] to resolve it or replace the value with a stronger estimate first.
    #[must_use]
    pub fn predict<G: Game>(state: &G) -> Evaluated<G::Action, G::Utility> {
        let mut actions = Vec::new();
        state.legal_actions(&mut actions);
        Evaluated {
            value: G::Utility::zero(),
            priors: vec![1.0; actions.len()],
            actions,
        }
    }
}

impl<G: Game> Evaluator<G> for Uniform {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, G::Utility>>) {
        out.extend(batch.iter().copied().map(Self::predict));
    }
}

/// Runs many searches together, a packet of up to `k` visits per unfinished search per round, but no more than [`Search::packet_limit`], with one evaluator call per round, until every search finishes or `stop` returns true.
///
/// This is the driver for self-play, arenas, and batch analysis. With `k = 1` every search behaves as the sequential algorithm and the batch size is the number of searches; a small `k > 1` is the hybrid driver, for few games per device.
///
/// # Errors
///
/// Returns [`Error::NotDrained`] for a search with requests in flight that the driver does not own, [`Error::EvaluationCount`] when the evaluator returns too few or too many evaluations, and otherwise the first protocol error of `resolve`, which indicates a bug in the evaluator, such as a wrong number of priors.
pub fn lockstep<G, E, S>(
    searches: &mut [Search<G>],
    evaluator: &mut E,
    k: u32,
    stop: S,
) -> Result<(), Error>
where
    G: Game,
    E: Evaluator<G>,
    S: FnMut() -> bool,
{
    _batch::lockstep(searches, evaluator, k, usize::MAX, stop)
}

/// Runs [`lockstep`] with at most `max_rows` requests per evaluator call. Zero means one row.
///
/// Each tree still routes its full packet for the round. Batches preserve tree and request order and may split a packet. The stop callback runs between rounds. An evaluator whose output for each state is independent of its batch returns the same search results as [`lockstep`].
///
/// # Errors
///
/// Returns the same errors as [`lockstep`]. Earlier accepted rows stay committed. Cancel outstanding requests before retrying.
pub fn lockstep_bounded<G, E>(
    searches: &mut [Search<G>],
    evaluator: &mut E,
    k: u32,
    max_rows: usize,
    stop: impl FnMut() -> bool,
) -> Result<(), Error>
where
    G: Game,
    E: Evaluator<G>,
{
    _batch::lockstep(searches, evaluator, k, max_rows, stop)
}

/// Runs [`lockstep_bounded`] with a separate pause test for each search. Pass [`usize::MAX`] for an unbounded batch.
///
/// Before each round, including the first, `pause` receives the original slice index and the drained outcome of each remaining search, in order. Returning true removes that search for the rest of this call. Other searches continue. Resume with the same evaluator without calling [`Search::begin`].
///
/// A search can finish inside a round. Read its final outcome on return. Use `k = 1` to pause at an exact visit count. An evaluator whose outputs depend on batch composition or previous calls can give different results after a pause.
///
/// ```
/// use arbolearn::{driver::{lockstep, lockstep_until, Evaluator}, game::Game, search::{Error, Search}};
///
/// fn checkpoint<G: Game>(trees: &mut [Search<G>], eval: &mut impl Evaluator<G>) -> Result<(), Error> {
///     // Inspect the first tree at 32 new visits and the others at 64.
///     lockstep_until(trees, eval, 1, 128, |i, out| {
///         out.visits().1 >= if i == 0 { 32 } else { 64 }
///     })?;
///     for tree in trees.iter() {
///         println!("{:?}", tree.outcome().played_action());
///     }
///     lockstep(trees, eval, 1, || false)
/// }
/// ```
///
/// # Errors
///
/// Returns the same errors as [`lockstep_bounded`]. Outstanding requests are rejected before calling `pause`.
///
/// # Panics
///
/// If `pause` unwinds, every tree is still drained at the start of that round.
pub fn lockstep_until<G: Game, E: Evaluator<G>>(
    searches: &mut [Search<G>],
    evaluator: &mut E,
    k: u32,
    max_rows: usize,
    mut pause: impl FnMut(usize, Outcome<'_, G>) -> bool,
) -> Result<(), Error> {
    _batch::lockstep_until(searches, evaluator, k, max_rows, |i, s| {
        pause(i, s.outcome())
    })
}

/// Runs [`lockstep`] on groups of up to `group_size` independent trees. Each evaluator owns one group at a time and takes the next available group when it finishes. Zero group size means one tree.
///
/// Each group keeps its order within the input slice. With identical, stateless evaluators, fixed groups, and no early interruption, varying the worker count preserves each tree's results. Evaluators that depend on previous calls may see different groups. Each worker polls `stop` between rounds. The first true result stops all workers after their current rounds.
///
/// # Errors
///
/// Returns [`Error::NotDrained`] before starting any work if a search already has requests, or [`Error::EvaluationCount`] for a nonempty slice without evaluators. A protocol error stops the other groups at round boundaries. Accepted results stand. Cancel pending requests before retrying.
///
/// # Panics
///
/// Waits for the other workers before propagating a panic from an evaluator or stop callback.
pub fn lockstep_parallel<G, E>(
    searches: &mut [Search<G>],
    evaluators: &mut [E],
    k: u32,
    group_size: usize,
    stop: impl Fn() -> bool + Sync,
) -> Result<(), Error>
where
    G: Game + Send,
    G::Action: Send,
    G::Utility: Send,
    E: Evaluator<G> + Send,
{
    _parallel::run(searches, evaluators, k, group_size, stop)
}

/// Runs one search in batches of up to `k` visits, but no more than [`Search::packet_limit`], until it finishes or `stop` returns true.
///
/// Each round calls `step` with the visits that earlier calls of the round did not place, until a call places nothing, then evaluates every request of the round in one batch. This is the driver for match play, analysis, and solving, where one search must fill the device; the batch is as wide as the frontier allows, as `docs/design/allocation.md` explains. It keeps one batch in flight; [`threaded`] keeps several.
///
/// # Errors
///
/// Returns [`Error::NotDrained`] for a search with requests in flight that the driver does not own, [`Error::EvaluationCount`] when the evaluator returns too few or too many evaluations, and otherwise the first protocol error of `resolve`, which indicates a bug in the evaluator, such as a wrong number of priors.
pub fn single<G, E, S>(
    search: &mut Search<G>,
    evaluator: &mut E,
    k: u32,
    mut stop: S,
) -> Result<(), Error>
where
    G: Game,
    E: Evaluator<G>,
    S: FnMut() -> bool,
{
    _batch::single(search, evaluator, k, |_| stop())
}

/// Runs [`single`] with a read-only progress check before each round, including the first. Return true to pause the drained search, then resume with the same evaluator without calling [`Search::begin`].
///
/// The first view can precede the root evaluation. Counts can repeat, and a round can finish the search without another callback. Read [`Search::outcome`] on return for the final result. Use `k = 1` for visit-level checkpoints.
///
/// ```
/// use arbolearn::{driver::{single, single_until, Evaluator}, game::Game, search::{Error, Search, Spec}};
///
/// fn inspect<G: Game>(search: &mut Search<G>, eval: &mut impl Evaluator<G>) -> Result<(), Error> {
///     search.begin(Spec::halving(128))?;
///     single_until(search, eval, 1, |out| out.visits().1 >= 32)?;
///     if let Some(phase) = search.outcome().halving() {
///         println!("{} moves left, quota {:?}", phase.survivor_count(), phase.quota());
///     }
///     single(search, eval, 1, || false)
/// }
/// ```
///
/// # Errors
///
/// Returns the same errors as [`single`]. Outstanding requests are rejected before calling `stop`.
pub fn single_until<G: Game, E: Evaluator<G>>(
    search: &mut Search<G>,
    evaluator: &mut E,
    k: u32,
    mut stop: impl FnMut(Outcome<'_, G>) -> bool,
) -> Result<(), Error> {
    _batch::single(search, evaluator, k, |s| stop(s.outcome()))
}

/// Runs one search with one evaluator per thread, keeping up to one batch of up to `k` visits in flight on each, until the search finishes or `stop` returns true.
///
/// The calling thread owns the search: it routes a batch, hands it to a free evaluator thread, and routes the next while the first is evaluated, until every evaluator thread holds a batch or the visits in flight of the search reach [`Search::packet_limit`]; then it waits for the oldest batch and resolves it. Batches return in the order in which they were sent and each evaluator receives them in a fixed turn, so a run is reproducible whenever the evaluators are; with one evaluator it is [`single`]. Visits in flight count in allocation and not in values, so the batches spread over the tree without virtual loss (`docs/design/runtime.md`, threads). When `stop` returns true, the batches in flight are resolved before the driver returns, so the search is drained.
///
/// # Errors
///
/// Returns [`Error::NotDrained`] for a search with requests in flight that the driver does not own, [`Error::EvaluationCount`] when an evaluator returns too few or too many evaluations, or when `evaluators` is empty, and otherwise the first protocol error of `resolve`.
///
/// # Panics
///
/// Propagates a panic from an evaluator or the stop callback after collecting outstanding batches.
pub fn threaded<G, E, S>(
    search: &mut Search<G>,
    evaluators: &mut [E],
    k: u32,
    stop: S,
) -> Result<(), Error>
where
    G: Game + Send,
    G::Action: Send,
    G::Utility: Send,
    E: Evaluator<G> + Send,
    S: FnMut() -> bool,
{
    _batch::threaded(search, evaluators, k, _batch::Order::Submitted, stop)
}

/// Resolves each batch as soon as a worker returns it. A fast evaluator can take another batch while a slower one is still busy.
///
/// The caller owns the search and routes at most one batch per evaluator, respecting [`Search::packet_limit`]. Timing can change the search even with a fixed seed. Use [`threaded`] for submission order. A normal stop still waits for all dispatched work.
///
/// # Errors
///
/// Returns the same errors as [`threaded`]. Results accepted before a failure remain committed. Cancel outstanding requests before retrying.
///
/// # Panics
///
/// Propagates a panic from an evaluator or the stop callback after collecting outstanding batches.
pub fn threaded_ready<G, E, S>(
    search: &mut Search<G>,
    evaluators: &mut [E],
    k: u32,
    stop: S,
) -> Result<(), Error>
where
    G: Game + Send,
    G::Action: Send,
    G::Utility: Send,
    E: Evaluator<G> + Send,
    S: FnMut() -> bool,
{
    _batch::threaded(search, evaluators, k, _batch::Order::Ready, stop)
}

impl<G: Game, E: Evaluator<G>> _batch::Target<E> for Search<G> {
    type Input = G;
    type Output = Evaluated<G::Action, G::Utility>;
    type Proof = Proof<G::Action>;

    fn drained(&self) -> bool {
        self.drained()
    }

    fn packet_limit(&self) -> u32 {
        self.packet_limit()
    }

    fn in_flight(&self) -> u32 {
        self.in_flight()
    }

    fn step(&mut self, k: u32, requests: &mut Vec<Request<G>>) -> StepReport {
        self.step(k, requests)
    }

    fn evaluate(evaluator: &mut E, batch: &[&G], out: &mut Vec<Self::Output>) {
        evaluator.evaluate(batch, out);
    }

    fn take_proof(evaluator: &mut E, index: usize) -> Option<Self::Proof> {
        evaluator.take_proof(index)
    }

    fn combine_root(&self, count: usize) -> bool {
        self.combine_root(count)
    }

    fn finish_batch(&mut self) {
        self.finish_batch();
    }

    fn accept(
        &mut self,
        request: &Request<G>,
        result: &Self::Output,
        proof: Option<&Self::Proof>,
        together: bool,
    ) -> Result<(), Error> {
        if cfg!(debug_assertions) && !lists_legal_actions(self, &request.state, &result.actions) {
            return Err(Error::InvalidActions);
        }
        self.resolve_rules(request.token, result.as_evaluation(), proof, together)
    }
}

/// Whether `actions` are the legal actions of `state` in some order. The search takes the actions from the evaluator without listing them again, so the drivers check them in debug builds. At a chance state the search reads only the value, so any actions pass.
fn lists_legal_actions<G: Game>(search: &Search<G>, state: &G, actions: &[G::Action]) -> bool {
    if state.chance_outcomes(&mut Vec::new()) {
        return true;
    }
    let mut legal = Vec::new();
    state.legal_actions(&mut legal);
    search.same_actions(&legal, actions)
}
