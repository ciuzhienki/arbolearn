//! Evaluation requests and the reusable path slots that track them.

use super::{_store::NONE, Error, Search};
use crate::search::Environment;
use std::cell::Cell;
use std::sync::Mutex;

/// Identifies one request. A returned token expires even if a later request reuses the same slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Token {
    pub(super) index: u32,
    pub(super) generation: u32,
    pub(super) request: u64,
}

/// One response paired with the token it answers, for [`Search::resolve_batch`] or [`crate::model::ModelSearch::resolve_batch`].
pub type Reply<T> = (Token, T);

/// The first rejected row of a batch. No reply from the batch has been installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchError {
    /// Zero-based index in the supplied slice.
    pub index: usize,
    /// The protocol error for this row.
    pub error: Error,
}

impl From<BatchError> for Error {
    fn from(rejected: BatchError) -> Self {
        rejected.error
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::HalvingWithoutBudget => "sequential halving requires a visit budget",
            Self::InvalidExploration => "invalid exploration or value transform parameters",
            Self::UnknownToken => "the request is no longer in flight",
            Self::StaleToken => "the request belongs to a previous search generation",
            Self::PriorCount => "the prior count differs from the expected action count",
            Self::InvalidActions => "the action list does not match the legal moves",
            Self::NonFinitePrior => "a policy prior is nonfinite",
            Self::NonFiniteValue => "a player value is nonfinite",
            Self::InvalidProof => "an exact result lacks valid bounds or a proof",
            Self::InvalidPlayer => "the player index is outside the utility vector",
            Self::DuplicateAction => "a move or chance outcome occurs more than once",
            Self::InvalidProbability => {
                "chance weights must be finite and nonnegative with positive total mass"
            }
            Self::InvalidDiscount => "the continuation discount must be in [0, 1]",
            Self::EvaluationCount => "the evaluation count differs from the request count",
            Self::NotDrained => "the search still has outstanding visits or requests",
            Self::UnknownAction => "the move is absent from the root action list",
            Self::IllegalAction => "the move is illegal on this path",
        })
    }
}

impl std::error::Error for Error {}

impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "evaluation {} failed ({})", self.index, self.error)
    }
}

impl std::error::Error for BatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// A state to evaluate.
#[derive(Clone, Debug)]
pub struct Request<G> {
    pub token: Token,
    pub state: G,
}

/// The result of evaluating a request.
#[derive(Clone, Copy, Debug)]
pub struct Evaluation<'a, A, U> {
    /// The value of the state for every player.
    pub value: U,
    /// The actions that `legal_actions` lists for the requested state, in any order. An evaluator that computes priors lists them anyway, so the search takes them from it instead of listing them again when it creates the node.
    pub actions: &'a [A],
    /// One prior per action of `actions`, in the same order.
    pub priors: &'a [f32],
}

// Normalize over all legal actions before masking. Round once, as for a stored edge. The flag lets the store skip a separate array for uniform priors.
pub(crate) fn decision_priors(priors: &[f32]) -> (bool, impl Fn(f32) -> f32) {
    // Use positive zero for both signs so that `total_cmp` preserves ties.
    let weight = |p: f32| if p > 0. { f64::from(p) } else { 0. };
    let total: f64 = priors.iter().copied().map(weight).sum();
    let uniform = 1. / priors.len().max(1) as f32;
    let flat =
        total == 0. || matches!(priors, [first, rest @ ..] if rest.iter().all(|p| p == first));
    (flat, move |p| {
        if total > 0. {
            (weight(p) / total) as f32
        } else {
            uniform
        }
    })
}

/// A solver's certificate for the value in an [`Evaluation`]. The solver must establish every player's value for the entire state, independently of history, root exclusions, and tie breaking.
///
/// The length counts moves to the end, taking the longest continuation at chance nodes. Supply the variance of returns under proven play in `luck` when tracking variance in a stochastic game.
#[derive(Clone, Debug, PartialEq)]
pub struct Proof<A> {
    /// An optimal legal action at a decision, or `None` at a chance node.
    pub action: Option<A>,
    /// At least one move, since terminals need no evaluation.
    pub length: u32,
    /// A finite nonnegative variance for each player. Empty means zero for every player.
    pub luck: Vec<f64>,
}

impl<A> Proof<A> {
    /// Certifies a decision and the action that attains its value.
    #[must_use]
    pub fn decision(action: A, length: u32) -> Self {
        Self {
            action: Some(action),
            length,
            luck: Vec::new(),
        }
    }

    /// Certifies the expectation of a chance node evaluated as an afterstate.
    #[must_use]
    pub fn chance(length: u32) -> Self {
        Self {
            action: None,
            length,
            luck: Vec::new(),
        }
    }
}

/// The path of a request: the edges from the root to the node it evaluates.
#[derive(Clone, Debug, Default)]
pub(super) struct Path {
    pub(super) steps: Vec<(u32, u32)>,
    pub(super) leaf: u32,
    pub(super) request: Option<u64>,
    /// Under [`super::Spill::Root`], visits counted in flight on edges without being placed, as `(node, edge, count)`, until this request resolves.
    pub(super) held: Vec<(u32, u32, u32)>,
}

/// Each thread reserves a block of request numbers at a time, so searches can issue tokens independently even when a driver moves a search between threads or clones one with requests in flight.
pub(crate) fn next_request_id() -> u64 {
    const BLOCK: u64 = 1 << 16;
    static NEXT: Mutex<u64> = Mutex::new(0);
    thread_local! {
        static LOCAL: Cell<u64> = const { Cell::new(0) };
    }
    LOCAL.with(|local| {
        let mut id = local.get();
        if id.is_multiple_of(BLOCK) {
            let mut next = NEXT.lock().unwrap_or_else(|error| error.into_inner());
            id = *next;
            *next = next.wrapping_add(BLOCK);
        }
        local.set(id.wrapping_add(1));
        id
    })
}

impl<G: Environment> Search<G> {
    /// Validate every token before using its slot as a unique key. A late reply can name a slot that is live again.
    pub(super) fn check_batch<T, V>(
        &self,
        replies: &[Reply<T>],
        mut check: impl FnMut(Token, u32, &T) -> Result<V, Error>,
    ) -> Result<Vec<V>, BatchError> {
        let mut storage = crate::_slots::SlotStorage::for_requests(self.paths.len(), replies.len());
        let mut seen = storage.marks();
        let mut sparse = std::collections::HashSet::new();
        let mut ready = Vec::with_capacity(replies.len());
        for (index, &(token, ref result)) in replies.iter().enumerate() {
            let reject = |error| BatchError { index, error };
            let leaf = self.requested_leaf(token).map_err(reject)?;
            if !seen
                .insert(token.index as usize)
                .unwrap_or_else(|| sparse.insert(token.index))
            {
                return Err(reject(Error::UnknownToken));
            }
            ready.push(check(token, leaf, result).map_err(reject)?);
        }
        Ok(ready)
    }

    /// The number of requests awaiting a response, including an uncharged root evaluation.
    /// Unlike [`Self::in_flight`], this counts work for the evaluator.
    #[must_use]
    pub fn pending_requests(&self) -> usize {
        self.paths.len() - self.free_paths.len()
    }

    pub(super) fn has_requests(&self) -> bool {
        self.pending_requests() != 0
    }

    fn root_slot(&self, edge: u32) -> Option<usize> {
        self.store.local_slot(self.store.node(self.root)?, edge)
    }

    /// Only the first step of a request claims a visit at the root, even on a cycle.
    pub(super) fn placed_in_flight(&self, edge: u32) -> u32 {
        if self.in_flight == 0 {
            return 0;
        }
        if let [only] = self.paths.as_slice() {
            return u32::from(only.steps.first() == Some(&(self.root, edge)));
        }
        let Some(slot) = self.root_slot(edge) else {
            return 0;
        };
        // A batch that drains before anyone reads the live ranking needs no pending index.
        let counts = self.root_pending.get_or_init(|| {
            let mut counts = Vec::new();
            for path in &self.paths {
                if path.request.is_some()
                    && let Some(&(_, first)) = path.steps.first()
                    && let Some(i) = self.root_slot(first)
                {
                    Self::count_pending(&mut counts, i);
                }
            }
            counts
        });
        counts.get(slot).copied().unwrap_or(0)
    }

    fn pending_slot(&mut self, steps: &[(u32, u32)]) -> Option<(&mut Vec<u32>, usize)> {
        let counts = self.root_pending.get_mut()?;
        let &(_, edge) = steps.first()?;
        let slot = self.store.local_slot(self.store.node(self.root)?, edge)?;
        Some((counts, slot))
    }

    fn count_pending(counts: &mut Vec<u32>, slot: usize) {
        if slot >= counts.len() {
            counts.resize(slot + 1, 0);
        }
        if let Some(count) = counts.get_mut(slot) {
            *count += 1;
        }
    }

    /// Records a new path and returns its token.
    pub(super) fn open_path(&mut self, steps: &[(u32, u32)], leaf: u32) -> Token {
        let index = self.free_paths.pop().unwrap_or_else(|| {
            self.paths.push(Path::default());
            u32::try_from(self.paths.len() - 1).unwrap_or(NONE)
        });
        if let Some(node) = self.store.node_mut(leaf) {
            debug_assert_eq!(node.pending, NONE);
            node.pending = index;
        }
        // Once materialized, keep the index current across arbitrary returns and cancellations.
        if let Some((counts, i)) = self.pending_slot(steps) {
            Self::count_pending(counts, i);
        }
        let request = next_request_id();
        if let Some(slot) = self.paths.get_mut(index as usize) {
            slot.steps.clear();
            slot.steps.extend_from_slice(steps);
            slot.leaf = leaf;
            slot.request = Some(request);
            slot.held.clear();
        }
        Token {
            index,
            generation: self.generation,
            request,
        }
    }

    /// Checks the token before the caller reads or changes its leaf.
    pub(super) fn requested_leaf(&self, token: Token) -> Result<u32, super::Error> {
        if token.generation != self.generation {
            return Err(super::Error::StaleToken);
        }
        self.paths
            .get(token.index as usize)
            .filter(|p| p.request == Some(token.request))
            .map(|p| p.leaf)
            .ok_or(super::Error::UnknownToken)
    }

    /// Closes a validated request. Its path can be backed up or returned to the budget on cancellation.
    pub(super) fn close_path(&mut self, index: u32) -> Path {
        self.waiting = false;
        let path = self
            .paths
            .get_mut(index as usize)
            .map(std::mem::take)
            .unwrap_or_default();
        if let Some(leaf) = self.store.node_mut(path.leaf) {
            leaf.pending = NONE;
        }
        if let Some((counts, i)) = self.pending_slot(&path.steps)
            && let Some(count) = counts.get_mut(i)
        {
            *count -= 1;
        }
        self.release_held(&path.held);
        self.free_paths.push(index);
        path
    }

    pub(super) fn recycle_path(&mut self, index: u32, mut path: Path) {
        path.request = None;
        path.steps.clear();
        path.held.clear();
        if let Some(slot) = self.paths.get_mut(index as usize) {
            *slot = path;
        }
    }
}
