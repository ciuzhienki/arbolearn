//! One search over the graph of one game, as a state machine that never calls an evaluator.
//!
//! [`Search::step`] routes a packet of visits and emits evaluation requests, [`Search::resolve`] or [`Search::resolve_batch`] backs up the replies, and [`Search::outcome`] reads the result. Drivers in [`crate::driver`] connect searches to evaluators. The design is in `docs/design/interface.md`; chance nodes follow `docs/design/estimation.md`.

mod _backup;
#[cfg(test)]
mod _baselines;
mod _bounds;
#[cfg(test)]
mod _bounds_experiments;
mod _chance;
#[cfg(test)]
mod _driving;
#[cfg(test)]
mod _experiments;
#[cfg(test)]
mod _flight_experiments;
#[cfg(test)]
mod _graph;
#[cfg(test)]
mod _many_tests;
mod _outcome;
#[cfg(test)]
mod _paths;
#[cfg(test)]
mod _paths_review;
#[cfg(test)]
mod _protocol;
#[cfg(test)]
mod _reference;
mod _requests;
mod _reuse;
#[cfg(test)]
mod _reward_tests;
#[cfg(test)]
mod _rolit_tests;
mod _root;
mod _route;
mod _settings;
#[cfg(test)]
mod _solving;
#[cfg(test)]
mod _spill_tests;
mod _spread;
#[cfg(test)]
mod _stop_tests;
mod _store;
#[cfg(test)]
mod _tests;
#[cfg(test)]
mod _throughput;
pub mod model;

use crate::game::{Game, Utility};
use crate::rng::Rng;
use _bounds::Pruning;
pub use _outcome::{
    ActionBreakdown, ActionStats, CheckpointVote, Checkpoints, EdgeView, ExplainError, NodeKind,
    NodeView, Outcome, RevaluedAction, TrainingTargets, TreeBackend, TreeEvaluation, TreeEvidence,
    TreeProgram, TreeReader, TreeSelector, ValueBreakdown,
};
use _requests::Path;
pub use _requests::{BatchError, Evaluation, Proof, Reply, Request, Token};
pub(crate) use _requests::{decision_priors, next_request_id};
use _root::Halving;
pub use _root::HalvingView;
use _route::Classification;
pub use _route::Environment;
pub use _settings::{
    Config, Interior, LowerBound, Noise, RootPolicy, Spec, Spill, Statistics, Transform,
};
pub use _spread::Spread;
#[cfg(test)]
use _store::NONE;
use _store::{Kind, Store};

/// Why a search finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The budget is spent and no visit is in flight.
    Budget,
    /// A new node would exceed [`Config::node_limit`], and all requests have drained.
    NodeLimit,
    /// The root has one action in its support.
    SingleAction,
    /// The game at the root is over.
    TerminalRoot,
    /// No root action is left to consider.
    EmptySupport,
    /// No visit can be placed and none is in flight.
    Stuck,
    /// Bounds prove the best decision for the mover or the exact value of a chance root.
    Solved,
    /// The remaining budget cannot change the played action, and no visit is in flight; only with [`Config::stop_when_decided`].
    Decided,
}

/// The state of a search after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// More visits can be placed now.
    Running,
    /// Nothing can be placed until a request is resolved or cancelled. Polling leaves the search unchanged.
    Waiting,
    /// The search is over.
    Finished(StopReason),
}

/// What a step did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepReport {
    /// Visits placed below the root by this step.
    pub placed: u32,
    pub status: Status,
}

/// A misuse of the protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Sequential halving was asked for without a budget.
    HalvingWithoutBudget,
    /// The selected rule and transform require finite parameters and nonnegative exploration strength.
    InvalidExploration,
    /// The token does not name a request in flight of this search.
    UnknownToken,
    /// The token comes from an earlier generation of this search.
    StaleToken,
    /// The number of priors differs from the number of actions, or the number of actions from the number of edges that the node already has.
    PriorCount,
    /// A rules evaluation lists a different set of actions from the position.
    InvalidActions,
    /// A prior is infinite or not a number.
    NonFinitePrior,
    /// At least one player has an infinite or undefined value.
    NonFiniteValue,
    /// An exact result needs active bounds, a value inside them and a valid proof for this node.
    InvalidProof,
    /// A model named a player outside the utility vector.
    InvalidPlayer,
    /// A model listed the same action or outcome more than once.
    DuplicateAction,
    /// Model outcomes must have finite, nonnegative weights with a positive sum.
    InvalidProbability,
    /// A model returned a discount outside the interval from zero to one.
    InvalidDiscount,
    /// The evaluator returned a number of evaluations other than the number of states in its batch.
    EvaluationCount,
    /// The operation needs a search without visits or requests in flight.
    NotDrained,
    /// The action is not legal at the root.
    UnknownAction,
    /// The action belongs to the legal actions of the root but is illegal on its history.
    IllegalAction,
}

/// The divisor of the budget that bounds the visits in flight in one search; see [`Search::packet_limit`].
pub const PACKET_DIVISOR: u32 = 32;

/// A result that needs no evaluation, queued until routing ends.
#[derive(Clone, Debug)]
struct Immediate<U> {
    steps: Vec<(u32, u32)>,
    count: u32,
    source: Source<U>,
}

#[derive(Clone, Copy, Debug)]
enum Source<U> {
    Child,
    /// A path-dependent terminal, recorded on the last edge at backup time.
    PathTerminal(U),
    /// The first visit to a cached evaluation after a reset updates the noise estimate at backup time.
    Cached(u32),
}

/// A search over the graph of one game. Implement [`Game`] for the position and construct the search with [`Search::new`]. For a learned transition model, start with [`model::ModelSearch`].
///
/// Cloning preserves the graph, the root schedule, and all outstanding requests. Each copy accepts the tokens already issued. It builds its own routing and backup buffers on demand.
#[derive(Clone, Debug)]
pub struct Search<G: Environment> {
    config: Config,
    /// The sum of the squared differences between the evaluation of a node and that of its parent, and their number, from which [`Transform::Standardized`] estimates the noise of one evaluation.
    noise: _backup::Residuals,
    rng: Rng,
    root_state: G,
    /// Order for comparing legal action sets and looking up exclusions when the caller supplies one.
    action_order: Option<_root::ActionOrder<G::Action>>,
    store: Store<G::Action, G::Utility>,
    root: u32,
    spec: Spec<G::Action>,
    halving: Option<Box<Halving>>,
    /// Visits placed below the root by this search, per root edge.
    root_new: Vec<u64>,
    /// Sum of `root_new`. Budget checks run even on a wide root after every packet.
    total_new: u64,
    /// Visits in flight below the root.
    in_flight: u32,
    /// Outstanding requests by root statistics slot. Held visits and later crossings of the root do not consume budget.
    root_pending: std::sync::OnceLock<Vec<u32>>,
    paths: Vec<Path>,
    free_paths: Vec<u32>,
    generation: u32,
    finished: Option<StopReason>,
    /// Routing refused a new node. Preserve earlier results and wait for outstanding requests.
    node_limit_hit: bool,
    /// Epoch of the last negative proof check on a drained root.
    /// Consumed before routing and cleared on a new search or move.
    open_epoch: u32,
    /// Routing another packet while blocked would hold its unplaced visits again.
    waiting: bool,
    buffers: _route::Buffers<G>,
    /// Visits reserved for a later packet under [`Spill::Root`]. On a pending path these also count in flight until its request resolves.
    held: u32,
    /// Whether each root edge is excluded, by the inputs of the search or as illegal on the history of the root; empty until the root is evaluated.
    root_mask: Vec<bool>,
    /// The size of the support after applying the mask.
    root_support: usize,
    /// A decision whose entire prior was masked uses a uniform prior on the remaining actions.
    root_uniform: bool,
    checkpoints: Option<Box<Checkpoints<G::Action>>>,
    /// The rule of chance nodes in the experiments that compare it with others.
    #[cfg(test)]
    chance_rule: _chance::ChanceRule,
    #[cfg(test)]
    probe: _experiments::Probe,
}

impl<G: Game> Search<G> {
    /// Creates a search whose root is `root`; its first step requests the evaluation of the root.
    pub fn new(root: G, config: Config) -> Self {
        Self::initialize(root, config, None, None)
    }

    /// Reuse the full rules list checked by the planner. Observation restrictions belong in the search spec so the tree keeps every edge for later reuse.
    #[cfg(feature = "rl")]
    pub(crate) fn from_legal_actions(root: G, config: Config, legal: Vec<G::Action>) -> Self {
        Self::initialize(root, config, None, Some(legal))
    }

    fn initialize(
        root: G,
        config: Config,
        order: Option<_root::ActionOrder<G::Action>>,
        legal: Option<Vec<G::Action>>,
    ) -> Self {
        let mut outcomes = Vec::new();
        let store = Self::initial_store(&root, config, &mut outcomes, legal);
        Self::from_store(root, config, store, order, outcomes)
    }

    /// Build just the graph when advancing to a position without a cached child.
    fn initial_store(
        root: &G,
        config: Config,
        outcomes: &mut Vec<(G::Action, f64)>,
        legal: Option<Vec<G::Action>>,
    ) -> Store<G::Action, G::Utility> {
        let mut store = Store::configured(config);
        let range = root.utility_range();
        // Rewards change the sum along a path, `sum r + g * S`, which stays `S` only when both are zero, as for zero-sum rewards in a zero-sum type (`docs/design/details/bounds-algebra.md`, open points).
        store.rewards = G::REWARDS;
        store.enclose = G::ENCLOSE_RETURNS;
        store.sum = if G::REWARDS {
            G::Utility::fixed_sum().filter(|&s| s == 0.0)
        } else {
            G::Utility::fixed_sum().or_else(|| root.constant_sum())
        };
        store.initialize_bounds(range);
        outcomes.clear();
        let root_node = match root.outcome() {
            Some(u) => store.push(Kind::Terminal, 0, u, &[]),
            None if root.chance_outcomes(outcomes) => {
                store.push_chance(outcomes, config.afterstates)
            }
            None => {
                let actions = legal.unwrap_or_else(|| {
                    let mut buffer = Vec::new();
                    root.legal_actions(&mut buffer);
                    buffer
                });
                store.push(Kind::Awaiting, root.to_move(), G::Utility::zero(), &actions)
            }
        };
        if let Some(key) = root.key() {
            store.register(root_node, key);
        }
        store
    }
}

impl<G: Environment> Search<G> {
    fn from_store(
        root: G,
        config: Config,
        store: Store<G::Action, G::Utility>,
        action_order: Option<_root::ActionOrder<G::Action>>,
        outcomes: Vec<(G::Action, f64)>,
    ) -> Self {
        let mut search = Self {
            rng: Rng::new(config.seed),
            config,
            root_state: root,
            action_order,
            store,
            root: 0,
            spec: Spec::halving(0),
            halving: None,
            root_new: Vec::new(),
            total_new: 0,
            checkpoints: None,
            in_flight: 0,
            root_pending: std::sync::OnceLock::new(),
            paths: Vec::new(),
            free_paths: Vec::new(),
            generation: 0,
            finished: None,
            node_limit_hit: false,
            open_epoch: 0,
            waiting: false,
            buffers: _route::Buffers::new(outcomes),
            held: 0,
            root_mask: Vec::new(),
            root_support: 0,
            root_uniform: false,
            noise: _backup::Residuals::default(),
            #[cfg(test)]
            chance_rule: _chance::ChanceRule::default(),
            #[cfg(test)]
            probe: _experiments::Probe::default(),
        };
        search.mark_root();
        search
    }

    /// Routes a packet of at most `k` visits and appends the requests it produced to `requests`.
    pub fn step(&mut self, k: u32, requests: &mut Vec<Request<G>>) -> StepReport {
        self.poll_checkpoints();
        if let Some(reason) = self.finished {
            return report(0, Status::Finished(reason));
        }
        if self.waiting {
            return report(0, Status::Waiting);
        }
        if self.node_limit_hit {
            return self.settle(0);
        }
        if k == 0 {
            return report(0, Status::Running);
        }
        let Some(root) = self.store.node(self.root) else {
            return self.finish(StopReason::EmptySupport);
        };
        match root.kind {
            Kind::Terminal => return self.finish(StopReason::TerminalRoot),
            Kind::Awaiting => {
                if root.pending != _store::NONE {
                    return report(0, Status::Waiting);
                }
                let token = self.open_path(&[], self.root);
                requests.push(Request {
                    token,
                    state: self.root_state.clone(),
                });
                return report(0, Status::Running);
            }
            Kind::Decision | Kind::Chance => {}
        }
        if let Some(node) = self.store.node_mut(self.root) {
            node.visited = true;
        }
        if self.root_mask.is_empty() {
            self.mark_root();
        }
        match self.root_support_len() {
            0 => return self.finish(StopReason::EmptySupport),
            1 if !self.is_chance(self.root)
                && (!self.config.search_single_action || self.spec.budget.is_none()) =>
            {
                return self.finish(StopReason::SingleAction);
            }
            _ => {}
        }
        self.prepare_root();
        // The children of the root may have tightened through other parents, as after `advance`.
        self.refresh_bounds(self.root);
        // A drained packet already checked this root. No outstanding request can change its children before we route again.
        let checked = std::mem::take(&mut self.open_epoch) == self.store.bound_epoch;
        debug_assert!(!checked || !self.root_proven());
        if !checked && self.root_proven() {
            return if self.drained() {
                self.finish(StopReason::Solved)
            } else {
                report(0, Status::Waiting)
            };
        }
        let room = if self.decided() {
            0
        } else {
            k.min(self.remaining()).min(u32::MAX - self.in_flight)
        };
        if room == 0 {
            return self.settle(0);
        }
        self.buffers.absorbed.clear();
        self.held = 0;
        let mut stack = std::mem::take(&mut self.buffers.stack);
        stack.clear();
        let unused = self.route_root(room, &mut stack, requests);
        self.buffers.stack = stack;
        let placed = room - unused;
        self.total_new += u64::from(placed);
        self.apply_immediate();
        self.settle(placed)
    }

    /// Ends the search with a reason.
    fn finish(&mut self, reason: StopReason) -> StepReport {
        self.finished = Some(reason);
        report(0, Status::Finished(reason))
    }

    /// Apply the same stopping order after immediate and requested results.
    fn check_budget(&mut self) {
        if self.finished.is_some() || self.in_flight != 0 {
            return;
        }
        self.finished = if self.root_proven() {
            Some(StopReason::Solved)
        } else if self.spent() {
            Some(StopReason::Budget)
        } else if self.decided() {
            Some(StopReason::Decided)
        } else if self.node_limit_hit {
            Some(StopReason::NodeLimit)
        } else {
            self.open_epoch = self.store.bound_epoch;
            None
        };
    }

    /// Reports the state after placing `placed` visits.
    fn settle(&mut self, placed: u32) -> StepReport {
        self.check_budget();
        if let Some(reason) = self.finished {
            return report(placed, Status::Finished(reason));
        }
        if placed == 0 && self.in_flight == 0 {
            self.finished = Some(StopReason::Stuck);
            return report(0, Status::Finished(StopReason::Stuck));
        }
        self.waiting = placed == 0
            || (self.in_flight != 0 && (self.node_limit_hit || self.spent() || self.decided()));
        let status = if self.waiting {
            Status::Waiting
        } else {
            Status::Running
        };
        report(placed, status)
    }

    /// The state at the root.
    pub fn root_state(&self) -> &G {
        &self.root_state
    }

    /// The outcome of the search so far.
    pub fn outcome(&self) -> Outcome<'_, G> {
        Outcome::new(self)
    }

    /// The number of visits in flight.
    #[must_use]
    pub fn in_flight(&self) -> u32 {
        self.in_flight
    }

    /// The most visits that a driver should keep in flight in this search at once: a thirty-second of the budget, or of the visits of the root when reuse kept more, and at least one.
    ///
    /// Packets up to that fraction played optimal moves as often as single visits in the endgame experiment of the second stage, and a sixteenth did not with sharp priors (`docs/design/allocation.md`, packet size).
    #[must_use]
    pub fn packet_limit(&self) -> u32 {
        let root = u32::try_from(self.store.visits_in_search(self.root)).unwrap_or(u32::MAX);
        (self.spec.budget.unwrap_or(0).max(root) / PACKET_DIVISOR).max(1)
    }

    /// Whether no visit and no request is in flight, as [`Search::begin`] and [`Search::advance`] require.
    #[must_use]
    pub fn drained(&self) -> bool {
        self.in_flight == 0 && !self.has_requests()
    }
}

fn report(placed: u32, status: Status) -> StepReport {
    StepReport { placed, status }
}
