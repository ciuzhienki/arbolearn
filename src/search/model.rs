//! Planning with learned dynamics. Initial inference supplies the root [`Prediction`]. Each subsequent request holds a parent handle and one action, and the evaluator returns a [`Transition`]. Latent states stay with the evaluator.
//!
//! [`ModelSearch`] uses the same routing, allocation, backup and reuse as [`crate::search::Search`]. Model predictions form a tree without transpositions or proofs. Predicted chance nodes always carry an afterstate value. A predicted terminal ends a line, and a discount of zero only removes its child's contribution to the edge value.

mod _driver;
#[cfg(test)]
mod _handles;
mod _horizon;
mod _prediction;
#[cfg(test)]
mod _tests;
#[cfg(test)]
mod _validation;

use super::_store::{Kind, Store};
pub use super::{ActionBreakdown, ExplainError};
use super::{
    BatchError, Classification, Config, Environment, Error, Outcome, Reply, Request, Search, Spec,
    StepReport, Token,
};
use crate::game::{Step, Utility};
#[cfg(any(feature = "rl", test))]
pub(crate) use _driver::plan;
pub use _driver::{
    Evaluator, lockstep, lockstep_bounded, lockstep_parallel, lockstep_until, single, single_until,
    threaded, threaded_ready,
};
pub(crate) use _horizon::Horizon;
use _prediction::Validator;
pub use _prediction::{Prediction, Transition};
use std::fmt::Debug;
use std::marker::PhantomData;
use std::num::NonZeroU32;

/// The input of one recurrent model call. `action` can be a player's move or a chance outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input<H, A> {
    pub parent: H,
    pub action: A,
}

/// The state of a model traversal has no data to replay. Routing reads the visited nodes, and only the frontier needs an input.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Latent<A, U>(PhantomData<(A, U)>);

/// The common [`Outcome`] view specialized to a model's actions and utilities. It borrows the search without cloning any latent handles.
pub type ModelOutcome<'a, A, U> = Outcome<'a, Latent<A, U>>;

impl<A: Copy + Eq + Debug, U: Utility> Environment for Latent<A, U> {
    type Action = A;
    type Utility = U;
    const PAID: bool = true;

    fn apply(&mut self, _: A) -> Step<U> {
        Step::Legal
    }

    fn check_path(&self, _: A) -> Step<U> {
        Step::Legal
    }

    fn markov_key(&self) -> Option<u128> {
        None
    }

    fn payment(&self, _: A) -> Option<(U, f64)> {
        None
    }

    fn classify(&self, _: &mut Vec<(A, f64)>) -> Classification<U> {
        Classification::Pending
    }
}

struct CheckedTransition {
    leaf: u32,
    reward: Option<usize>,
    guard: bool,
    cutoff: bool,
}

/// A search over a learned model with handles `H`, actions `A`, and utilities `U`. Each decision or chance prediction holds one evaluator handle.
///
/// Handles should be cheap to clone. For a slot index, reserve one slot per prediction and collect unused indices with [`Self::take_released`] after advancing or resolving a new root. [`Self::into_handles`] returns all remaining indices at the end of a game.
#[derive(Debug)]
pub struct ModelSearch<H, A: Copy + Eq + Debug, U: Utility> {
    core: Search<Latent<A, U>>,
    validator: Validator<A>,
    horizon: Horizon,
    handles: Vec<Option<H>>,
    /// A move without a prediction needs the old root until the first inference of the new one.
    pending_root: Option<Input<H, A>>,
    released: Vec<H>,
    requests: Vec<Request<Latent<A, U>>>,
}

impl<H: Clone, A: Copy + Eq + Debug, U: Utility> ModelSearch<H, A, U> {
    /// Starts from the output of initial inference. As with a rules engine, call [`Self::begin`] to set the budget.
    ///
    /// # Errors
    ///
    /// Rejects a prediction with invalid utilities, player, action list, priors, or outcome distribution.
    pub fn new(root: &Prediction<H, A, U>, config: Config) -> Result<Self, Error> {
        Self::with_validator(root, config, Validator::equality(), None)
    }

    /// Start a finite-horizon search. The horizon counts recurrent edges from the initial prediction, including chance edges. At the boundary, bootstrap from the model value and retire the handle without expanding the prediction.
    /// Subsequent visits to that leaf reuse its fixed value.
    ///
    /// [`Self::advance`] consumes one edge of this same horizon. For a rolling horizon, start a new tree for each real observation.
    ///
    /// # Errors
    ///
    /// Rejects the same invalid predictions as [`Self::new`].
    pub fn new_with_horizon(
        root: &Prediction<H, A, U>,
        config: Config,
        horizon: NonZeroU32,
    ) -> Result<Self, Error> {
        let mut tree = Self::new(root, config)?;
        tree.set_initial_horizon(horizon);
        Ok(tree)
    }

    pub(crate) fn set_initial_horizon(&mut self, horizon: NonZeroU32) {
        self.horizon.transitions = Some(horizon.get());
    }

    /// Starts like [`Self::new`], using the action type's [`Ord`] implementation to check for duplicates in every prediction.
    ///
    /// This is useful for wide action spaces. The evaluator may return actions in any order. Strictly ascending lists take linear time and no extra space to check. Other lists take at most O(n log n) time and O(n) scratch space. The check preserves the input order among tied priors.
    ///
    /// # Errors
    ///
    /// Rejects the same invalid predictions as [`Self::new`].
    pub fn new_ordered(root: &Prediction<H, A, U>, config: Config) -> Result<Self, Error>
    where
        A: Ord,
    {
        Self::with_validator(
            root,
            config,
            Validator::ordered(),
            Some(super::_root::ActionOrder::new()),
        )
    }

    fn with_validator(
        root: &Prediction<H, A, U>,
        config: Config,
        validator: Validator<A>,
        order: Option<super::_root::ActionOrder<A>>,
    ) -> Result<Self, Error> {
        root.validate(&validator, false)?;
        let mut store = Self::empty_store(config);
        let handle = root.install(&mut store, 0);
        let core = Search::from_store(Latent(PhantomData), config, store, order, Vec::new());
        Ok(Self {
            core,
            validator,
            horizon: Horizon::default(),
            handles: vec![handle],
            pending_root: None,
            released: Vec::new(),
            requests: Vec::new(),
        })
    }

    fn empty_store(config: Config) -> Store<A, U> {
        let mut store = Store::configured(config);
        store.rewards = true;
        store.push(Kind::Awaiting, 0, U::zero(), &[]);
        store
    }

    /// Starts a search, keeping the predictions and applying the statistics policy of `spec`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Search::begin`].
    pub fn begin(&mut self, spec: Spec<A>) -> Result<(), Error> {
        self.core.begin(spec)
    }

    /// Record a [`super::CheckpointVote`] as in [`Search::begin_with_checkpoints`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::begin`].
    pub fn begin_with_checkpoints(
        &mut self,
        spec: Spec<A>,
        first: std::num::NonZeroU32,
    ) -> Result<(), Error> {
        self.core.begin_with_checkpoints(spec, first)
    }

    /// Appends the recurrent inputs of up to `k` visits. A pending root requests its own inference outside the visit budget.
    pub fn step(&mut self, k: u32, out: &mut Vec<Request<Input<H, A>>>) -> StepReport {
        let report = self.core.step(k, &mut self.requests);
        for request in self.requests.drain(..) {
            let token = request.token;
            let input = self.core.paths.get(token.index as usize).and_then(|path| {
                if let Some(&(parent, edge)) = path.steps.last() {
                    Some(Input {
                        parent: self.handles.get(parent as usize)?.as_ref()?.clone(),
                        action: self.core.store.action(parent, edge)?,
                    })
                } else {
                    self.pending_root.clone()
                }
            });
            debug_assert!(input.is_some(), "a pending transition has a parent handle");
            if let Some(state) = input {
                out.push(Request { token, state });
            }
        }
        report
    }

    /// Records the reward, discount and prediction of a requested transition and completes its visit. At a new root the reward belongs to the previous move and is discarded.
    ///
    /// # Errors
    ///
    /// Rejects a stale or unknown token, invalid prediction, non-finite reward or invalid discount. Every return from the new prediction back to the root must be finite in every player coordinate, even if earlier visits would dilute it in the mean. Rejection leaves the search unchanged and the handle remains the caller's to recycle.
    pub fn resolve(&mut self, token: Token, transition: &Transition<H, A, U>) -> Result<(), Error> {
        self.resolve_transition(token, transition, false)
    }

    fn resolve_transition(
        &mut self,
        token: Token,
        transition: &Transition<H, A, U>,
        together: bool,
    ) -> Result<(), Error> {
        let checked = self.check_transition(token, self.core.requested_leaf(token)?, transition)?;
        self.install_transition(token, transition, checked, together);
        Ok(())
    }

    /// Validates every transition before accepting the batch, in slice order. It can include any subset of the outstanding requests. An empty batch does nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BatchError`] with the index and error of the first invalid reply. The checks are those of [`Self::resolve`]. A repeated token returns [`Error::UnknownToken`]. On error the search is unchanged and all supplied handles remain the caller's to recycle or retry.
    pub fn resolve_batch(
        &mut self,
        replies: &[Reply<&Transition<H, A, U>>],
    ) -> Result<(), BatchError> {
        if let &[(token, result)] = replies {
            return self
                .resolve(token, result)
                .map_err(|error| BatchError { index: 0, error });
        }
        let ready = self.core.check_batch(replies, |token, leaf, transition| {
            self.check_transition(token, leaf, transition)
        })?;
        let together = self.core.combine_root(ready.len());
        for (&(token, result), checked) in replies.iter().zip(ready) {
            self.install_transition(token, result, checked, together);
        }
        if together {
            self.core.finish_batch();
        }
        Ok(())
    }

    fn check_transition(
        &self,
        token: Token,
        leaf: u32,
        transition: &Transition<H, A, U>,
    ) -> Result<CheckedTransition, Error> {
        let path = self
            .core
            .paths
            .get(token.index as usize)
            .ok_or(Error::UnknownToken)?;
        // A value-only prediction must never install an empty live decision.
        // Check and install against the same boundary for this request.
        let cutoff = self.at_cutoff(&path.steps, &transition.child);
        let guard = transition.validate(&self.validator, cutoff)?;
        let store = &self.core.store;
        let reward = if let Some((&(parent, edge), ancestors)) = path.steps.split_last() {
            let i = store.stat(parent, edge).ok_or(Error::UnknownToken)?;
            store.stats.reward.get(i).ok_or(Error::UnknownToken)?;
            if guard || store.guard_returns {
                transition.check_path(store, ancestors)?;
            }
            Some(i)
        } else {
            None
        };
        Ok(CheckedTransition {
            leaf,
            reward,
            guard,
            cutoff,
        })
    }

    fn install_transition(
        &mut self,
        token: Token,
        transition: &Transition<H, A, U>,
        CheckedTransition {
            leaf,
            reward,
            guard,
            cutoff,
        }: CheckedTransition,
        together: bool,
    ) {
        // Installing predictions appends static moves without relocating any parent's statistics block.
        if let Some(i) = reward {
            self.core
                .store
                .set_reward(i, (transition.reward, transition.discount));
        } else if let Some(input) = self.pending_root.take() {
            self.released.push(input.parent);
        }
        self.handles
            .resize_with(self.core.store.nodes.len(), || None);
        if let Some(slot) = self.handles.get_mut(leaf as usize) {
            if cutoff {
                let handle = transition.child.handle();
                if let Some(node) = self.core.store.node_mut(leaf) {
                    node.end_prediction(transition.child.value(), transition.child.kind());
                }
                self.released.extend(handle.cloned());
                *slot = None;
            } else {
                *slot = transition.child.install(&mut self.core.store, leaf);
                // Only live children can change their estimate on a later visit.
                if guard && reward.is_some() && slot.is_some() {
                    self.core.store.guard_returns = true;
                }
            }
        }
        self.core.complete(token, leaf, together);
    }

    /// The current action, values, training targets and stop reason.
    pub fn outcome(&self) -> ModelOutcome<'_, A, U> {
        self.core.outcome()
    }

    /// The handle of the root, absent while waiting for a prediction or at a terminal.
    pub fn root_handle(&self) -> Option<&H> {
        self.handles.first()?.as_ref()
    }

    /// Borrow a visited prediction's evaluator handle without replaying any transitions. Use this in [`Outcome::explain`] or [`Outcome::try_fold_branches`] to score the original latent states with another value head.
    ///
    /// Returns `None` for a node from a different tree, a missing prediction, a terminal payoff, or a bootstrap boundary whose handle has already been released. Numeric node IDs alone do not identify the tree, and advancing a tree can change those IDs.
    #[must_use]
    pub fn node_handle(&self, node: super::NodeView<'_, A, U>) -> Option<&H> {
        if !node.belongs_to(&self.core.store) {
            return None;
        }
        self.handles.get(node.id() as usize)?.as_ref()
    }

    /// The number of visits in flight below the root.
    pub fn in_flight(&self) -> u32 {
        self.core.in_flight()
    }

    /// The recommended limit on visits in flight, as in [`Search::packet_limit`].
    pub fn packet_limit(&self) -> u32 {
        self.core.packet_limit()
    }

    /// Number of visits that a serial controller can issue in its next [`step`](Self::step) without changing the result of single visits. At a one-transition or one-decision horizon, a halving round with only terminal or fixed children needs no inference. The count can exceed [`packet_limit`](Self::packet_limit) only for those cached visits. Issue one visit if you need to observe every intermediate result.
    ///
    /// The count is a hint for the current state. Recompute it after any change, including resolving or cancelling another request.
    #[must_use]
    pub fn serial_packet(&self) -> u32 {
        let core = &self.core;
        let hard = self.horizon.transitions == Some(1);
        // Even a cached round can cross a requested checkpoint.
        if !(hard || self.horizon.decisions == Some(1))
            || core.checkpoints.is_some()
            || core.config.stop_when_decided
            || core.spec.budget.is_none()
            || core.finished.is_some()
            || !self.drained()
        {
            return 1;
        }
        // A decision limit can leave live chance children.
        let fixed = |edge| {
            hard || core
                .store
                .node(core.child_of(core.root, edge))
                .is_some_and(|n| n.kind == Kind::Terminal)
        };
        core.fixed_rounds(fixed).unwrap_or(1).max(1)
    }

    /// Whether there are no outstanding requests, including the root.
    pub fn drained(&self) -> bool {
        self.core.drained()
    }

    /// The number of outstanding evaluator inputs, including a request for a new root.
    #[must_use]
    pub fn pending_requests(&self) -> usize {
        self.core.pending_requests()
    }

    /// Releases the reusable core and request buffers. Live predictions, outstanding inputs, and handles awaiting retirement stay valid. See [`Search::release_scratch`].
    pub fn release_scratch(&mut self) {
        self.core.release_scratch();
        self.requests = Vec::new();
    }

    /// Withdraws one inference without invalidating other tokens. The parent handle remains live for a retry. The caller owns any result that arrives after cancellation.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Search::cancel_request`].
    pub fn cancel_request(&mut self, token: Token) -> Result<(), Error> {
        self.core.cancel_request(token)
    }

    /// Withdraws outstanding requests. A later [`Self::step`] can request the same inputs under fresh tokens.
    pub fn cancel(&mut self) {
        self.core.cancel();
    }

    /// Moves to the child of a move or a chance outcome. Reuses predictions in its subtree and retires the other handles. If that transition has no prediction yet, the next step requests it from the old parent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotDrained`] for outstanding requests or [`Error::UnknownAction`] for an action absent from the root.
    pub fn advance(&mut self, action: A) -> Result<(), Error> {
        if !self.drained() {
            return Err(Error::NotDrained);
        }
        let root = self.core.root;
        let edge = self.core.root_edge(action).ok_or(Error::UnknownAction)?;
        let decision = self.horizon.decisions.is_some() && !self.core.is_chance(root);
        let child = self.core.child_of(root, edge);
        let kept = if self
            .core
            .store
            .node(child)
            .is_some_and(|n| n.kind != Kind::Awaiting)
        {
            self.compact_handles(child)
        } else {
            let parent = self
                .handles
                .first_mut()
                .and_then(Option::take)
                .ok_or(Error::UnknownAction)?;
            self.pending_root = Some(Input { parent, action });
            self.core.store = Self::empty_store(self.core.config).after(&self.core.store);
            vec![None]
        };
        self.released.extend(self.handles.drain(..).flatten());
        self.handles = kept;
        self.horizon.advance(decision);
        self.core.root = 0;
        self.core.reset_root();
        Ok(())
    }

    /// Returns the handles the tree no longer uses, once each. Wait for cancelled device work to finish before recycling slots it still reads.
    #[must_use]
    pub fn take_released(&mut self) -> Vec<H> {
        std::mem::take(&mut self.released)
    }

    /// Consumes the tree and returns every handle it still owns, including those awaiting collection.
    #[must_use]
    pub fn into_handles(mut self) -> Vec<H> {
        self.released.extend(self.handles.into_iter().flatten());
        if let Some(input) = self.pending_root {
            self.released.push(input.parent);
        }
        self.released
    }
}
