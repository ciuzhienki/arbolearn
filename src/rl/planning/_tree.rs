//! Apply a policy to the visited tree for both collection and replay.

use super::{
    _target::read_error, BatchInput, BatchPolicy, Discrete, Evaluator, Game, Lane, Model,
    ModelPlanner, PlanError, Planner, Play, Policy, Position, Rng, SearchDecision, Target,
    TargetDecision, TrainingTargets, choose,
};
use crate::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, PolicyBatch, control::ActionProbability,
};
use crate::root::{TreePolicy, TreeReadout};
use crate::search::{Environment, Outcome, TreeReader};
use crate::utility::Utility;
use std::fmt::Debug;

type Decisions<A, U> = Vec<TargetDecision<A, U>>;
type Priced<A, U> = crate::rl::PricedDecision<A, TrainingTargets<A, U>>;
type Batch<A, U> = PolicyBatch<TargetDecision<A, U>>;

/// Implement this on a search backend to use [`TreePlanner`] for collection and off-policy replay. The default readout type is [`TreePolicy`]. Backends that retain root priors may also implement this trait for [`TreeReadout`].
///
/// Collection and replay must use the same readout on the same visited support. An interior decision uses its own player's coordinate. An unvisited recorded action is an error, even if the search can supply a prior or a completed value for it.
pub trait TreeSearch<O, R = TreePolicy> {
    type Action: Copy + Eq;
    type Utility: Utility;
    type Error;

    /// Rule used to execute and report the probability of the chosen action.
    fn play(&self) -> Play;

    /// Error for a backend returning the wrong number of rows.
    fn incomplete_tree_batch() -> Self::Error;

    /// Search the observations in order. Use [`Play::choose`] with the lane's stream after search. Discard all rows on any error.
    ///
    /// # Errors
    ///
    /// Return an error on a failed search or an invalid decision.
    fn search_trees(
        &mut self,
        lanes: &mut [super::SearchLane<'_, O>],
        policy: R,
    ) -> Result<Decisions<Self::Action, Self::Utility>, Self::Error>;

    /// As [`Self::search_trees`], with the charge already in each root value. Override if the backend prices its decision policy.
    ///
    /// # Errors
    ///
    /// As for [`Self::search_trees`].
    fn search_tree_costs(
        &mut self,
        lanes: &mut [super::SearchLane<'_, O>],
        policy: R,
    ) -> Result<Batch<Self::Action, Self::Utility>, Self::Error> {
        self.search_trees(lanes, policy).map(PolicyBatch::from)
    }

    /// Search each query from its own seed. Return the target probability, Q, and expected return. A bootstrap query needs only the expected return.
    ///
    /// # Errors
    ///
    /// Return an error on failed search, missing evidence, or invalid payoffs.
    fn estimate_trees(
        &mut self,
        queries: &[ActionQuery<'_, O, Self::Action>],
        policy: R,
    ) -> Result<Vec<ActionEstimate<Self::Utility>>, Self::Error>;

    /// Preserve the regularization cost of the root decision for [`crate::rl::returns::reanalyze_vtrace`]. Implement this if the backend applies a cost to the state value.
    fn estimate_tree_costs(
        &mut self,
        queries: &[ActionQuery<'_, O, Self::Action>],
        policy: R,
    ) -> Result<PolicyBatch<ActionEstimate<Self::Utility>>, Self::Error> {
        self.estimate_trees(queries, policy).map(PolicyBatch::from)
    }
}

/// Back up a fresh tree under the same interior and root rules for play, training, and recorded-action estimates. The inner planner controls allocation and [`Play`]. Its original target is ignored while wrapped. Use [`Play::Mode`] to execute the new policy's first mode.
///
/// Revalued trees need visited branches as in [`Outcome::revalue`]. [`Target::Improved`] and [`Target::Recommended`] can also use the original completion for unvisited actions. Enable [`crate::search::Config::search_single_action`] if forced moves also require targets. For a full menu with unrelated Q estimates see [`Planner::with_critic`].
#[derive(Clone, Debug)]
pub struct TreePlanner<P, R = TreePolicy> {
    /// The original planner. Recover it unchanged by moving this field out.
    pub inner: P,
    /// Rules for reading each completed tree.
    pub policy: R,
}

impl<P, R> TreePlanner<P, R> {
    /// Replace both backup and root selection while preserving the search budget, play mode, model, and random streams. The new rules apply to both collection and action queries. Use `TreeReadout::regularized` for the same conditional prior update at every decision.
    #[must_use]
    pub fn with_tree_policy<S: Copy>(self, policy: S) -> TreePlanner<P, S> {
        TreePlanner {
            inner: self.inner,
            policy,
        }
    }
}

impl<P, R: Into<TreeReadout>> TreePlanner<P, R> {
    /// Keep the same search and interior rule. At the root, update the search prior on visited actions for both collection and replay.
    /// Requires a backend that implements [`TreeSearch`] for [`TreeReadout`].
    #[must_use]
    pub fn with_prior(
        self,
        update: impl Into<crate::root::PriorUpdate>,
    ) -> TreePlanner<P, TreeReadout> {
        TreePlanner {
            inner: self.inner,
            policy: TreeReadout::prior(self.policy.into().interior(), update),
        }
    }
}

// Capture the readout before borrowing the evaluator for a model session.
// Both kinds of search apply the same mask and advance the same lane's random stream. The single-game path stays allocation-free for the batch.
pub(super) struct Readout<R> {
    play: Play,
    target: Target,
    tree: Option<R>,
}

impl<E, A> Planner<E, A> {
    pub(super) fn readout<U: Utility, R: TreeReader + Copy>(
        &self,
        tree: Option<R>,
    ) -> Result<Readout<R>, PlanError> {
        match tree {
            Some(policy) => policy.check_utility::<U>(),
            None => self.target.check_for::<U>(),
        }
        .map_err(read_error)?;
        Ok(Readout {
            play: self.play,
            target: self.target,
            tree,
        })
    }
}

impl<R: TreeReader + Copy> Readout<R> {
    pub(super) fn first_checkpoint(&self) -> Option<std::num::NonZeroU32> {
        self.tree.as_ref().and_then(TreeReader::first_checkpoint)
    }

    pub(super) fn run_games<G: Game, E: Evaluator<G>>(
        &self,
        planner: &mut Planner<E, G::Action>,
        trees: &mut [crate::search::Search<G>],
    ) -> Result<(), PlanError> {
        if let Some(first) = self.first_checkpoint() {
            for tree in &mut *trees {
                tree.record_checkpoints(first);
            }
        }
        planner.run_trees(trees)
    }

    pub(super) fn decide<G: Environment, S>(
        &self,
        lane: &mut Lane<'_, Discrete<S, G::Action>>,
        out: Outcome<'_, G>,
    ) -> Result<Priced<G::Action, G::Utility>, PlanError> {
        let (info, cost) = match self.tree {
            None => super::targets(&out, self.target)?,
            Some(policy) => out.tree_targets_with_cost(policy).map_err(read_error)?,
        };
        let target = match self.tree {
            None => Some(self.target),
            Some(reader) if self.play == Play::Improved => reader.root_rule().map(Target::from),
            Some(_) => None,
        };
        choose(
            self.play,
            &out,
            target,
            info,
            &lane.observation.actions,
            &mut lane.rng,
        )
        .map(|decision| (decision, cost))
    }

    pub(super) fn decisions<'a, G: Environment + 'a, S>(
        &self,
        lanes: &mut [Lane<'_, Discrete<S, G::Action>>],
        outcomes: impl ExactSizeIterator<Item = Outcome<'a, G>>,
    ) -> Result<Batch<G::Action, G::Utility>, PlanError> {
        if lanes.len() != outcomes.len() {
            return Err(PlanError::Search(crate::search::Error::EvaluationCount));
        }
        lanes
            .iter_mut()
            .zip(outcomes)
            .map(|(lane, out)| self.decide(lane, out))
            .collect()
    }

    pub(super) fn estimates<'a, G: Environment + 'a, O>(
        &self,
        queries: &[ActionQuery<'_, O, G::Action>],
        outcomes: impl ExactSizeIterator<Item = Outcome<'a, G>>,
    ) -> Result<PolicyBatch<ActionEstimate<G::Utility>>, PlanError> {
        if queries.len() != outcomes.len() {
            return Err(PlanError::Search(crate::search::Error::EvaluationCount));
        }
        queries
            .iter()
            .zip(outcomes)
            .map(|(q, out)| match self.tree {
                Some(policy) => out
                    .tree_estimate_and_cost(policy, q.action.copied())
                    .map_err(read_error),
                None => super::_estimates::estimate(out, q.action, self.target),
            })
            .collect()
    }
}

impl<E, A: Copy + Eq> Planner<E, A> {
    /// Read a game tree with a [`TreePolicy`], [`TreeReadout::prior`], or a learned [`crate::search::TreeSelector`].
    /// See [`TreePlanner`] for coverage requirements.
    pub fn with_tree_policy<R: Copy + TreeReader>(self, policy: R) -> TreePlanner<Self, R> {
        TreePlanner {
            inner: self,
            policy,
        }
    }

    pub(super) fn game_batch<G: Game<Action = A>>(
        &mut self,
        lanes: &mut [Lane<'_, Position<G>>],
        policy: Option<impl TreeReader + Copy>,
    ) -> Result<PolicyBatch<SearchDecision<G>>, PlanError>
    where
        E: Evaluator<G>,
    {
        if lanes.is_empty() {
            return Ok(Vec::new().into());
        }
        let readout = self.readout::<G::Utility, _>(policy)?;
        let mut trees = lanes
            .iter_mut()
            .map(|lane| self.start(lane.observation, &mut lane.rng))
            .collect::<Result<Vec<_>, _>>()?;
        readout.run_games(self, &mut trees)?;
        readout.decisions(lanes, trees.iter().map(|t| t.outcome()))
    }
}

impl<M, A> ModelPlanner<'_, M, A> {
    /// Apply the same [`TreeReader`] to recurrent searches before releasing model handles.
    pub fn with_tree_policy<R: Copy + TreeReader>(self, policy: R) -> TreePlanner<Self, R> {
        TreePlanner {
            inner: self,
            policy,
        }
    }
}

impl<G: Game, E: Evaluator<G>, R: Copy + TreeReader> TreeSearch<Position<G>, R>
    for Planner<E, G::Action>
{
    type Action = G::Action;
    type Utility = G::Utility;
    type Error = PlanError;

    fn play(&self) -> Play {
        self.play
    }

    fn incomplete_tree_batch() -> PlanError {
        PlanError::NoAction
    }

    fn search_trees(
        &mut self,
        lanes: &mut [Lane<'_, Position<G>>],
        policy: R,
    ) -> Result<Vec<SearchDecision<G>>, PlanError> {
        self.search_tree_costs(lanes, policy)
            .map(PolicyBatch::into_estimates)
    }

    fn search_tree_costs(
        &mut self,
        lanes: &mut [Lane<'_, Position<G>>],
        policy: R,
    ) -> Result<PolicyBatch<SearchDecision<G>>, PlanError> {
        self.game_batch(lanes, Some(policy))
    }

    fn estimate_trees(
        &mut self,
        queries: &[ActionQuery<'_, Position<G>, G::Action>],
        policy: R,
    ) -> Result<Vec<ActionEstimate<G::Utility>>, PlanError> {
        self.game_estimates(queries, Some(policy))
            .map(PolicyBatch::into_estimates)
    }

    fn estimate_tree_costs(
        &mut self,
        queries: &[ActionQuery<'_, Position<G>, G::Action>],
        policy: R,
    ) -> Result<PolicyBatch<ActionEstimate<G::Utility>>, PlanError> {
        self.game_estimates(queries, Some(policy))
    }
}

impl<S, A: Copy + Eq + Debug, M: Model<S, A>, R: Copy + TreeReader> TreeSearch<Discrete<S, A>, R>
    for ModelPlanner<'_, M, A>
{
    type Action = A;
    type Utility = M::Utility;
    type Error = PlanError;

    fn play(&self) -> Play {
        self.planner.play
    }

    fn incomplete_tree_batch() -> PlanError {
        PlanError::NoAction
    }

    fn search_trees(
        &mut self,
        lanes: &mut [Lane<'_, Discrete<S, A>>],
        policy: R,
    ) -> Result<Vec<TargetDecision<A, M::Utility>>, PlanError> {
        self.search_tree_costs(lanes, policy)
            .map(PolicyBatch::into_estimates)
    }

    fn search_tree_costs(
        &mut self,
        lanes: &mut [Lane<'_, Discrete<S, A>>],
        policy: R,
    ) -> Result<Batch<A, M::Utility>, PlanError> {
        self.plan(lanes, Some(policy))
    }

    fn estimate_trees(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
        policy: R,
    ) -> Result<Vec<ActionEstimate<M::Utility>>, PlanError> {
        self.model_estimates(queries, Some(policy))
            .map(PolicyBatch::into_estimates)
    }

    fn estimate_tree_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
        policy: R,
    ) -> Result<PolicyBatch<ActionEstimate<M::Utility>>, PlanError> {
        self.model_estimates(queries, Some(policy))
    }
}

impl<O, R: Copy, P: TreeSearch<O, R>> Policy<O> for TreePlanner<P, R> {
    type Action = P::Action;
    type Info = TrainingTargets<P::Action, P::Utility>;
    type Error = P::Error;

    fn act(
        &mut self,
        obs: &O,
        rng: &mut Rng,
    ) -> Result<TargetDecision<P::Action, P::Utility>, P::Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &O,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        Lane::one(obs, rng, P::incomplete_tree_batch(), |lanes| {
            self.inner.search_tree_costs(lanes, self.policy)
        })
    }
}

impl<O, R: Copy, P: TreeSearch<O, R>> BatchPolicy<O> for TreePlanner<P, R> {
    type Action = P::Action;
    type Info = TrainingTargets<P::Action, P::Utility>;
    type Error = P::Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<Vec<TargetDecision<P::Action, P::Utility>>, P::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        Lane::batch(inputs, P::incomplete_tree_batch(), |lanes| {
            self.inner.search_tree_costs(lanes, self.policy)
        })
    }
}

impl<O, R: Copy, P: TreeSearch<O, R>>
    ActionProbability<O, P::Action, TrainingTargets<P::Action, P::Utility>> for TreePlanner<P, R>
{
    fn action_probability(
        &self,
        _: &O,
        decision: &TargetDecision<P::Action, P::Utility>,
        action: &P::Action,
    ) -> Option<f64> {
        self.inner.play().probability(decision, action, |a| *a)
    }

    fn action_probabilities(
        &self,
        _: &O,
        decision: &TargetDecision<P::Action, P::Utility>,
        actions: &[P::Action],
    ) -> Option<Vec<f64>>
    where
        P::Action: Eq + std::hash::Hash,
    {
        self.inner
            .play()
            .projected(decision, actions, std::convert::identity)
    }
}

impl<O, R: Copy, P: TreeSearch<O, R>> ActionEvaluator<O, P::Action, P::Utility>
    for TreePlanner<P, R>
{
    type Error = P::Error;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, O, P::Action>],
    ) -> Result<Vec<ActionEstimate<P::Utility>>, P::Error> {
        let rows = self.inner.estimate_trees(queries, self.policy)?;
        if rows.len() != queries.len() {
            return Err(P::incomplete_tree_batch());
        }
        Ok(rows)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, O, P::Action>],
    ) -> Result<PolicyBatch<ActionEstimate<P::Utility>>, P::Error> {
        let rows = self.inner.estimate_tree_costs(queries, self.policy)?;
        if rows.len() != queries.len() {
            return Err(P::incomplete_tree_batch());
        }
        Ok(rows)
    }
}
