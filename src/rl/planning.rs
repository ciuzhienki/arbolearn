//! Connect rules or recurrent model search to [`super::Runner`].
//!
//! Game, recurrent, fixed-menu, and sampled planners advance the caller's random streams only on success. A rejected batch leaves every lane's stream unchanged. The caller still owns recovery of any state inside evaluators and simulator callbacks.
//!
//! [`GameEnv`] handles real actions, terminal payoffs, and chance outcomes. [`Planner`] chooses actions in separate simulations and saves the improved policy and value on each training row.

use super::{BatchInput, BatchPolicy, Decision, Discrete, Policy};
pub use crate::driver::Uniform;
use crate::driver::{self, Evaluator};
use crate::game::Game;
use crate::rng::Rng;
#[cfg(test)]
use crate::root::Rule;
use crate::root::Selection;
use crate::search::{self, Config, Search, Spec, TrainingTargets};

mod _collection;
mod _streams;
use _streams::Lane;
mod _estimates;
mod _guided;
mod _revalued;
mod _tree;
pub use _guided::{Guided, PriorScope};
pub use _streams::Lane as SearchLane;
pub use _tree::{TreePlanner, TreeSearch};
mod _scored;
pub use _scored::{Leaf, LeafEvaluator, ScoreError, ScoreUse, Scored};
mod _nested;
pub use _nested::Nested;
mod _lambda;
pub use _lambda::LambdaModel;
mod _measured;
pub use _measured::{InferenceCounts, Measured};
mod _one_step;
pub use _one_step::{OneStep, OneStepValues};
mod _potential;
pub use _potential::PotentialModel;
mod _values;
pub use _values::ActionValues;
pub mod finite;
pub mod proposals;
pub use finite::FiniteModel;
pub use proposals::{
    Candidates, Enumerated, Generator, LeafProposal, PooledPlanner, Proposal, ProposedPlanner,
    RolloutPlan, SampledPlanner, SampledPolicy,
};
mod _deterministic;
pub use _deterministic::Deterministic;
mod _survival;
pub use _survival::{Survival, SurvivalCheck, SurvivalError, SurvivalGuard};
mod _game;
mod _game_leaves;
pub use _game_leaves::GameLeaves;
mod _game_model;
pub use _game_model::GameModel;
mod _model;
pub use _model::{Model, ModelPlanner};
mod _review;
pub use _review::Reviewed;
#[cfg(test)]
mod _tests;
pub use _game::{GameEnv, GameError};

/// One training observation for a game. The state includes all information required by the planner.
pub type Position<G> = Discrete<G, <G as Game>::Action>;

/// A recommendation and its search targets, including for stored positions without a real step.
pub type SearchDecision<G> =
    Decision<<G as Game>::Action, TrainingTargets<<G as Game>::Action, <G as Game>::Utility>>;

/// One real decision with policy and value targets computed by search.
pub type SearchRow<G> = super::Transition<
    Position<G>,
    <G as Game>::Action,
    <G as Game>::Utility,
    TrainingTargets<<G as Game>::Action, <G as Game>::Utility>,
>;

/// A [`SearchRow`] collected with [`super::control::Collector`]. The action can come from exploration while the policy and value labels still describe the same search.
pub type RecordedSearchRow<G> = super::Transition<
    Position<G>,
    <G as Game>::Action,
    <G as Game>::Utility,
    super::control::Recorded<TrainingTargets<<G as Game>::Action, <G as Game>::Utility>>,
>;

/// How to use the recommendation and target distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Play {
    /// Play the search recommendation, including any exploration configured in the search itself.
    #[default]
    Recommended,
    /// Sample the teaching policy and return that same distribution as the target. For an explicit epsilon-greedy target, a positive exploration rate must give each eligible slot a representable share.
    Improved,
    /// Execute the first most probable target slot without a second draw. This can differ from the original search recommendation. Repeated proposals remain separate slots.
    Mode,
}

impl Play {
    /// How the teaching policy determines the action. `None` means the original recommendation takes precedence.
    #[must_use]
    pub fn selection(self) -> Option<Selection> {
        match self {
            Self::Recommended => None,
            Self::Improved => Some(Selection::Sample),
            Self::Mode => Some(Selection::Mode),
        }
    }

    /// Execute a search recommendation or draw from its labels.
    /// A missing recommendation is allowed for a target-based decision.
    pub fn choose<A: Copy, U>(
        self,
        recommended: Option<A>,
        info: &TrainingTargets<A, U>,
        rng: &mut Rng,
    ) -> Option<A> {
        match self.selection() {
            None => recommended,
            Some(selection) => info.select(selection, rng).copied(),
        }
    }
}

mod _target;
pub use crate::root::Target;
use _target::{choose, targets};

/// A failed planning step. The environment has not moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    Unbounded,
    /// No action is available for this readout. A mask or insufficient
    /// search coverage can cause this even in a nonterminal state.
    NoAction,
    InvalidPolicy,
    /// Initial or recurrent inference rejected an input.
    Model,
    Search(search::Error),
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unbounded => f.write_str("the planner needs a finite visit budget"),
            Self::NoAction => f.write_str("no available action at the root"),
            Self::InvalidPolicy => f.write_str("invalid target policy or distribution"),
            Self::Model => f.write_str("the model rejected a state or simulated action"),
            Self::Search(error) => write!(f, "search failed ({error})"),
        }
    }
}

impl std::error::Error for PlanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Search(error) = self {
            Some(error)
        } else {
            None
        }
    }
}

/// A search policy with a fresh tree for each decision, suitable for changing evaluator weights. The environment observes one real action, independent of how many simulations the search runs.
#[derive(Clone, Debug)]
pub struct Planner<E, A> {
    pub evaluator: E,
    /// The seed here is mixed with one word from the action stream per search.
    pub config: Config,
    /// Must have a finite budget. Root exclusions also respect the observation's legal list.
    pub spec: Spec<A>,
    /// Requested visits routed together per tree. The default of one follows the serial policy. Larger packets may change allocations and actions.
    /// Drivers apply [the search limit](crate::search::Search::packet_limit).
    /// A fresh recurrent plan also narrows parallel packets as the remaining
    /// [node capacity](crate::search::Config::node_limit) runs out.
    /// Batch independent roots first when serial decisions must be preserved.
    pub packet: u32,
    /// Maximum rows per call for initial and recurrent inference, or game evaluation. Defaults to one call per round. See [`Self::with_batch_limit`].
    pub batch_limit: Option<std::num::NonZeroUsize>,
    pub play: Play,
    /// Training and recorded-action targets. Defaults to the search's own distribution.
    pub target: Target,
}

impl<E, A> Planner<E, A> {
    /// Start with sequential halving, a packet of one, and the search recommendation.
    pub fn new(evaluator: E, budget: u32) -> Self {
        Self {
            evaluator,
            config: Config::default(),
            spec: Spec::halving(budget),
            packet: 1,
            batch_limit: None,
            play: Play::Recommended,
            target: Target::Improved,
        }
    }

    /// Limit each model or evaluator batch without changing the packet size, number of trees, or visit budget. Zero means one row. As in [`driver::lockstep_bounded`], row-independent evaluators give the same decisions. Recurrent models must keep handles from earlier batches valid until [`Model::release`].
    #[must_use]
    pub fn with_batch_limit(mut self, limit: usize) -> Self {
        self.batch_limit = std::num::NonZeroUsize::new(limit.max(1));
        self
    }

    fn limit(&self) -> usize {
        self.batch_limit
            .map_or(usize::MAX, std::num::NonZeroUsize::get)
    }

    /// Use the evaluator, inference limit and root exclusions for a complete Bellman sweep.
    /// Each observed action outside `spec.exclude` receives one evaluation.
    /// Visit settings, noise, play mode and the teaching target do not affect the sweep.
    /// Use [`OneStep::new`] on the evaluator to score the whole observation.
    pub fn one_step(&mut self) -> OneStep<'_, E, &[A]> {
        let limit = self.limit();
        OneStep::new(&mut self.evaluator)
            .with_batch_limit(limit)
            .excluding(&self.spec.exclude)
    }

    /// Adapt the evaluator while keeping this planner's search settings, masks, action rule, and teaching policy. For example, `planner.map_evaluator(GameModel::new)` can apply a [model horizon](ModelPlanner::with_horizon) to the same game and evaluator. See [`GameModel`] for differences in proofs and state sharing.
    #[must_use]
    pub fn map_evaluator<M>(self, adapt: impl FnOnce(E) -> M) -> Planner<M, A> {
        Planner {
            evaluator: adapt(self.evaluator),
            config: self.config,
            spec: self.spec,
            packet: self.packet,
            batch_limit: self.batch_limit,
            play: self.play,
            target: self.target,
        }
    }

    /// Apply this rule to targets, action queries, and the actions under [`Play::Improved`] or [`Play::Mode`] for games, recurrent models, and generated menus. Allocation and [`Play::Recommended`] are unchanged. An action query with no valued, available edge fails under an explicit rule.
    /// For forced moves that require a backed-up target, enable [`Config::search_single_action`].
    #[must_use]
    pub fn with_rule(self, rule: impl Into<crate::root::BranchRule>) -> Self {
        self.with_target(rule.into().into())
    }

    /// Choose the labels for this planner and any recorded-action queries. Allocation and the search recommendation stay unchanged.
    #[must_use]
    pub fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }
}

impl<E, A: Copy + Eq> Planner<E, A> {
    /// Construct fresh searches with the same seeds and legal masks as batched play.
    /// Use this with [`driver::lockstep_until`] to inspect intermediate roots or pause individual trees. No evaluator call or policy draw is made.
    ///
    /// # Errors
    ///
    /// Returns the first invalid observation or search configuration in input order.
    pub fn start_batch<'a, G: Game<Action = A> + 'a>(
        &self,
        observations: impl IntoIterator<Item = (u64, &'a Position<G>)>,
    ) -> Result<Vec<Search<G>>, PlanError>
    where
        A: 'a,
    {
        observations
            .into_iter()
            .map(|(seed, obs)| self.start(obs, &mut Rng::new(seed)))
            .collect()
    }

    /// Keep the finished searches for inspection or additional training targets.
    /// Seeds, action masks, evaluator batches and packet sizes match [`super::reanalyze`].
    /// There is no second draw from the teaching distribution. Read [`Search::outcome`] to compare root rules, visit schedules and action values on the same evidence.
    /// Raw training targets include masked slots with probability zero. Decisions returned by the planner also filter these slots from their policy vectors.
    ///
    /// # Errors
    ///
    /// As for batched play. Build every root before evaluating any leaves.
    pub fn search_batch<'a, G: Game<Action = A> + 'a>(
        &mut self,
        observations: impl IntoIterator<Item = (u64, &'a Position<G>)>,
    ) -> Result<Vec<Search<G>>, PlanError>
    where
        E: Evaluator<G>,
        A: 'a,
    {
        let mut trees = self.start_batch(observations)?;
        self.run_trees(&mut trees)?;
        Ok(trees)
    }

    // Collection and replay must see the same packet boundaries. The single driver can refill a partial packet immediately, so use that fast path only when a packet has no room for a second visit.
    fn run_trees<G: Game<Action = A>>(&mut self, trees: &mut [Search<G>]) -> Result<(), PlanError>
    where
        E: Evaluator<G>,
    {
        let packet = self.packet.max(1);
        let limit = self.limit();
        match trees {
            [] => Ok(()),
            [one] if packet == 1 => driver::single(one, &mut self.evaluator, 1, || false),
            _ => driver::lockstep_bounded(trees, &mut self.evaluator, packet, limit, || false),
        }
        .map_err(PlanError::Search)
    }

    fn start<G: Game<Action = A>>(
        &self,
        obs: &Position<G>,
        rng: &mut Rng,
    ) -> Result<Search<G>, PlanError> {
        let mut legal = Vec::new();
        obs.state.legal_actions(&mut legal);
        let spec = masked_spec(&self.spec, &obs.actions, &legal)?;
        let mut config = self.config;
        config.seed ^= rng.next_u64();
        let mut tree = Search::from_legal_actions(obs.state.clone(), config, legal);
        tree.begin(spec).map_err(PlanError::Search)?;
        Ok(tree)
    }
}

// The model or game checks the full legal set for duplicates.
fn check_observed<A: Eq>(observed: &[A], legal: &[A]) -> Result<(), PlanError> {
    observed_slots(observed, legal, |_| Ok(()))
}

// Resolve each position once. Consumers that need the model's weights
// can collect them in observation order while we validate the mask.
fn observed_slots<A: Eq>(
    observed: &[A],
    legal: &[A],
    mut emit: impl FnMut(usize) -> Result<(), PlanError>,
) -> Result<(), PlanError> {
    if observed.is_empty() {
        return Err(PlanError::NoAction);
    }
    if legal == observed {
        (0..legal.len()).try_for_each(emit)?;
    } else {
        for (i, action) in observed.iter().enumerate() {
            let slot = legal
                .iter()
                .position(|a| a == action)
                .filter(|_| !observed.iter().take(i).any(|a| a == action))
                .ok_or(PlanError::Search(search::Error::InvalidActions))?;
            emit(slot)?;
        }
    }
    Ok(())
}

fn masked_spec<A: Copy + Eq>(
    spec: &Spec<A>,
    observed: &[A],
    legal: &[A],
) -> Result<Spec<A>, PlanError> {
    if spec.budget.is_none() {
        return Err(PlanError::Unbounded);
    }
    check_observed(observed, legal)?;
    let mut spec = spec.clone();
    if legal != observed {
        spec.exclude
            .extend(legal.iter().copied().filter(|a| !observed.contains(a)));
    }
    Ok(spec)
}

type TargetDecision<A, U> = Decision<A, TrainingTargets<A, U>>;

impl<G: Game, E: Evaluator<G>> Policy<Position<G>> for Planner<E, G::Action> {
    type Action = G::Action;
    type Info = TrainingTargets<G::Action, G::Utility>;
    type Error = PlanError;

    fn act(
        &mut self,
        obs: &Position<G>,
        rng: &mut Rng,
    ) -> Result<Decision<G::Action, Self::Info>, PlanError> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &Position<G>,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        let readout = self.readout::<G::Utility, _>(None::<crate::root::TreeReadout>)?;
        let mut lane = Lane::new(obs, rng);
        let mut tree = self.start(obs, &mut lane.rng)?;
        self.run_trees(std::slice::from_mut(&mut tree))?;
        let choice = readout.decide(&mut lane, tree.outcome())?;
        lane.commit();
        Ok(choice)
    }
}

/// The batch path evaluates leaves from multiple searches together in each round.
impl<G: Game, E: Evaluator<G>> BatchPolicy<Position<G>> for Planner<E, G::Action> {
    type Action = G::Action;
    type Info = TrainingTargets<G::Action, G::Utility>;
    type Error = PlanError;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Position<G>>],
    ) -> Result<Vec<SearchDecision<G>>, PlanError> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Position<G>>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        Lane::batch(inputs, PlanError::NoAction, |lanes| {
            self.game_batch(lanes, None::<crate::root::TreeReadout>)
        })
    }
}
