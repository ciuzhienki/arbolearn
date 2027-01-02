//! Use the main library's recurrent inference interface in the fixed-width host driver.

use super::*;
use crate::{F32Table, Forest, MaterializeError, table::Snapshot};
use arbolearn::rl::control::Scorer;
use arbolearn::rl::planning::{Model, PlanError, SearchLane, TreePlanner, TreeSearch};
use arbolearn::search::TreeProgram;
use std::num::NonZeroUsize;
use tree::{Build, Row, Trees};

mod session;
use session::Session;

/// Distinguish failures of the model or its predictions from failures of the batch search.
pub type ModelError = CallbackError<PlanError>;

/// A live [`Model`] with fixed action slots and the same training targets as [`Planner`].
///
/// Supply a width covering both decision actions and chance outcomes. Slot IDs start at zero. Trees use numerical slot order, including for ties. The model still chooses its own handle type, observation type, and player coordinates. Predictions run on the caller's thread in batches of new edges. Use [`crate::Recurrent`] for a model compiled into a CUDA kernel.
///
/// [`Policy`], [`BatchPolicy`] and [`ActionEvaluator`] all start with fresh initial inference. Every returned handle retires via [`Model::release`] at the end of the call. An incomplete model response preserves the model's [`Model::incomplete_batch`] error.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, planning::ActionValues};
/// use arbolearn::rng::Rng;
/// use arbolearn::root::Rule;
/// use arbolearn_device::{Config, ModelPlanner};
/// use std::num::NonZeroUsize;
///
/// let scores = ActionValues::new(|state: &u8, a: usize| f64::from(*state) - a as f64);
/// let mut policy = ModelPlanner::new(scores, NonZeroUsize::new(3).unwrap(),
///     Config { budget: 2, ..Config::default() }).with_rule(Rule::GREEDY);
/// let choice = policy.act(&Discrete::new(7, [1, 2]), &mut Rng::new(1))?;
/// assert_eq!(choice.action, 1);
/// assert_eq!(choice.info.policy_value, [6.]);
/// # Ok::<(), arbolearn_device::ModelError>(())
/// ```
pub struct ModelPlanner<M> {
    pub model: M,
    pub config: Config,
    pub play: Play,
    pub target: Target,
    width: NonZeroUsize,
    workers: NonZeroUsize,
    precision: TreePrecision,
}

impl<M> ModelPlanner<M> {
    pub fn new(model: M, width: NonZeroUsize, config: Config) -> Self {
        Self {
            model,
            config,
            width,
            workers: NonZeroUsize::MIN,
            precision: TreePrecision::default(),
            play: Play::Recommended,
            target: Target::Improved,
        }
    }

    /// Distribute only the tree work. See [`BatchedModel::with_workers`].
    #[must_use]
    pub fn with_workers(mut self, workers: NonZeroUsize) -> Self {
        self.workers = workers;
        self
    }

    /// Set the precision for live search and tree readout. Enumeration
    /// still uses the explicit materialization method's output precision.
    #[must_use]
    pub fn with_precision(mut self, precision: TreePrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Weight the visited slots with the same rule as [`Planner::with_rule`].
    #[must_use]
    pub fn with_rule(self, rule: impl Into<arbolearn::root::BranchRule>) -> Self {
        self.with_target(rule.into().into())
    }

    #[must_use]
    pub fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    /// Apply the same interior and root rules for collection and replay
    /// as [`arbolearn::rl::planning::ModelPlanner::with_tree_policy`]. Returned
    /// labels use numerical order. Interior backups require visits and
    /// stored improved or recommended targets can use the completion.
    #[must_use]
    pub fn with_tree_policy<R: Copy + TreeProgram>(self, policy: R) -> TreePlanner<Self, R> {
        TreePlanner {
            inner: self,
            policy,
        }
    }

    /// As [`Planner::with_critic`], starting from a recurrent model. The critic sees the original observations, including any actions omitted from the target.
    #[must_use]
    pub fn with_critic<C>(self, critic: C) -> PolicyWithCritic<Self, C> {
        PolicyWithCritic::new(self, critic)
    }

    fn decisions(&self) -> Decisions {
        Decisions {
            config: self.config,
            play: self.play,
            target: self.target,
        }
    }

    /// Enumerate a finite [`Model`] once, using the same prediction checks and handle lifetime as live search. Each initial decision keeps its position in `observations` as its table index. The table contains every slot returned by the model. Reapply any extra root exclusions with [`Table::planner`] or [`Root::exclude`].
    ///
    /// Supply a stable identity for each live model handle. Two handles with equal keys must describe the same prediction and dynamics. Include the remaining horizon in the key when necessary. A newly allocated handle number may identify a visit instead of a state. See [`BatchedModel::materialize`] for limits and traversal order.
    ///
    /// # Errors
    ///
    /// Propagates model failures, invalid observations, inconsistent predictions, and state limit failures. Releases all model handles on success, error, and unwinding.
    pub fn materialize<S, K: std::hash::Hash + Eq>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        max_states: usize,
        batch_limit: NonZeroUsize,
        key: impl Fn(&M::Handle) -> K,
    ) -> Result<Table, MaterializeError<PlanError>>
    where
        M: Model<S, usize>,
    {
        self.materialize_as(observations, max_states, batch_limit, key)
    }

    /// Enumerate a compact finite model with [`BatchedModel::materialize_f32`].
    /// All model calls and identity checks use the original precision.
    ///
    /// # Errors
    ///
    /// As [`Self::materialize`], with additional checks for overflow or loss of
    /// prior support in single precision. Releases handles on every exit.
    pub fn materialize_f32<S, K: std::hash::Hash + Eq>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        max_states: usize,
        batch_limit: NonZeroUsize,
        key: impl Fn(&M::Handle) -> K,
    ) -> Result<F32Table, MaterializeError<PlanError>>
    where
        M: Model<S, usize>,
    {
        self.materialize_as(observations, max_states, batch_limit, key)
    }

    fn materialize_as<F: Snapshot, S, K: std::hash::Hash + Eq>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        max_states: usize,
        batch_limit: NonZeroUsize,
        key: impl Fn(&M::Handle) -> K,
    ) -> Result<PackedTable<F>, MaterializeError<PlanError>>
    where
        M: Model<S, usize>,
    {
        if observations.len() > max_states {
            return Err(MaterializeError::Limit { max_states });
        }
        self.check(observations)?;
        let mut session = Session::new(&mut self.model, self.width.get());
        let driver = session.initial(observations)?.with_chance();
        for (row, observation) in observations.iter().enumerate() {
            Decisions::validate_slots(&driver.table, row, row, observation)?;
        }
        session.materialize(&driver, max_states, batch_limit, key)
    }

    fn check<S>(&self, observations: &[&Discrete<S, usize>]) -> Result<(), Error>
    where
        M: Model<S, usize>,
    {
        let width = self.width.get();
        let players = usize::from(M::Utility::PLAYERS);
        let row_size = crate::table::size(width, players + 2)? + players;
        crate::table::size(observations.len(), row_size)?;
        for (row, obs) in observations.iter().enumerate() {
            if obs.check_actions().is_err() || obs.actions.iter().any(|&a| a >= width) {
                return Err(Error::Root { row });
            }
        }
        Ok(())
    }

    /// Retain independent numeric trees, using one `(seed, observation)` per root. Each seed initializes the same stream as in [`ActionEvaluator`]. Input order and root exclusions are preserved. The play and target settings do not change the stored report.
    ///
    /// All model handles retire before this call returns. Use [`Forest::revalue`] to compare rules on the same support.
    ///
    /// # Errors
    ///
    /// Rejects an empty batch, invalid observation slots, bad predictions, or a failed search.
    pub fn search_forest<'a, S: 'a>(
        &mut self,
        inputs: impl IntoIterator<Item = (u64, &'a Discrete<S, usize>)>,
    ) -> Result<Forest, ModelError>
    where
        M: Model<S, usize>,
    {
        let (streams, observations): (Vec<_>, Vec<_>) = inputs
            .into_iter()
            .map(|(seed, obs)| (Rng::new(seed), obs))
            .unzip();
        if observations.is_empty() {
            return Err(Error::Dimensions.into());
        }
        self.retain(&observations, streams.iter(), None)
    }

    /// Score every observed action under an interior rule with one fresh search per batch. This is the fixed-width counterpart of [`arbolearn::rl::planning::ModelPlanner::revalued`]. A separate [`arbolearn::rl::control::ValuePolicy`] selects the root policy.
    ///
    /// Each row starts with the same seed. Every observed action needs a visit. Scores are in observation order and include all player coordinates. For a root rule that uses the actual visit counts, use [`Self::search_forest`].
    pub fn revalued<S>(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        seed: u64,
    ) -> impl Scorer<Discrete<S, usize>, Action = usize, Utility = M::Utility, Error = ModelError> + '_
    where
        M: Model<S, usize>,
    {
        let interior = interior.into();
        move |observations: &[&Discrete<S, usize>]| {
            interior
                .check_for::<M::Utility>()
                .map_err(|_| Error::Config)?;
            if observations.is_empty() {
                return Ok(Vec::new());
            }
            let mut trees = self.search_forest(observations.iter().map(|&obs| (seed, obs)))?;
            trees
                .score(observations, interior, self.workers.get())
                .map_err(ModelError::from)
        }
    }
}

// A failed conversion or search drops the session and releases every handle.
impl<S, M: Model<S, usize>, F: crate::recurrent::Engine> Prepared<ModelError, Forest>
    for (BatchedModel<usize, F>, &mut Session<'_, S, M>)
{
    fn topology(&self) -> &dyn Topology {
        &self.0.table
    }

    fn outcomes(&mut self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, ModelError> {
        self.0
            .search(roots, config, |batch, out| self.1.expand(batch, out))
    }

    fn forest(&mut self, roots: &[Root], config: Config) -> Result<Forest, ModelError> {
        self.0
            .search_forest(roots, config, |batch, out| self.1.expand(batch, out))
    }
}

impl<S, M: Model<S, usize>> Live<S> for ModelPlanner<M> {
    type Error = ModelError;
    type Utility = M::Utility;

    fn options(&self) -> Decisions {
        self.decisions()
    }

    type Retained = Forest;

    fn with_batch<T>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        run: impl FnOnce(&mut dyn Prepared<ModelError, Forest>) -> Result<T, ModelError>,
    ) -> Result<T, ModelError> {
        self.check(observations)?;
        let mut session = Session::new(&mut self.model, self.width.get());
        let driver = session
            .initial(observations)?
            .with_workers(self.workers)
            .with_chance();
        if self.precision == TreePrecision::F64 {
            return run(&mut (driver, &mut session));
        }
        let mut single = driver.into_f32()?;
        if self.precision == TreePrecision::F32Compensated {
            single = single.with_compensated_backups();
        }
        run(&mut (single, &mut session))
    }
}

impl<S, M: Model<S, usize>> Policy<Discrete<S, usize>> for ModelPlanner<M> {
    type Action = usize;
    type Info = Outcome;
    type Error = ModelError;

    fn act(&mut self, obs: &Discrete<S, usize>, rng: &mut Rng) -> Result<Choice, ModelError> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &Discrete<S, usize>,
        rng: &mut Rng,
    ) -> Result<arbolearn::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        self.choose_one(obs, rng)
    }
}

impl<S, M: Model<S, usize>> BatchPolicy<Discrete<S, usize>> for ModelPlanner<M> {
    type Action = usize;
    type Info = Outcome;
    type Error = ModelError;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, usize>>],
    ) -> Result<Vec<Choice>, ModelError> {
        self.act_batch_with_costs(inputs)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, usize>>],
    ) -> Result<arbolearn::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        self.choose_batch(inputs)
    }
}

impl<S, M: Model<S, usize>> ActionEvaluator<Discrete<S, usize>, usize, M::Utility>
    for ModelPlanner<M>
{
    type Error = ModelError;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
    ) -> Result<Vec<ActionEstimate<M::Utility>>, ModelError> {
        self.read_actions(queries).map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
    ) -> Result<PolicyBatch<ActionEstimate<M::Utility>>, ModelError> {
        self.read_actions(queries)
    }
}

impl<S, M: Model<S, usize>> Build<S> for ModelPlanner<M> {
    type Failure = ModelError;

    fn tree_options(&self) -> Decisions {
        self.decisions()
    }

    fn trees<'a>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        streams: impl Iterator<Item = &'a Rng>,
        read: &mut tree::Read,
    ) -> Result<Trees, ModelError> {
        Ok(Trees::Host(
            self.retain(observations, streams, Some(read))?,
            self.workers.get(),
        ))
    }
}

impl<S, M: Model<S, usize>, R: Copy + TreeProgram> TreeSearch<Discrete<S, usize>, R>
    for ModelPlanner<M>
{
    type Action = usize;
    type Utility = M::Utility;
    type Error = ModelError;

    fn play(&self) -> Play {
        self.play
    }

    fn incomplete_tree_batch() -> ModelError {
        Error::Dimensions.into()
    }

    fn search_trees(
        &mut self,
        lanes: &mut [SearchLane<'_, Discrete<S, usize>>],
        policy: R,
    ) -> Result<Vec<Row<M::Utility>>, ModelError> {
        self.search_tree_costs(lanes, policy)
            .map(PolicyBatch::into_estimates)
    }

    fn search_tree_costs(
        &mut self,
        lanes: &mut [SearchLane<'_, Discrete<S, usize>>],
        policy: R,
    ) -> Result<PolicyBatch<Row<M::Utility>>, ModelError> {
        self.collect_trees(lanes, policy)
    }

    fn estimate_trees(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
        policy: R,
    ) -> Result<Vec<ActionEstimate<M::Utility>>, ModelError> {
        self.query_trees(queries, policy)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn estimate_tree_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
        policy: R,
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate<M::Utility>>, ModelError> {
        self.query_trees(queries, policy)
    }
}
