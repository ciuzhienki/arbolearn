//! Apply the same tree policy to a compiled table or a recurrent batch.

use super::*;
use crate::Forest;
use arbolearn::rl::planning::{SearchLane, TreePlanner, TreeSearch};
use arbolearn::root::TreePolicy;
use arbolearn::search::TreeProgram;
use std::marker::PhantomData;
use tree::{Build, Row, Trees};

type Run<'a, E> = dyn Fn(&[Root]) -> Result<Trees, E> + Send + Sync + 'a;

/// A fixed set of initial states read by [`TreePlanner`]. An observation's
/// state indexes the table or recurrent batch. Each call builds fresh trees.
/// A new interior backup lists visited slots in numerical order. Use
/// `with_tree_policy(Target::Improved)` to keep the original completion
/// for unvisited actions. Each replay query returns all player coordinates.
///
/// Use [`Table::tree_planner`] or [`Recurrent::tree_planner`] and set
/// `planner.inner.play` to choose how to execute the target. A utility
/// must represent all players. A zero worker count or incompatible player
/// count fails at the first nonempty batch.
pub struct ForestPlanner<'a, U, E = Error> {
    table: &'a dyn Topology,
    run: Box<Run<'a, E>>,
    config: Config,
    utility: PhantomData<fn() -> U>,
    /// Defaults to [`Play::Recommended`], as for [`Planner`].
    pub play: Play,
}

impl<'a, U: Utility, E: From<Error>> ForestPlanner<'a, U, E> {
    fn new(
        table: &'a PackedTable<impl Precision>,
        config: Config,
        policy: TreePolicy,
        run: impl Fn(&[Root]) -> Result<Trees, E> + Send + Sync + 'a,
    ) -> TreePlanner<Self> {
        TreePlanner {
            inner: Self {
                table,
                run: Box::new(run),
                config,
                utility: PhantomData,
                play: Play::Recommended,
            },
            policy,
        }
    }

    pub(crate) fn host(
        table: &'a PackedTable<impl Precision>,
        config: Config,
        policy: TreePolicy,
        workers: usize,
        run: impl Fn(&[Root]) -> Result<Forest, E> + Send + Sync + 'a,
    ) -> TreePlanner<Self> {
        Self::new(table, config, policy, move |roots| {
            Ok(Trees::Host(run(roots)?, workers))
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn device(
        table: &'a PackedTable<impl Precision>,
        config: Config,
        policy: TreePolicy,
        run: impl Fn(&[Root]) -> Result<crate::cuda::CudaForest, E> + Send + Sync + 'a,
    ) -> TreePlanner<Self> {
        Self::new(table, config, policy, move |roots| {
            Ok(Trees::Cuda(Box::new(run(roots)?)))
        })
    }
}

impl<U: Utility, E: From<Error>> Build<usize> for ForestPlanner<'_, U, E> {
    type Failure = E;

    fn tree_options(&self) -> Decisions {
        Decisions {
            config: self.config,
            play: self.play,
            target: Target::Improved,
        }
    }

    fn trees<'a>(
        &mut self,
        observations: &[&Observation],
        streams: impl Iterator<Item = &'a Rng>,
        read: &mut tree::Read,
    ) -> Result<Trees, E> {
        if self.table.players() != usize::from(U::PLAYERS) {
            return Err(Error::Dimensions.into());
        }
        let options = self.tree_options();
        let roots = observations
            .iter()
            .zip(streams)
            .enumerate()
            .map(|(row, (obs, rng))| options.root(self.table, row, obs.state, obs, rng))
            .collect::<Result<Vec<_>, _>>()?;
        read.capture(self.table, &roots)?;
        (self.run)(&roots)
    }
}

impl<U: Utility, E: From<Error>, R: Copy + TreeProgram> TreeSearch<Observation, R>
    for ForestPlanner<'_, U, E>
{
    type Action = usize;
    type Utility = U;
    type Error = E;

    fn play(&self) -> Play {
        self.play
    }

    fn incomplete_tree_batch() -> E {
        Error::Dimensions.into()
    }

    fn search_trees(
        &mut self,
        lanes: &mut [SearchLane<'_, Observation>],
        policy: R,
    ) -> Result<Vec<Row<U>>, E> {
        self.search_tree_costs(lanes, policy)
            .map(PolicyBatch::into_estimates)
    }

    fn search_tree_costs(
        &mut self,
        lanes: &mut [SearchLane<'_, Observation>],
        policy: R,
    ) -> Result<PolicyBatch<Row<U>>, E> {
        self.collect_trees(lanes, policy)
    }

    fn estimate_trees(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
        policy: R,
    ) -> Result<Vec<ActionEstimate<U>>, E> {
        self.query_trees(queries, policy)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    fn estimate_tree_costs(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
        policy: R,
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate<U>>, E> {
        self.query_trees(queries, policy)
    }
}

impl<M: TypedDynamics<S>, S: StateScalar, F: crate::recurrent::Engine> Recurrent<M, F, S> {
    /// Use a fresh [`Self::search_forest`] to collect labels and evaluate
    /// recorded actions. See [`ForestPlanner`].
    pub fn tree_planner<U: Utility>(
        &self,
        config: Config,
        policy: TreePolicy,
        workers: usize,
    ) -> TreePlanner<ForestPlanner<'_, U>> {
        ForestPlanner::host(&self.table, config, policy, workers, move |roots| {
            self.search_forest(roots, config, workers)
        })
    }
}

impl<S: Sync, F: crate::recurrent::Engine> BatchedModel<S, F> {
    /// As [`Self::planner`], applying one policy to the visited roots and
    /// their subtrees. The callback still sees only newly explored edges.
    pub fn tree_planner<'a, U: Utility, E>(
        &'a self,
        config: Config,
        policy: TreePolicy,
        predict: impl Fn(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>
        + Send
        + Sync
        + 'a,
    ) -> TreePlanner<ForestPlanner<'a, U, CallbackError<E>>> {
        ForestPlanner::host(
            &self.table,
            config,
            policy,
            self.workers().get(),
            move |roots| self.search_forest(roots, config, &predict),
        )
    }
}
