//! Dispatch once per block to the same tree traversal in the requested precision.

use super::PackedTable;
use crate::ForestPlanner;
use crate::{
    Columns, Config, Error, Outcome, Planner, Root, kernel,
    plan::{self, Plan, Precision},
    results,
};
use arbolearn::{rl::planning::TreePlanner, root::TreePolicy, utility::Utility};
use std::borrow::Cow;

// The two concrete kernels also compile for CUDA. An associated constant lets
// the CPU compiler resolve the row function without a precision branch.
type Solve<F> =
    fn(usize, &[u32], &[F], &[u32], &[F], &[F], &[F], &mut [u32], &mut [F], &mut [u32], &mut [F]);

type Retain<F> = fn(&PackedTable<F>, &[Root], Config, usize) -> Result<crate::Forest, Error>;

pub trait Cpu: Precision + Default {
    const SOLVE: Solve<Self>;
    const RETAIN: Retain<Self>;
    fn reals(values: &[f64]) -> Cow<'_, [Self]>;
}
impl Cpu for f64 {
    const RETAIN: Retain<Self> =
        |table, roots, config, workers| table.run(roots, config, workers, Plan::finish);
    const SOLVE: Solve<Self> = kernel::solve;
    fn reals(values: &[f64]) -> Cow<'_, [Self]> {
        Cow::Borrowed(values)
    }
}
impl Cpu for f32 {
    const RETAIN: Retain<Self> =
        |table, roots, config, workers| table.run(roots, config, workers, Plan::finish);
    const SOLVE: Solve<Self> = kernel::single::solve;
    fn reals(values: &[f64]) -> Cow<'_, [Self]> {
        Cow::Owned(values.iter().map(|&x| x as f32).collect())
    }
}

impl<F: Cpu> PackedTable<F> {
    /// Run the same row program on CPU. Each distinct tree uses a separate region of the workspace. Identical roots can share the calculation for a deterministic batch with no exclusions or budget overrides.
    ///
    /// # Errors
    ///
    /// Checks all shapes, options, roots, and output values. A finite model whose cumulative return overflows gives [`Error::Numerical`].
    pub fn search(&self, roots: &[Root], config: Config) -> Result<Vec<Outcome>, Error> {
        self.search_parallel(roots, config, 1)
    }

    /// Share the batch across at most `workers` CPU threads, including the caller. Draws, output order, and row indices are independent of the worker count. Zero workers is invalid.
    pub fn search_parallel(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<Vec<Outcome>, Error> {
        self.run(roots, config, workers, |plan, results, scores, _, _| {
            plan.decode(results, scores)
        })
    }

    /// Return only [`Columns::action`](crate::Columns::action), in row order. A missing decision maps to -1. This checks the same transitions and numerical results as [`Self::search_parallel`] without collecting the other columns.
    pub fn search_actions(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<Vec<i64>, Error> {
        self.run(roots, config, workers, |plan, results, scores, _, _| {
            plan.decode(results, scores)
        })
    }

    /// As [`Self::search_parallel`], writing directly into contiguous [`Columns`].
    pub fn search_columns(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<Columns, Error> {
        self.run(roots, config, workers, |plan, results, scores, _, _| {
            plan.decode(results, scores)
        })
    }

    fn run<T: results::Output>(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
        finish: impl Fn(&Plan, &[u32], &[F], Vec<u32>, Vec<F>) -> Result<T, Error> + Sync,
    ) -> Result<T, Error> {
        plan::cpu(self, roots, config, workers, |plan, _, rows| {
            let reals = F::reals(&plan.reals);
            let mut tree = vec![0; plan.tree];
            let mut data = vec![F::default(); plan.data];
            let mut result = vec![0; plan.result];
            let mut scores = vec![F::default(); plan.scores];
            for row in 0..rows {
                (F::SOLVE)(
                    row,
                    &plan.params,
                    &reals,
                    &self.index,
                    &self.data,
                    &self.weights,
                    &self.values,
                    &mut tree,
                    &mut data,
                    &mut result,
                    &mut scores,
                );
            }
            finish(plan, &result, &scores, tree, data)
        })
    }

    /// Use table indices as observations and retain search supervision with each decision.
    /// For single-precision trees the planner checks improved policies with a
    /// tolerance of `1e-6`, normalizes in `f64` and recomputes the value of every
    /// player from the same distribution. Raw searches keep the original planes.
    pub fn planner(&self, config: Config) -> Planner<'_> {
        self.planner_parallel(config, 1)
    }

    /// Plan independent rows with up to `workers` CPU threads. A zero limit fails on the first nonempty batch.
    pub fn planner_parallel(&self, config: Config, workers: usize) -> Planner<'_> {
        Planner::new(self, config, move |roots| {
            self.search_parallel(roots, config, workers)
        })
    }

    /// Retain the visited trees for repeated [`crate::Forest::revalue`] calls.
    /// The original report is unchanged. Single-precision trees use widened
    /// predictions, rewards, discounts and chance probabilities when read back.
    /// This cannot recover visits or information lost to rounding during search.
    ///
    /// # Errors
    ///
    /// As for [`Self::search_columns`].
    pub fn search_forest(
        &self,
        roots: &[Root],
        config: Config,
        workers: usize,
    ) -> Result<crate::Forest, Error> {
        (F::RETAIN)(self, roots, config, workers)
    }

    /// Use [`Self::search_forest`] for collection and reanalysis under one
    /// tree policy. Choose a utility representing every player in the table.
    pub fn tree_planner<U: Utility>(
        &self,
        config: Config,
        policy: TreePolicy,
        workers: usize,
    ) -> TreePlanner<ForestPlanner<'_, U>> {
        ForestPlanner::host(self, config, policy, workers, move |roots| {
            self.search_forest(roots, config, workers)
        })
    }
}
