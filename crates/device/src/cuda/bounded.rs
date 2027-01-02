//! Search a large group of independent trees in smaller workspaces. The root schedule belongs to the original call, including any shared random stream.

use super::{CudaModel, CudaRollout, CudaSearch, CudaTable};
use crate::{
    Columns, Config, Error, Outcome, Planner, Root, StateScalar, TypedDynamics, plan,
    results::Output,
};
use cubecl::prelude::Float;

use super::{CubeElement, Precision};

impl<F: Precision + CubeElement> CudaTable<'_, F> {
    fn bounded<T: Output>(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
        run: impl Fn(&mut CudaSearch<'_, F>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        plan::bounded(&self.table, roots, config, limit, |plan, _, rows| {
            run(&mut self.allocate(plan, rows))
        })
    }

    /// As [`Self::search`], with at most `limit` trees in a CUDA workspace. The host retains the root schedule and output for all rows. Model buffers stay resident.
    ///
    /// A zero limit gives [`Error::Config`]. All roots are checked before launching the first block. Noise draws, results, and error indices follow the original input order.
    pub fn search_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<Vec<Outcome>, Error> {
        self.bounded(roots, config, limit, |batch| batch.run())
    }

    /// As [`Self::search_bounded`], returning a single row-major result.
    pub fn search_columns_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<Columns, Error> {
        self.bounded(roots, config, limit, |batch| batch.run_columns())
    }
}

impl<F: Precision + CubeElement + cubecl::prelude::Float> CudaTable<'_, F> {
    /// As [`Self::search_bounded`], transferring only one word per row.
    pub fn search_actions_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<Vec<i64>, Error> {
        self.bounded(roots, config, limit, |batch| batch.run_actions())
    }
}

impl<F: Precision + CubeElement> CudaTable<'_, F> {
    /// Use [`Self::search_bounded`] for batched or scalar decisions.
    pub fn planner_bounded(&self, config: Config, limit: usize) -> Planner<'_> {
        Planner::new(&self.table, config, move |roots| {
            self.search_bounded(roots, config, limit)
        })
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaModel<'_, M, F, S>
{
    fn bounded<T: Output>(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
        run: impl Fn(&mut CudaRollout<'_, M, F, S>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        plan::bounded(
            &self.roots.table,
            roots,
            config,
            limit,
            |plan, offset, rows| {
                run(&mut self.allocate(plan, config, roots.len(), offset, rows)?)
            },
        )
    }

    /// As [`CudaTable::search_bounded`], including the recurrent state cache in each block. [`crate::Request::row`] retains its index in `roots`. The full batch size determines the latent kernel schedule.
    pub fn search_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<Vec<Outcome>, Error> {
        self.bounded(roots, config, limit, |batch| batch.run())
    }

    /// As [`Self::search_bounded`], returning a single row-major result.
    pub fn search_columns_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<Columns, Error> {
        self.bounded(roots, config, limit, |batch| batch.run_columns())
    }

    /// As [`Self::search_bounded`], transferring only one word per row.
    pub fn search_actions_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<Vec<i64>, Error> {
        self.bounded(roots, config, limit, |batch| batch.run_actions())
    }

    /// Use [`Self::search_bounded`] for batched or scalar decisions.
    pub fn planner_bounded(&self, config: Config, limit: usize) -> Planner<'_> {
        Planner::new(&self.roots.table, config, move |roots| {
            self.search_bounded(roots, config, limit)
        })
    }
}
