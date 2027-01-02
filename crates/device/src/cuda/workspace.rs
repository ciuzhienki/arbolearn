//! Calculate the CUDA storage before reserving the trees. The plan and the recurrent layout also drive the allocations.

use super::{Buffer, CubeElement, CudaModel, CudaRollout, CudaTable, Precision, Projections};
use crate::{
    Config, Error, Root, StateScalar, TypedDynamics,
    plan::{self, Plan},
};
use cubecl::prelude::Float;

// The plan checks each length against the device indexing limit. Count all planes in a wide accumulator before narrowing to host bytes.
pub(super) fn bytes<F>(plan: &Plan, extra_bytes: u64) -> Result<usize, Error> {
    let integers = plan.params.len() as u64 + plan.tree as u64 + plan.result as u64;
    let reals = plan.reals.len() as u64 + plan.data as u64 + plan.scores as u64;
    (integers * 4 + reals * size_of::<F>() as u64 + extra_bytes)
        .try_into()
        .map_err(|_| Error::Dimensions)
}

impl<F: super::Precision + super::CubeElement> CudaTable<'_, F> {
    /// Largest prepared workspace in bytes for [`Self::search_bounded`]. Pass `usize::MAX` for a single launch. This checks masks, schedules, and capacities on the host without allocating CUDA buffers.
    ///
    /// Includes inputs, tree storage, and root results. Excludes the resident model, allocator overhead, transfers, and device runtime. [`Self::search_actions_bounded`] needs an additional four bytes per row in the active block.
    pub fn workspace_bytes(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<usize, Error> {
        plan::largest(&self.table, roots, config, limit, |plan, _| {
            bytes::<F>(plan, 0)
        })
    }
}

struct Layout {
    capacity: usize,
    cooperative: bool,
    projections: usize,
    scratch: usize,
    value: usize,
    prior: usize,
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaModel<'_, M, F, S>
{
    /// As [`CudaTable::workspace_bytes`], including the latent states, cached
    /// projections, and temporary expansion buffers. Those model buffers stay
    /// in double precision even when the tree uses `f32`.
    pub fn workspace_bytes(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
    ) -> Result<usize, Error> {
        plan::largest(&self.roots.table, roots, config, limit, |plan, rows| {
            let x = self.layout(plan, config, roots.len(), rows)?;
            let state = (x.capacity as u64 + x.scratch as u64) * size_of::<S>() as u64;
            let predictions = (2 * x.value as u64 + x.prior as u64) * size_of::<f64>() as u64;
            bytes::<F>(plan, state + predictions)
        })
    }

    fn layout(
        &self,
        plan: &mut Plan,
        config: Config,
        total: usize,
        b: usize,
    ) -> Result<Layout, Error> {
        let h = self.width;
        // Fix the kernel for the original call. A short final block must keep the same order of operations.
        let cooperative = self
            .schedule
            .is_some_and(|s| s.cooperative(h, total, F::SINGLE));
        // The cooperative kernel evaluates its child in the state
        // array. Share one temporary horizon slot per lane.
        let scratch_rows = if cooperative && plan.parents() < plan.nodes {
            b
        } else {
            0
        };
        let capacity = crate::table::size(h, plan.parents() + scratch_rows)?;
        // Sibling actions in one tree can share a product. In the thread kernel the trees in a warp expand the root together but can diverge lower down. A cooperative warp shares one path throughout. Limit storage for large batches.
        let limit = match self.projection_limit {
            Projections::Limit(n) => n,
            Projections::Auto if h < 32 => 0,
            Projections::Auto if !cooperative => 1,
            Projections::Auto if total > 2048 => 8,
            Projections::Auto => 32,
        };
        let projections = plan.reserve_projections(limit, h, b, config.max_depth);
        // In the cooperative kernel the child goes straight into the leaf. A kernel with no scratch space still needs a valid binding.
        let scratch = (h * (projections + if cooperative { 0 } else { b })).max(1);
        Ok(Layout {
            capacity,
            cooperative,
            projections,
            scratch,
            value: self.roots.table.players * b,
            prior: self.roots.table.actions * b,
        })
    }

    pub(super) fn allocate(
        &self,
        mut plan: Plan,
        config: Config,
        total: usize,
        offset: usize,
        b: usize,
    ) -> Result<CudaRollout<'_, M, F, S>, Error> {
        let client = &self.roots.client;
        let Layout {
            capacity,
            cooperative,
            projections,
            scratch,
            value,
            prior,
        } = self.layout(&mut plan, config, total, b)?;
        Ok(CudaRollout {
            model: self,
            batch: self.roots.allocate(plan, b),
            offset,
            latent: Buffer::allocate::<S>(client, capacity),
            cooperative,
            projections,
            scratch: Buffer::allocate::<S>(client, scratch),
            reward: Buffer::allocate::<f64>(client, value),
            value: Buffer::allocate::<f64>(client, value),
            prior: Buffer::allocate::<f64>(client, prior),
        })
    }
}
