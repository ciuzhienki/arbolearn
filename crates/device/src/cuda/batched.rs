//! Keep the tree and state cache resident across batched model calls.

use super::*;
use crate::{BatchedModel, CallbackError, plan, table::size};
use std::{marker::PhantomData, num::NonZeroUsize};

mod dynamics;
mod fused;
pub use fused::CudaLiveRollout;
mod live;
mod noise;
#[cfg(test)]
mod profile;
pub use live::{CudaLiveRoots, CudaLiveSearch, CudaLiveShape};
mod rows;
mod sequence;
mod storage;
pub use rows::{CudaExpansion, CudaRows};

/// A frozen set of initial states and predictions for a batched CUDA
/// model. The callback can capture the model parameters independently.
pub struct CudaBatchedModel<'a, F: Clone = f64, S = f64> {
    state: PhantomData<S>,
    roots: CudaTable<'a, F>,
    initial: Buffer,
    width: usize,
    limit: Option<NonZeroUsize>,
}

impl<S: AsRef<[f64]>, F: Precision + CubeElement> BatchedModel<S, F> {
    /// Upload numeric states and root predictions once. As on the host,
    /// [`Self::with_batch_limit`] bounds the number of requests in a call.
    /// A CUDA block keeps the same rows between visits. Inactive rows are
    /// padded, so the driver never downloads an active count.
    ///
    /// # Errors
    ///
    /// States must be finite vectors of one nonzero width. A valid CUDA
    /// device and runtime are prerequisites.
    pub fn cuda(&self, device: usize) -> Result<CudaBatchedModel<'_, F>, Error> {
        self.cuda_typed::<f64>(device)
    }
}

impl<T, F: Precision + CubeElement> BatchedModel<T, F> {
    /// Keep each state component in its original scalar type on the GPU.
    /// For instance, use `cuda_typed::<f32>(0)` for neural state vectors
    /// or `cuda_typed::<u64>(0)` for bitboards. Copying a state never
    /// converts it to the precision of the tree statistics. Values, priors,
    /// rewards and discounts at the model boundary remain f64.
    ///
    /// # Errors
    ///
    /// All states must have the same nonzero width. Rejects nonfinite
    /// floating point components. Requires a usable CUDA device.
    pub fn cuda_typed<S: Numeric + CubeElement>(
        &self,
        device: usize,
    ) -> Result<CudaBatchedModel<'_, F, S>, Error>
    where
        T: AsRef<[S]>,
    {
        let width = self.states.first().ok_or(Error::Dimensions)?.as_ref().len();
        let values =
            crate::recurrent::encode_with(self.states.iter().map(AsRef::as_ref), width, |x| {
                x >= S::min_value() && x <= S::max_value()
            })?;
        let mut table = self.table.clone();
        table.state_bytes = size_of_val(values.as_slice()) / table.states();
        let roots = table.into_cuda(device);
        let initial = Buffer::owned(&roots.client, values);
        Ok(CudaBatchedModel {
            roots,
            initial,
            width,
            state: PhantomData,
            limit: self.batch_limit(),
        })
    }
}

/// Reusable buffers for one block. Each invocation resets all trees and
/// starts again from the uploaded predictions.
pub struct CudaBatchSearch<'a, F: Clone = f64, S = f64> {
    state: PhantomData<S>,
    batch: CudaSearch<'a, F>,
    initial: Cow<'a, Buffer>,
    offset: usize,
    rollout_seed: u32,
    latent: Buffer,
    pending: Buffer,
    parents: Buffer,
    actions: Buffer,
    visits: Buffer,
    children: Buffer,
    reward: Buffer,
    value: Buffer,
    prior: Buffer,
    actor: Buffer,
    discount: Buffer,
}

impl<F: Clone, S> CudaBatchedModel<'_, F, S> {
    /// Limit the trees and prediction rows resident in one search block.
    /// Each block completes all its rounds before the next begins. The
    /// expansion offset and rollout keys still refer to the original batch.
    /// This overrides any limit inherited from the host model.
    #[must_use]
    pub fn with_batch_limit(mut self, limit: NonZeroUsize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// The maximum roots in a block. `None` uses a single block.
    pub const fn batch_limit(&self) -> Option<NonZeroUsize> {
        self.limit
    }
}

impl<F: Precision + Float + CubeElement, S: Numeric + CubeElement> CudaBatchedModel<'_, F, S> {
    /// Prepare one block for repeated inference with the same search
    /// configuration. To handle more roots than [`Self::batch_limit`] allows,
    /// use [`Self::search`] to split the batch automatically.
    ///
    /// # Errors
    ///
    /// As for [`CudaTable::prepare`]. Returns [`Error::Config`] if this
    /// block exceeds the prediction limit.
    pub fn prepare(
        &self,
        roots: &[Root],
        config: Config,
    ) -> Result<CudaBatchSearch<'_, F, S>, Error> {
        if self.limit.is_some_and(|n| roots.len() > n.get()) {
            return Err(Error::Config);
        }
        self.allocate(Plan::new(&self.roots.table, roots, config)?, 0, roots.len())
    }

    fn allocate(
        &self,
        plan: Plan,
        offset: usize,
        n: usize,
    ) -> Result<CudaBatchSearch<'_, F, S>, Error> {
        let layout = self.layout(&plan, n)?;
        CudaBatchSearch::new(
            self.roots.allocate(plan, n),
            Cow::Borrowed(&self.initial),
            offset,
            layout,
        )
    }

    /// Search with a batched predictor. The callback must process the
    /// active rows of each [`CudaExpansion`]. Requests from different
    /// trees are independent. This caches one prediction per tree edge.
    ///
    /// # Errors
    ///
    /// Validates all roots before calling the model. Reports callback
    /// errors immediately. Search failures carry the original row index.
    pub fn search<E>(
        &self,
        roots: &[Root],
        config: Config,
        predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<Vec<Outcome>, CallbackError<E>> {
        self.blocks(roots, config, predict, |batch| batch.read())
    }

    /// As for [`Self::search`], returning contiguous columns.
    pub fn search_columns<E>(
        &self,
        roots: &[Root],
        config: Config,
        predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<Columns, CallbackError<E>> {
        self.blocks(roots, config, predict, |batch| batch.read())
    }

    /// As for [`Self::search`], downloading just one word per root.
    pub fn search_actions<E>(
        &self,
        roots: &[Root],
        config: Config,
        predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<Vec<i64>, CallbackError<E>> {
        self.blocks(roots, config, predict, |batch| batch.read_actions())
    }

    fn blocks<T: Output, E>(
        &self,
        roots: &[Root],
        config: Config,
        mut predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
        finish: impl Fn(&CudaSearch<'_, F>) -> Result<T, Error>,
    ) -> Result<T, CallbackError<E>> {
        let width = self.limit.map_or(roots.len(), NonZeroUsize::get);
        if roots.len() <= width {
            let mut block = self.prepare(roots, config)?;
            block.launch(&mut predict)?;
            return Ok(finish(&block.batch)?);
        }
        let table = &self.roots.table;
        let plans = Plan::blocks(table, roots, config, width)?;
        let mut output = T::allocate(roots.len(), table.actions, table.players);
        for (i, plan) in plans.into_iter().enumerate() {
            let offset = i * width;
            let mut block = self.allocate(plan, offset, width.min(roots.len() - offset))?;
            block.launch(&mut predict)?;
            output.append_group(finish(&block.batch).map_err(|e| plan::at_offset(e, offset))?);
        }
        Ok(output)
    }
}

// Each thread traverses an independent tree. Unlike a predictor using
// warp collectives, this kernel can use partial warps. Spread small
// batches across multiprocessors before packing more trees into a warp.
// Short action scans have less divergent work per level.
fn traversal_block(rows_per_sm: usize, actions: usize) -> usize {
    let (one, few) = if actions <= 16 { (4, 8) } else { (2, 32) };
    if rows_per_sm <= one {
        1
    } else if rows_per_sm <= few {
        4
    } else {
        32
    }
}

impl<F: Precision + Float + CubeElement, S: Numeric + CubeElement> CudaBatchSearch<'_, F, S> {
    /// Maximum number of predictions per root in this plan. The callback
    /// receives this many batches, even if some are entirely inactive.
    pub fn rounds(&self) -> usize {
        self.batch.plan.rounds
    }

    /// Reset the trees, search and read every result.
    pub fn run<E>(
        &mut self,
        mut predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<Vec<Outcome>, CallbackError<E>> {
        self.launch(&mut predict)?;
        Ok(self.batch.read()?)
    }

    /// As [`Self::run`], writing contiguous root results.
    pub fn run_columns<E>(
        &mut self,
        mut predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<Columns, CallbackError<E>> {
        self.launch(&mut predict)?;
        Ok(self.batch.read()?)
    }

    /// As [`Self::run`], reading only actions after numerical checks.
    pub fn run_actions<E>(
        &mut self,
        predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<Vec<i64>, CallbackError<E>> {
        Ok(self.submit_actions(predict)?.read()?)
    }

    /// Search and queue [the decisions](CudaActions) for a device
    /// consumer. No host results are required between rounds or searches.
    ///
    /// # Errors
    ///
    /// Reports predictor errors immediately. Inspect the returned
    /// column for per-row errors or use [`CudaActions::read`].
    pub fn submit_actions<E>(
        &mut self,
        mut predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<CudaActions, CallbackError<E>> {
        self.launch(&mut predict)?;
        Ok(self.batch.action_column())
    }

    /// Search and retain all trees on the device. As for
    /// [`CudaModel::search_forest`], the first read checks search errors.
    pub fn into_forest<E>(
        mut self,
        mut predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<CudaForest, CallbackError<E>> {
        self.launch(&mut predict)?;
        Ok(CudaForest::freeze(self.batch))
    }

    fn launch<E>(
        &mut self,
        predict: &mut impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<(), CallbackError<E>> {
        let b = &self.batch;
        let hardware = &b.model.client.properties().hardware;
        let sms = hardware.num_streaming_multiprocessors.unwrap_or(64).max(1);
        let block = traversal_block(b.rows.div_ceil(sms as usize), b.model.actions);
        self.launch_sized(predict, block)
    }

    fn launch_sized<E>(
        &mut self,
        predict: &mut impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
        block: usize,
    ) -> Result<(), CallbackError<E>> {
        let b = &self.batch;
        let c = &b.model.client;
        let launch = if F::SINGLE {
            kernel::single::model::round::drive::launch::<S>
        } else {
            kernel::model::round::drive::launch::<S>
        };
        let rounds = self.rounds() as u32;
        if rounds == 0 {
            b.launch_roots();
            return Ok(());
        }
        for round in 0..=rounds {
            launch(
                c,
                CubeCount::Static(b.rows.div_ceil(block) as u32, 1, 1),
                CubeDim::new_1d(block as u32),
                round,
                rounds,
                b.params.arg(),
                b.reals.arg(),
                b.model.index.arg(),
                b.model.weights.arg(),
                b.model.values.arg(),
                self.initial.arg(),
                b.tree.arg(),
                b.data.arg(),
                b.result.arg(),
                b.scores.arg(),
                self.latent.arg(),
                self.pending.arg(),
                self.parents.arg(),
                self.actions.arg(),
                self.visits.arg(),
                self.children.arg(),
                self.reward.arg(),
                self.value.arg(),
                self.prior.arg(),
                self.actor.arg(),
                self.discount.arg(),
            );
            if round < rounds {
                predict(&self.expansion()).map_err(CallbackError::Model)?;
            }
        }
        Ok(())
    }
}
