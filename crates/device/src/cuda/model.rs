//! Bind a compiled recurrent model to independent sets of initial predictions.

use super::*;
use crate::{Prediction, table::Snapshot};

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    Recurrent<M, F, S>
{
    /// Keep the initial predictions and parameters on one device between searches.
    pub fn cuda(&self, device: usize) -> CudaModel<'_, M, F, S> {
        CudaModel::upload(
            self.table.cuda(device),
            &self.parameters,
            &self.initial,
            self.projection_limit,
        )
    }

    /// Upload and own the model. Drop the host copies of the parameters and encoded histories after the transfer. Retain root metadata for planning new batches.
    pub fn into_cuda(self, device: usize) -> CudaModel<'static, M, F, S> {
        let roots = self.table.into_cuda(device);
        let zero_discount = self.parameters.first() == Some(&S::from_int(0));
        let weights = Buffer::owned(&roots.client, self.parameters.into_vec());
        let hidden = Buffer::owned(&roots.client, self.initial);
        CudaModel::from_buffers(roots, weights, hidden, self.projection_limit, zero_discount)
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Snapshot + Float + CubeElement>
    CudaModel<'_, M, F, S>
{
    /// Upload new predictions without uploading the dynamics parameters
    /// again. Each returned model owns its input buffers and can outlive
    /// the original. Existing workspaces keep their original predictions.
    ///
    /// # Errors
    ///
    /// As for [`Recurrent::rebind`]. A shape change requires a new model.
    pub fn rebind(
        &self,
        inputs: &[Prediction<Vec<S>>],
    ) -> Result<CudaModel<'static, M, F, S>, Error> {
        let (table, initial) = crate::recurrent::rebind(&self.roots.table, self.width, inputs)?;
        let client = self.roots.client.clone();
        let initial = Buffer::owned(&client, initial);
        Ok(CudaModel {
            marker: std::marker::PhantomData,
            width: self.width,
            projection_limit: self.projection_limit,
            schedule: self.schedule,
            user_warp: self.user_warp,
            parameters: self.parameters.clone(),
            roots: CudaTable::with_client(Cow::Owned(table), client),
            initial,
        })
    }
}

// Both fixed and device-generated roots feed the same recurrent
// traversal. All planes have the extents of the prepared plan.
pub(super) struct Inline<'a> {
    pub parameters: &'a Buffer,
    pub initial: &'a Buffer,
    pub latent: &'a Buffer,
    pub scratch: &'a Buffer,
    pub reward: &'a Buffer,
    pub value: &'a Buffer,
    pub prior: &'a Buffer,
    pub projections: usize,
    pub offset: usize,
}

impl Inline<'_> {
    pub(super) fn submit<
        M: TypedDynamics<S>,
        S: StateScalar + CubeElement,
        F: Precision + Float + CubeElement,
    >(
        &self,
        b: &CudaSearch<'_, F>,
    ) {
        if b.plan.rounds == 0 {
            return b.launch_roots();
        }
        let c = &b.model.client;
        let block = 64;
        let launch = if F::SINGLE {
            kernel::single::model::evaluate::launch::<M, S, S::Cache>
        } else {
            kernel::model::evaluate::launch::<M, S, S::Cache>
        };
        launch(
            c,
            CubeCount::Static(b.rows.div_ceil(block) as u32, 1, 1),
            CubeDim::new(c, block),
            b.params.arg(),
            b.reals.arg(),
            b.model.index.arg(),
            b.model.weights.arg(),
            b.model.values.arg(),
            self.parameters.arg(),
            self.initial.arg(),
            b.tree.arg(),
            b.data.arg(),
            b.result.arg(),
            b.scores.arg(),
            self.latent.arg(),
            self.scratch.arg(),
            self.reward.arg(),
            self.value.arg(),
            self.prior.arg(),
            self.parameters.len as u32,
            self.projections as u32,
            self.offset as u32,
        );
    }
}
