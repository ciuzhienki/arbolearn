//! Fused traversal for device-generated roots with scalar dynamics.

use super::*;

/// Repeated [live searches](CudaLiveSearch) with the model compiled
/// into the traversal. Each row stops when its own budget is exhausted.
/// Known edges and terminal rows need no separate model dispatch.
/// Build with [`CudaLiveSearch::with_dynamics`].
pub struct CudaLiveRollout<M, F: Clone = f64, S = f64> {
    pub(super) live: CudaLiveSearch<F, S>,
    parameters: Buffer,
    kind: PhantomData<M>,
}

impl<F: Precision + Float + CubeElement, S: StateScalar + CubeElement> CudaLiveSearch<F, S> {
    /// Compile a [`TypedDynamics`] transition into search, with the
    /// same native representation as [`Recurrent::typed`]. Parameters
    /// are uploaded once. Empty parameter arrays bind one scalar.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite parameters and lengths outside the indexing limit.
    pub fn with_dynamics<M: TypedDynamics<S>>(
        self,
        parameters: Vec<S>,
    ) -> Result<CudaLiveRollout<M, F, S>, Error> {
        crate::recurrent::check_parameters(&parameters)?;
        let parameters = Buffer::owned(&self.search.batch.model.client, parameters);
        Ok(CudaLiveRollout {
            live: self,
            parameters,
            kind: PhantomData,
        })
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaLiveRollout<M, F, S>
{
    pub(super) fn launch<E>(
        &mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
    ) -> Result<(), CallbackError<E>> {
        self.live.bind(root)?;
        let s = &self.live.search;
        model::Inline {
            parameters: &self.parameters,
            initial: &s.initial,
            latent: &s.latent,
            scratch: &s.children,
            reward: &s.reward,
            value: &s.value,
            prior: &s.prior,
            projections: 0,
            offset: 0,
        }
        .submit::<M, S, F>(&s.batch);
        Ok(())
    }

    /// Enable or replay indexed sampling as in [`CudaLiveSearch::sample_from`].
    ///
    /// # Errors
    ///
    /// Checks that the Gumbel scale can represent every draw.
    pub fn sample_from(&mut self, turn: u32) -> Result<(), Error> {
        self.live.sample_from(turn)
    }

    /// Queue the [encoded decisions](CudaActions) without reading the
    /// search results into host memory.
    ///
    /// # Errors
    ///
    /// Reports a root callback error immediately. Row errors are
    /// encoded in the returned column.
    pub fn submit_actions<E>(
        &mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
    ) -> Result<CudaActions, CallbackError<E>> {
        self.launch(root)?;
        Ok(self.live.search.batch.action_column())
    }

    /// Read complete results in row order.
    ///
    /// # Errors
    ///
    /// Reports root generation, transition, numerical and transfer errors.
    pub fn run_columns<E>(
        &mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
    ) -> Result<Columns, CallbackError<E>> {
        self.launch(root)?;
        Ok(self.live.search.batch.read()?)
    }

    /// Retain the search trees for new backups and labels.
    ///
    /// # Errors
    ///
    /// Reports root callback errors. The first forest read checks
    /// per-row search errors.
    pub fn into_forest<E>(
        mut self,
        root: impl FnOnce(&CudaLiveRoots<'_, S>) -> Result<(), E>,
    ) -> Result<CudaForest, CallbackError<E>> {
        self.launch(root)?;
        Ok(CudaForest::freeze(self.live.search.batch))
    }
}
