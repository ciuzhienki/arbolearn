//! One action tensor for an entire sequence of device decisions.

use super::*;

impl<F: Precision + Float + CubeElement, S: Numeric + CubeElement> CudaLiveSearch<F, S> {
    /// Run `turns` searches without intermediate host reads. Generate
    /// each new root from the turn index, the previous [action words](CudaActions)
    /// (`None` on the first turn), and any environment state you retain.
    /// Treat the previous words as read-only and launch on the root client.
    ///
    /// The result is one contiguous column in time-major order. Element
    /// `turn * rows + lane` belongs to that lane on that turn. The same
    /// index identifies an invalid prediction in [`CudaActions::read`].
    /// Each turn receives fresh root defaults and builds new trees.
    ///
    /// # Errors
    ///
    /// Rejects zero turns and oversized recordings before invoking either
    /// callback. A callback failure discards the partial recording. External
    /// environment changes already submitted are not rolled back.
    pub fn submit_sequence<E>(
        &mut self,
        turns: usize,
        mut root: impl FnMut(usize, Option<CudaRows<'_, u32>>, &CudaLiveRoots<'_, S>) -> Result<(), E>,
        mut predict: impl FnMut(&CudaExpansion<'_, S>) -> Result<(), E>,
    ) -> Result<CudaActions, CallbackError<E>> {
        CudaActions::record(
            self,
            turns,
            |s| &s.search.batch,
            |s, turn, previous| {
                s.bind(|b| root(turn, previous, b))?;
                s.search.launch(&mut predict)
            },
        )
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaLiveRollout<M, F, S>
{
    /// As [`CudaLiveSearch::submit_sequence`], using compiled dynamics.
    /// The previous column is read-only. Inspect [`CudaActions`] for the
    /// encoding before applying an action to the environment.
    ///
    /// # Errors
    ///
    /// Rejects zero turns and oversized recordings. A root callback
    /// failure discards the partial recording and leaves the search reusable.
    pub fn submit_sequence<E>(
        &mut self,
        turns: usize,
        mut root: impl FnMut(usize, Option<CudaRows<'_, u32>>, &CudaLiveRoots<'_, S>) -> Result<(), E>,
    ) -> Result<CudaActions, CallbackError<E>> {
        CudaActions::record(
            self,
            turns,
            |s| &s.live.search.batch,
            |s, turn, previous| s.launch(|b| root(turn, previous, b)),
        )
    }
}
