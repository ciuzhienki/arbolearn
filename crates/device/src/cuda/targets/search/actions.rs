//! Validate the complete root report but return a single decision word per row.

use super::{Buffer, CudaRollout, CudaSearch, Error, Source, check};
use super::{Client, CudaForest};
use crate::{
    CallbackError,
    cuda::{CudaMatrix, CudaRows},
    table::size,
};
use cubecl::prelude::*;

// Zero codes no action. The top two words are reserved for errors by `check`.
// The plan also needs at least three result planes plus two planes per action.
#[allow(clippy::indexing_slicing)]
#[cube(launch)]
fn choices<F: Float>(
    actions: usize,
    players: usize,
    result: &[u32],
    scores: &[F],
    output: &mut [u32],
) {
    let row = ABSOLUTE_POS;
    let rows = output.len();
    if row < rows {
        let status = check(row, rows, actions, players, F::max_value(), result, scores);
        output[row] = if status > actions as u32 {
            status
        } else {
            result[row]
        };
    }
}

impl<F: Float> Source<'_, F> {
    fn submit_actions(&self) -> CudaActions {
        let c = self.client;
        let output = Buffer::allocate::<u32>(c, self.rows);
        self.write_actions(&output);
        CudaActions {
            client: c.clone(),
            output,
            actions: self.actions,
        }
    }

    fn write_actions(&self, output: &Buffer) {
        let c = self.client;
        debug_assert_eq!(output.len, self.rows);
        choices::launch::<F>(
            c,
            CubeCount::Static(self.rows.div_ceil(128) as u32, 1, 1),
            CubeDim::new(c, 128),
            self.actions,
            self.players,
            self.result.arg(),
            self.scores.arg(),
            output.arg(),
        );
    }
}

/// An independent column of decisions for a device environment.
/// Search and validation are queued on [the client](Self::client).
/// Another search may immediately reuse the same workspace.
///
/// Each word is 0 for no decision, or `action + 1` for a zero-based
/// action. Only words in `1..=actions` can index the action table
/// after subtracting one. Treat every larger word as an error and
/// preserve it through any subsequent environment steps.
#[must_use]
pub struct CudaActions {
    client: Client,
    output: Buffer,
    actions: usize,
}

impl CudaActions {
    // Bind one non-overlapping view per turn to the same output allocation.
    // A failed callback never exposes the uninitialized tail.
    pub(in crate::cuda) fn record<T, F, E>(
        model: &mut T,
        turns: usize,
        batch: impl Fn(&T) -> &CudaSearch<'static, F>,
        mut launch: impl FnMut(&mut T, usize, Option<CudaRows<'_, u32>>) -> Result<(), CallbackError<E>>,
    ) -> Result<Self, CallbackError<E>>
    where
        F: crate::plan::Precision + Float + CubeElement + 'static,
    {
        if turns == 0 {
            return Err(Error::Dimensions.into());
        }
        let source = batch(model).source();
        let client = source.client.clone();
        let rows = source.rows;
        let actions = source.actions;
        let output = Buffer::allocate::<u32>(&client, size(turns, rows)?);
        let mut previous = None;
        for turn in 0..turns {
            launch(
                model,
                turn,
                previous.as_ref().map(|b| CudaRows::new(b, rows)),
            )?;
            let column = output.section::<u32>(turn * rows, rows)?;
            batch(model).source().write_actions(&column);
            previous = Some(column);
        }
        Ok(Self {
            client,
            output,
            actions,
        })
    }

    /// A predictor failed to supply a valid transition.
    pub const TRANSITION: u32 = u32::MAX - 1;
    /// The search produced an invalid numerical result.
    pub const NUMERICAL: u32 = u32::MAX;

    /// Submit the consumer on this client to avoid a host synchronization.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The upper bound on valid nonzero decision words.
    pub fn actions(&self) -> usize {
        self.actions
    }

    /// One encoded word per root. Use this read-only on [the client](Self::client).
    pub fn words(&self) -> CudaRows<'_, u32> {
        CudaRows::new(&self.output, self.output.len)
    }

    /// Finish the device writes for use on a separate stream. The column
    /// retains the same codes, including errors. No data crosses to the host.
    ///
    /// # Errors
    ///
    /// Reports device and layout errors. Inspect the codes on the device
    /// or use [`Self::read`] to check the search on the host.
    pub fn into_matrix(self) -> Result<CudaMatrix<u32>, Error> {
        self.export(|client, output| {
            cubecl::future::block_on(client.sync_buffers([&output.handle]))
                .map_err(|e| Error::Device(e.to_string()))
        })
    }

    fn export(
        self,
        wait: impl FnOnce(&Client, &Buffer) -> Result<(), Error>,
    ) -> Result<CudaMatrix<u32>, Error> {
        // Both constructors write on the allocation stream. CubeCL checks
        // the supplied handles but fences only the current stream. Return
        // to the producer even if the caller moved this column elsewhere.
        self.output.handle.stream.executes(|| {
            wait(&self.client, &self.output)?;
            CudaMatrix::new(&self.client, self.output.handle, self.output.len, 1)
        })
    }

    /// Download zero-based decisions. A missing decision becomes -1.
    ///
    /// # Errors
    ///
    /// Reports the first invalid search in row order or a transfer failure.
    pub fn read(self) -> Result<Vec<i64>, Error> {
        let bytes = self
            .client
            .read_one(self.output.handle)
            .map_err(|error| Error::Device(error.to_string()))?;
        let words = u32::from_bytes(&bytes);
        if words.len() != self.output.len {
            return Err(Error::Dimensions);
        }
        words
            .iter()
            .enumerate()
            .map(|(row, &word)| {
                if word == Self::TRANSITION {
                    Err(Error::Transition { row })
                } else if word as usize > self.actions {
                    Err(Error::Numerical { row })
                } else {
                    Ok(i64::from(word) - 1)
                }
            })
            .collect()
    }
}

impl<F: crate::plan::Precision + Float + CubeElement> CudaSearch<'_, F> {
    /// As [`Self::run_columns`], returning the action column alone. Missing decisions use -1. Only one word per row crosses to the host. All numerical checks still apply.
    pub fn run_actions(&mut self) -> Result<Vec<i64>, Error> {
        self.submit_actions().read()
    }

    /// Run a fresh search and queue the [encoded actions](CudaActions)
    /// for a device consumer without waiting for the host.
    pub fn submit_actions(&mut self) -> CudaActions {
        self.launch();
        self.action_column()
    }

    pub(in crate::cuda) fn action_column(&self) -> CudaActions {
        self.source().submit_actions()
    }

    pub(in crate::cuda) fn read_actions(&self) -> Result<Vec<i64>, Error> {
        self.action_column().read()
    }
}

impl<
    M: crate::TypedDynamics<S>,
    S: crate::StateScalar + CubeElement,
    F: crate::plan::Precision + Float + CubeElement,
> CudaRollout<'_, M, F, S>
{
    /// As [`CudaSearch::run_actions`] with the compiled recurrent model.
    pub fn run_actions(&mut self) -> Result<Vec<i64>, Error> {
        self.submit_actions().read()
    }

    /// As [`CudaSearch::submit_actions`] with compiled dynamics.
    pub fn submit_actions(&mut self) -> CudaActions {
        self.launch();
        self.batch.action_column()
    }
}

impl CudaForest {
    /// Queue [the original decisions](CudaActions) on this retained
    /// forest. Revaluing it does not change these actions.
    pub fn submit_actions(&self) -> CudaActions {
        if self.single {
            self.source::<f32>().submit_actions()
        } else {
            self.source::<f64>().submit_actions()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_environment::stream::StreamId;

    #[test]
    fn action_matrix_waits_on_the_producer_after_a_stream_switch() -> Result<(), Error> {
        let producer = StreamId::allocate();
        let receiver = StreamId::allocate();
        assert_ne!(producer, receiver);
        let codes = [0, 2, CudaActions::TRANSITION, CudaActions::NUMERICAL];
        let column = || {
            producer.executes(|| {
                let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: 0 }).client();
                CudaActions {
                    output: Buffer::upload(&client, &codes),
                    client,
                    actions: 2,
                }
            })
        };
        let (failed, ready) = (column(), column());
        receiver.executes(|| {
            // Check the fence itself. Reading the matrix can introduce a
            // wait that would hide an early return from the export.
            let fault = Error::Device("producer fence failed".into());
            let rejected = failed.export(|_, output| {
                assert_eq!(output.handle.stream, producer);
                assert_eq!(StreamId::current(), producer);
                Err(fault.clone())
            });
            assert_eq!(rejected.err(), Some(fault));
            assert_eq!(StreamId::current(), receiver);

            let matrix = ready.into_matrix()?;
            assert_eq!(StreamId::current(), receiver);
            assert_eq!(matrix.read()?, codes);
            Ok(())
        })
    }
}
