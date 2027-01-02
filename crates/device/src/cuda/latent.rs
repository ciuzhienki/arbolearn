//! Upload a frozen recurrent network independently of the current root batch.

use super::*;
use crate::nn::{_latent::inputs, Latent, LatentNetwork};
use arbolearn::rl::{
    Discrete,
    latent::{State, Weights},
};
use arbolearn::utility::Utility;

/// CUDA work assignment for a model built with [`Recurrent::from_latent`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LatentSchedule {
    /// Select by tree precision, hidden width and number of roots.
    #[default]
    Auto,
    /// A thread owns a tree and computes all its predictions.
    Thread,
    /// A warp owns a tree and divides each prediction among its lanes.
    Warp,
}

impl LatentSchedule {
    pub(super) fn cooperative(self, width: usize, roots: usize, single: bool) -> bool {
        match self {
            Self::Thread => false,
            Self::Warp => true,
            Self::Auto => {
                // The warp kernel shares the matrix work. For small
                // predictions a thread per tree can keep more roots in
                // flight. Use the paired benchmark to retune on other GPUs.
                let threshold = match (single, roots) {
                    (_, ..=256) => 16,
                    (true, ..=512) => 32,
                    (true, ..=1024) => 48,
                    (true, ..=2048) | (false, ..=512) => 64,
                    (true, ..=4096) | (false, ..=1024) => 96,
                    (true, ..=8192) | (false, ..=2048) => 128,
                    (false, ..=4096) => 160,
                    _ => 192,
                };
                width >= threshold
            }
        }
    }
}

/// The model stays on one CUDA device while root observations change.
/// The original single-precision snapshot remains available for real frames.
#[derive(Clone)]
pub struct CudaLatentNetwork<U = f64> {
    weights: Weights<U>,
    client: Client,
    parameters: Buffer,
    limit: Option<Projections>,
    zero_discount: bool,
}

impl<U: Utility> LatentNetwork<U> {
    /// Upload the dynamics and head once. Requires a working CUDA device.
    /// The widened host buffer can be released when the transfer finishes.
    pub fn into_cuda(self, device: usize) -> CudaLatentNetwork<U> {
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        let zero_discount = self.parameters.first() == Some(&0.);
        let parameters = Buffer::owned(&client, self.parameters.into_vec());
        CudaLatentNetwork {
            weights: self.weights,
            client,
            parameters,
            limit: self.limit,
            zero_discount,
        }
    }
}

impl<U: Utility> CudaLatentNetwork<U> {
    /// Encode real frames with this snapshot before preparing new roots.
    pub fn weights(&self) -> &Weights<U> {
        &self.weights
    }

    /// Upload the initial states and predictions, sharing the frozen device
    /// parameters. Older batches can continue searching independently.
    ///
    /// # Errors
    ///
    /// As in [`LatentNetwork::prepare`].
    pub fn prepare<'a>(
        &self,
        observations: impl IntoIterator<
            Item = &'a Discrete<State<U>, usize>,
            IntoIter: ExactSizeIterator,
        >,
    ) -> Result<CudaModel<'static, Latent>, Error>
    where
        U: 'a,
    {
        let (table, initial) = inputs(&self.weights, observations.into_iter())?;
        self.bind(table, initial)
    }

    /// Prepare a compact search tree on the resident network. Only the
    /// narrowed root table and the original hidden states cross the bus.
    ///
    /// # Errors
    ///
    /// As in [`Self::prepare`] and [`crate::Recurrent::into_f32`].
    pub fn prepare_f32<'a>(
        &self,
        observations: impl IntoIterator<
            Item = &'a Discrete<State<U>, usize>,
            IntoIter: ExactSizeIterator,
        >,
    ) -> Result<CudaModel<'static, Latent, f32>, Error>
    where
        U: 'a,
    {
        let (table, initial) = inputs(&self.weights, observations.into_iter())?;
        self.bind(crate::table::Draft::new(table)?.finish()?, initial)
    }

    fn bind<F: Precision + Float + CubeElement>(
        &self,
        mut table: PackedTable<F>,
        initial: Vec<f64>,
    ) -> Result<CudaModel<'static, Latent, F>, Error> {
        table.state_bytes = size_of_val(initial.as_slice()) / table.states();
        let roots = CudaTable::with_client(Cow::Owned(table), self.client.clone());
        let hidden = Buffer::owned(&self.client, initial);
        Ok(CudaModel::from_buffers(
            roots,
            self.parameters.clone(),
            hidden,
            self.limit,
            self.zero_discount,
        ))
    }
}

#[test]
fn schedule_depends_on_precision_and_total_rows_and_keeps_overrides() {
    for (roots, double, single) in [
        (256, 16, 16),
        (512, 64, 32),
        (1024, 96, 48),
        (2048, 128, 64),
        (4096, 160, 96),
        (8192, 192, 128),
        (8193, 192, 192),
    ] {
        for (f32, width) in [(false, double), (true, single)] {
            assert!(LatentSchedule::Auto.cooperative(width, roots, f32));
            assert!(!LatentSchedule::Auto.cooperative(width - 1, roots, f32));
            assert!(!LatentSchedule::Thread.cooperative(width, roots, f32));
            assert!(LatentSchedule::Warp.cooperative(width - 1, roots, f32));
        }
    }
}
