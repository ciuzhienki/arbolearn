//! Reuse validated training tensors with new parameters and fresh gradient history at each update.

use super::{_batch::Batch, Device, Error, Network, PolicyValue, check_rate};
use crate::_parallel::Partition;
use std::ops::Range;

/// A policy and value batch. Split it across devices and upload it once.
///
/// Construct with `PolicyValue::prepare_targets` or [`PolicyValue::prepare_indexed`]. The tensors include features, masks, and labels. They are independent of the model weights and the original training rows. Reuse them across updates or compatible students with the same feature convention, action numbering, utility coordinates, and device layout. Keeping many batches alive retains their device memory.
pub struct PreparedBatch {
    pub(super) data: Partition<Batch>,
    dimensions: [usize; 3],
    mover: bool,
}

impl PreparedBatch {
    /// Number of policy targets and also the number of value targets.
    pub fn rows(&self) -> usize {
        self.data.rows
    }
}

impl<M: Network, C> PolicyValue<M, C> {
    pub(super) fn dimensions(&self) -> [usize; 3] {
        [
            self.network.inputs(),
            self.actions,
            self.network.outputs() - self.actions,
        ]
    }

    pub(super) fn prepare(
        &self,
        rows: usize,
        build: impl FnMut(Range<usize>, &Device) -> Result<Batch, Error>,
    ) -> Result<PreparedBatch, Error> {
        Ok(PreparedBatch {
            data: self.devices.prepare(rows, build)?,
            dimensions: self.dimensions(),
            mover: self.mover,
        })
    }

    /// Update the current model with the retained tensors. Each call computes a fresh loss and takes one optimizer step.
    ///
    /// # Errors
    ///
    /// Rejects mismatched widths, value conventions, or active device partitions before stepping. The usual loss and gradient checks still apply.
    pub fn update_prepared(&mut self, batch: &PreparedBatch) -> Result<f32, Error> {
        self.update_prepared_with_rate(batch, self.rate)
    }

    /// Use a different learning rate for this update, preserving the optimizer state.
    ///
    /// # Errors
    ///
    /// As [`Self::update_prepared`]. The rate must be positive and finite.
    pub fn update_prepared_with_rate(
        &mut self,
        batch: &PreparedBatch,
        rate: f64,
    ) -> Result<f32, Error> {
        check_rate(rate)?;
        self.compatible(batch)?;
        batch.data.step(
            &self.devices,
            &mut self.network,
            &mut self.optimizer,
            rate,
            Batch::loss,
        )
    }

    pub(super) fn compatible(&self, batch: &PreparedBatch) -> Result<(), Error> {
        if batch.dimensions != self.dimensions() || batch.mover != self.mover {
            return Err(Error::Dimensions);
        }
        batch.data.check(&self.devices)
    }

    /// Take one Adam step per mini-batch, in the given order. Return each loss before its step.
    ///
    /// On a single device this queues all steps and reads the losses together. With replicas it uses the ordinary synchronous reduction. The original network parameters and optimizer state remain available until every loss passes validation. Use bounded groups for long schedules because the staged updates need extra memory. As with replica training, use a network with no other mutable state.
    ///
    /// # Errors
    ///
    /// Rejects an empty schedule or any error of [`Self::update_prepared`]. An error leaves the original weights and optimizer state unchanged.
    pub fn fit_prepared<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a PreparedBatch>,
    ) -> Result<Vec<f32>, Error> {
        let data = batches
            .into_iter()
            .map(|batch| {
                self.compatible(batch)?;
                Ok(&batch.data)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        self.devices.fit(
            &mut self.network,
            &mut self.optimizer,
            self.rate,
            &data,
            Batch::loss,
        )
    }
}
