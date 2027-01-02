//! Reuse fixed positions while generating fresh labels on the same CUDA device.

use super::{
    _batch::Inputs, _indexed::mask, Device, Error, Network, POLICY_TOLERANCE, PolicyValue,
    Position, PreparedBatch,
};
use crate::_network::append;
use arbolearn_device::cuda::{CudaTrainingMask, CudaTrainingSource};
use burn::backend::DispatchDevice;
use burn_cubecl::CubeDevice;

mod _import;
#[cfg(test)]
mod _tests;

/// A reusable ordered batch of positions, including the legal slots for each decision.
/// Build it with [`PolicyValue::prepare_cuda_positions`]. A search may give a legal slot no
/// visits or no mass, so its policy alone cannot supply the mask for the student.
pub struct CudaPositions {
    rows: usize,
    dimensions: [usize; 3],
    device: Device,
    inputs: Inputs,
    mask: CudaTrainingMask,
}

impl CudaPositions {
    /// Number of decisions, in the original order.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }
}

fn labels_error(error: arbolearn_device::Error) -> Error {
    match error {
        arbolearn_device::Error::Root { .. } => Error::PolicyTarget,
        arbolearn_device::Error::Numerical { .. } => Error::ValueTarget,
        arbolearn_device::Error::Dimensions => Error::Dimensions,
        _ => Error::Cuda("preparing resident decision labels"),
    }
}

impl<M: Network, C> PolicyValue<M, C> {
    /// Upload features and legal slots once for a single-device CUDA student. Supply
    /// features for each root in search order. Both heads use the same input and values
    /// have fixed player coordinates. The positions can outlive this student.
    ///
    /// # Errors
    ///
    /// Rejects an empty batch, malformed features, missing or repeated actions,
    /// out-of-range slots, a mover-relative head, and a batch split across devices.
    pub fn prepare_cuda_positions(&self, rows: &[Position<'_>]) -> Result<CudaPositions, Error> {
        let n = rows.len();
        if self.devices.shards(n)?.nth(1).is_some() || self.mover {
            return Err(Error::Dimensions);
        }
        let DispatchDevice::Cube(CubeDevice::Cuda(device)) = self.device.as_dispatch() else {
            return Err(Error::Cuda("selecting a CUDA student"));
        };
        let [width, actions, _] = self.dimensions();
        let mut features = Vec::with_capacity(n.checked_mul(width).ok_or(Error::Dimensions)?);
        let mut illegal = vec![true; n.checked_mul(actions).ok_or(Error::Dimensions)?];
        for (row, missing) in rows.iter().zip(illegal.chunks_exact_mut(actions)) {
            append(row.features, width, &mut features)?;
            mask(row.legal, missing)?;
        }
        let mask = CudaTrainingMask::new(actions, &illegal, device.index).map_err(labels_error)?;
        let train = self.device.clone().autodiff();
        Ok(CudaPositions {
            rows: n,
            dimensions: self.dimensions(),
            device: self.device.clone(),
            inputs: Inputs::new(n, width, features, illegal, &train),
            mask,
        })
    }

    /// Combine fixed inputs with a fresh CUDA search or forest readout. Pass a mutable
    /// search workspace to run it directly, a forest reference for the original search
    /// policy, or a borrowed decision batch for any other target rule. The caller must
    /// preserve root order, action numbering and player coordinates. Only a status word
    /// per decision returns to the host. The batch owns its `f32` labels and shares the
    /// immutable inputs. Reuse it with [`Self::update_prepared`] or [`Self::fit_prepared`]
    /// even after the next search or after dropping both arguments.
    ///
    /// # Errors
    ///
    /// Requires a compatible fixed-coordinate student and both inputs on its CUDA device.
    /// Rejects invalid probabilities, mass on a forbidden slot (before rounding), and
    /// values that overflow `f32`. No optimizer step occurs here.
    pub fn prepare_cuda_decisions(
        &self,
        positions: &CudaPositions,
        source: impl CudaTrainingSource,
    ) -> Result<PreparedBatch, Error> {
        let n = positions.rows;
        let [_, actions, players] = positions.dimensions;
        if positions.dimensions != self.dimensions()
            || self.mover
            || source.training_shape() != (n, actions, players)
        {
            return Err(Error::Dimensions);
        }
        // Validate the learner's actual partition before launching the search.
        // There must be one complete shard. Move the labels into it exactly once.
        let mut source = Some(source);
        self.prepare(n, |rows, device| {
            if rows.len() != n || &positions.device != device {
                return Err(Error::Dimensions);
            }
            let labels = source
                .take()
                .ok_or(Error::Dimensions)?
                .training_labels(&positions.mask, POLICY_TOLERANCE)
                .map_err(labels_error)?;
            let (policy, values) = _import::tensors(labels);
            Ok(positions.inputs.clone().with_labels(policy, values))
        })
    }
}
