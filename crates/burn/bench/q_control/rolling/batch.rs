//! Constant shapes for one eager CUDA replay experiment. The ordinary learner keeps compact successors.
use super::{Actions, Batch, Device, Error, Int, Readout, RootRule, Successors, Support, Tensor};
use crate::{
    _capture::gradient::matrix,
    _cube::{Import, eager_cuda, refresh::Inputs},
};
use burn::backend::{Cuda, DType, TensorMetadata};
use burn_cubecl::tensor::CubeTensor;
use cubecl_environment::stream::StreamId;

fn indices<const D: usize>(x: &Tensor<D, Int>) -> Result<CubeTensor, Error> {
    let data = x
        .clone()
        .inner()
        .try_into_primitive::<Cuda>()
        .map_err(|_| Error::Dimensions)?;
    Cuda::indices(data)
        .filter(|t| t.dtype == DType::I32)
        .ok_or(Error::Dimensions)
}

impl Successors {
    fn argmax_order(&self) -> Result<&Tensor<2, Int>, Error> {
        match (&self.root, &self.support) {
            (Readout::Weighted(RootRule::Argmax), Support::Order(ranks)) => Ok(ranks),
            _ => Err(Error::Cuda("expected an ordered Argmax batch")),
        }
    }
}

#[path = "columns.rs"]
mod columns;
pub(in crate::dqn) use columns::Stack;

impl Batch {
    // Choose the first live batch as the template for a bootstrap workload. Pass None for fixed labels or an entirely closed workload. The caller checks the PreparedBatch origins and learner configuration before this setup.
    pub(in crate::dqn) fn dense_snapshot(
        &self,
        device: &Device,
        template: Option<&Batch>,
    ) -> Result<Self, Error> {
        if !eager_cuda(device) || self.actions.current.is_tracked() || self.base.device() != *device
        {
            return Err(Error::Dimensions);
        }
        let shape = self.actions.current.dims();
        let template = template
            .map(|sample| {
                if sample.actions.current.dims() != shape || sample.base.device() != *device {
                    return Err(Error::Dimensions);
                }
                sample.successors.as_ref().ok_or(Error::Dimensions)
            })
            .transpose()?;
        let current = self.successors.as_ref();
        let successors = if let Some(live) = current.or(template) {
            let ranks = live.argmax_order()?;
            // Replay validated the compact shapes. Check the expanded work and storage before asking Burn to allocate the two full matrices.
            let [rows, width] = shape;
            let columns = ranks.dims()[1];
            if rows > u32::MAX as usize / 32
                || rows
                    .checked_mul(width.max(columns))
                    .is_none_or(|n| n > u32::MAX as usize / 4)
            {
                return Err(Error::Dimensions);
            }
            if let Some(other) = template
                && (other.selector != live.selector || other.argmax_order()?.dims()[1] != columns)
            {
                return Err(Error::Dimensions);
            }
            // Replay already maps closed rows to a valid placeholder. Select whole rows so the relative order of tied legal actions stays intact. The eager root kernel returns the reward before reading scores on a zero discount.
            let (next, ranks) = match &live.restore {
                Some(ids) => {
                    let ids = ids.clone().squeeze_dim::<1>(1);
                    (
                        live.next.clone().select(0, ids.clone()),
                        ranks.clone().select(0, ids),
                    )
                }
                None => (live.next.clone(), ranks.clone()),
            };
            Some(Successors {
                next,
                support: Support::Order(ranks),
                selector: live.selector,
                root: Readout::Weighted(RootRule::Argmax),
                weights: if current.is_some() {
                    live.weights.clone()
                } else {
                    live.weights.zeros_like()
                },
                restore: None,
            })
        } else {
            None
        };
        Ok(Self {
            actions: Actions {
                current: self.actions.current.clone(),
                taken: self.actions.taken.clone(),
            },
            base: self.base.clone(),
            successors,
        })
    }

    // Slot order is current, taken, base, followed for bootstraps by next, legal ranks, and discounts. Extract views without a device barrier.
    pub(in crate::dqn) fn recorded_inputs(&self) -> Result<Vec<CubeTensor>, Error> {
        let [n, inputs] = self.actions.current.dims();
        if self.actions.current.is_tracked()
            || self.actions.taken.dims() != [n, 1]
            || self.base.dims() != [n, 1]
        {
            return Err(Error::Dimensions);
        }
        let mut data = Vec::with_capacity(6);
        data.extend([
            matrix(&self.actions.current)?,
            indices(&self.actions.taken)?,
            matrix(&self.base)?,
        ]);
        if let Some(live) = &self.successors {
            let order = live.argmax_order()?;
            if live.restore.is_some()
                || live.next.dims() != [n, inputs]
                || order.dims()[0] != n
                || live.weights.dims() != [n, 1]
                || n > u32::MAX as usize / 32
            {
                return Err(Error::Dimensions);
            }
            data.extend([matrix(&live.next)?, indices(order)?, matrix(&live.weights)?]);
        }
        let first = data.first().ok_or(Error::Dimensions)?;
        if data.iter().any(|t| {
            t.device != first.device
                || t.handle.service != first.handle.service
                || t.handle.service != t.client.service_id()
                || t.handle.stream != StreamId::current()
                || !(1..=u32::MAX as usize / 4).contains(&t.shape().num_elements())
                || t.handle.size() > u64::from(u32::MAX)
                || t.meta.is_tiled()
        }) {
            return Err(Error::Dimensions);
        }
        Ok(data)
    }
}

#[cfg(all(test, not(feature = "cpu"), not(feature = "fusion")))]
#[path = "inputs.rs"]
mod tests;
