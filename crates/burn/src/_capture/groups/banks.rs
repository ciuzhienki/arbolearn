//! Private parameter banks for grouped training.
//! Construction only. Never remap the caller's optimizer or write to a
//! handle obtained from an ordinary learner (valid() can alias online).
use crate::{
    _capture::Snapshot,
    _cube::{Import, raw, refresh::Inputs},
    Error,
};
use burn::{
    backend::{Cuda, DType, TensorMetadata},
    module::{Module, ModuleMapper, Param},
    tensor::Tensor,
};
use burn_cubecl::{CubeDevice, ops::numeric::zeros_client, tensor::CubeTensor};
use cubecl_environment::stream::StreamId;
use std::collections::HashSet;

#[path = "banks/state.rs"]
pub(super) mod state;

// CUDA initializers pad rows, including odd output widths. Only the source
// of a checked copy may be pitched. Destination slices are always packed.
fn bytes(x: &CubeTensor, pitched: bool) -> Option<usize> {
    let strides: &[usize] = x.meta.strides();
    // Convolution filters can have more than two axes. Accept a
    // stack of equally pitched rows only, never a transpose or a
    // broadcast view. Check the complete stride chain before folding.
    let (&cols, axes) = x.meta.shape().as_slice().split_last()?;
    let (&1, outer) = strides.split_last()? else {
        return None;
    };
    let pitch = outer.last().copied().unwrap_or(cols);
    if outer.len() != axes.len() || (!pitched && pitch != cols) {
        return None;
    }
    let mut rows = 1usize;
    for (&extent, &stride) in axes.iter().zip(outer).rev() {
        if stride != rows.checked_mul(pitch)? {
            return None;
        }
        rows = rows.checked_mul(extent)?;
    }
    if x.handle.size() > u64::from(u32::MAX) {
        return None;
    }
    crate::_cube::f32_extent(
        rows,
        cols,
        pitch,
        x.handle.size(),
        x.handle.offset_start.unwrap_or(0),
        x.handle.offset_end.unwrap_or(0),
    )
}

// Use the same backing-store identity as Inputs::upload, not the device
// pointer or offset. Even two disjoint views of a single handle are refused.
fn check(groups: &[&[CubeTensor]], pitched: bool) -> Result<(), Error> {
    let first = groups
        .first()
        .and_then(|g| g.first())
        .ok_or(Error::Dimensions)?;
    let mut seen = HashSet::new();
    for group in groups {
        if group.is_empty() {
            return Err(Error::Dimensions);
        }
        for x in *group {
            if !matches!(x.device, CubeDevice::Cuda(_))
                || x.device != first.device
                || x.handle.service != first.handle.service
                || x.handle.service != x.client.service_id()
                || x.handle.stream != StreamId::current()
                || x.dtype != DType::F32
                || x.qparams.is_some()
                || x.meta.is_tiled()
                || bytes(x, pitched).is_none()
                || !seen.insert(x.handle.memory.clone().binding().id())
            {
                return Err(Error::Dimensions);
            }
        }
    }
    Ok(())
}

pub(super) fn disjoint(groups: &[&[CubeTensor]]) -> Result<(), Error> {
    check(groups, false)
}

// ModuleOptimizer::step uses Module::map, not visit. Check the actual
// gradient role, including the backend, on every parameter in that order.
struct Gather {
    train: bool,
    values: Vec<CubeTensor>,
    error: Option<Error>,
}

impl ModuleMapper for Gather {
    fn enter_module(&mut self, _: &str, kind: &str) {
        if kind == "Reparameterization" {
            self.error = Some(Error::Dimensions);
        }
    }

    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.error.is_none() {
            let x = p.val();
            if x.is_require_grad() != self.train || x.is_autodiff() != self.train {
                self.error = Some(Error::NoGradient);
            } else if let Some(x) = raw(&x.inner()) {
                self.values.push(x);
            } else {
                self.error = Some(Error::Dimensions);
            }
        }
        p
    }
}

fn gather(model: &impl Module, train: bool) -> Result<Vec<CubeTensor>, Error> {
    crate::_network::check_parameters(model)?;
    let mut slots = Gather {
        train,
        values: Vec::new(),
        error: None,
    };
    let _ = model.clone().map(&mut slots);
    slots.error.map_or(Ok(slots.values), Err)
}

pub(super) fn parameters(model: &impl Module) -> Result<Vec<CubeTensor>, Error> {
    let values = gather(model, true)?;
    disjoint(&[&values])?;
    Ok(values)
}

pub(super) fn frozen(model: &impl Module) -> Result<Vec<CubeTensor>, Error> {
    let values = gather(model, false)?;
    disjoint(&[&values])?;
    Ok(values)
}

// A fresh client.empty for every slot. Keep all owners alive until the
// checked logical copy has been enqueued. Only call outside capture.
pub(super) fn copies(items: &[CubeTensor]) -> Result<Vec<CubeTensor>, Error> {
    check(&[items], true)?;
    let mut work = Inputs::default();
    let mut values = Vec::with_capacity(items.len());
    for x in items {
        let dst = CubeTensor::new_contiguous(
            x.client.clone(),
            x.device.clone(),
            x.shape(),
            x.client.empty(bytes(x, true).ok_or(Error::Dimensions)?),
            DType::F32,
        );
        work.push(&dst, x.clone())?;
        values.push(dst);
    }
    work.upload(|| Ok(()))?;
    Ok(values)
}

pub(super) fn zeros_like(items: &[CubeTensor]) -> Result<Vec<CubeTensor>, Error> {
    disjoint(&[items])?;
    // zeros_client may allocate padded rows. Copy just the logical values,
    // as for the initial model. No host staging or uninitialized moments.
    let zeros = items
        .iter()
        .map(|x| zeros_client(x.client.clone(), x.device.clone(), x.shape(), DType::F32))
        .collect::<Vec<_>>();
    copies(&zeros)
}

// Rebuild only sealed, all-float modules. These IDs belong to a fresh
// diagnostic optimizer. They cannot index a caller's live Adam state.
pub(super) fn private<M: Snapshot>(model: &M, train: bool) -> Result<M, Error> {
    struct Replace {
        values: std::vec::IntoIter<CubeTensor>,
        train: bool,
        failed: bool,
    }
    impl ModuleMapper for Replace {
        fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let Some(x) = self.values.next().filter(|x| x.shape() == p.lazy_shape()) else {
                self.failed = true;
                return p;
            };
            let t = Tensor::<D>::from_primitive::<Cuda>(Cuda::import(x));
            Param::from_tensor(if self.train { t.autodiff() } else { t })
        }
    }
    let mut replace = Replace {
        values: copies(&gather(model, train)?)?.into_iter(),
        train,
        failed: false,
    };
    let result = model.clone().map(&mut replace);
    if replace.failed || replace.values.next().is_some() {
        return Err(Error::Dimensions);
    }
    Ok(result)
}

#[cfg(all(test, not(feature = "cpu")))]
#[path = "banks/tests.rs"]
mod tests;
