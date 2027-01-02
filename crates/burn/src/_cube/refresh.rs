//! Stage a set of device inputs for one graph replay. Validate all views
//! before the first copy. Keep action indices and masks in their original storage.
use crate::Error;
use burn::backend::{BoolStore, DType, TensorMetadata};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{
    calculate_cube_count_elemwise,
    prelude::*,
    server::CopyDescriptor,
    std::tensor::layout::linear::{LinearView, LinearViewMut},
};
use cubecl_common::bytes::Bytes;
use cubecl_environment::stream::StreamId;

#[cube]
fn copy<T: CubePrimitive>(
    src: Sequence<LinearView<'_, T>>,
    mut dst: Sequence<LinearViewMut<'_, T>>,
) {
    let i = ABSOLUTE_POS;
    let count = comptime!(src.len());
    #[unroll]
    for k in 0..count {
        let source = src.index(k);
        if source.is_in_bounds(i) {
            dst.index_mut(k).write(i, source.read(i));
        }
    }
}

#[cube(launch)]
fn refresh_kernel(
    floats: Sequence<LinearView<'_, f32>>,
    integers: Sequence<LinearView<'_, i32>>,
    masks: Sequence<LinearView<'_, u8>>,
    out: Sequence<LinearViewMut<'_, f32>>,
    ids: Sequence<LinearViewMut<'_, i32>>,
    flags: Sequence<LinearViewMut<'_, u8>>,
) {
    copy(floats, out);
    copy(integers, ids);
    copy(masks, flags);
}

/// The recording exclusively owns the destinations. Each appears once,
/// and none can alias a source. Sources can share storage.
#[derive(Default)]
pub(crate) struct Inputs(Vec<(CubeTensor, CubeTensor)>);

impl Inputs {
    pub(crate) fn push(&mut self, dst: &CubeTensor, src: CubeTensor) -> Result<(), Error> {
        if src.device != dst.device
            || src.handle.service != dst.handle.service
            || dst.handle.stream != StreamId::current()
            || self
                .0
                .first()
                .is_some_and(|(_, first)| first.handle.service != dst.handle.service)
            || src.dtype != dst.dtype
            || !matches!(
                src.dtype,
                DType::F32 | DType::I32 | DType::Bool(BoolStore::U8 | BoolStore::Native)
            )
            || src.shape() != dst.shape()
            || !(1..=u32::MAX as usize / 4).contains(&src.shape().num_elements())
            || src.handle.size() > u64::from(u32::MAX)
            || dst.handle.size() > u64::from(u32::MAX)
            || src.meta.is_tiled()
            || dst.meta.is_tiled()
        {
            return Err(Error::Dimensions);
        }
        self.0.push((src, dst.clone()));
        Ok(())
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        // Views of the same allocation share an identity even if their
        // shapes and offsets differ. Check across groups before any launch.
        let id = |tensor: &CubeTensor| tensor.handle.memory.clone().binding().id();
        let mut outputs = std::collections::HashSet::with_capacity(self.0.len());
        if self.0.iter().any(|(_, dst)| !outputs.insert(id(dst)))
            || self.0.iter().any(|(src, _)| outputs.contains(&id(src)))
        {
            return Err(Error::Dimensions);
        }
        Ok(())
    }

    pub(crate) fn upload(
        self,
        launch: impl FnOnce() -> Result<(), Error> + Send,
    ) -> Result<(), Error> {
        self.validate()?;
        // Bound kernel arguments and code size independently of network depth.
        for group in self.0.chunks(8) {
            let Some((_, first)) = group.first() else {
                continue;
            };
            let mut floats = SequenceArg::new();
            let mut integers = SequenceArg::new();
            let mut masks = SequenceArg::new();
            let mut flags = SequenceArg::new();
            let mut out = SequenceArg::new();
            let mut ids = SequenceArg::new();
            let mut elements = 0;
            for (src, dst) in group {
                elements = elements.max(src.shape().num_elements());
                match src.dtype {
                    DType::I32 => {
                        integers.push(src.clone().into_linear_view());
                        ids.push(dst.clone().into_linear_view());
                    }
                    DType::Bool(_) => {
                        masks.push(src.clone().into_linear_view());
                        flags.push(dst.clone().into_linear_view());
                    }
                    _ => {
                        floats.push(src.clone().into_linear_view());
                        out.push(dst.clone().into_linear_view());
                    }
                }
            }
            let client = &first.client;
            let dim = CubeDim::new(client, elements);
            let cubes = calculate_cube_count_elemwise(client, elements, dim);
            refresh_kernel::launch(client, cubes, dim, floats, integers, masks, out, ids, flags);
        }
        let (_, first) = self.0.first().ok_or(Error::Dimensions)?;
        super::after_writes(
            &first.client,
            self.0.iter().map(|(_, dst)| &dst.handle),
            launch,
        )
    }
}

fn loss_value(bytes: &[u8]) -> Result<f32, Error> {
    let value = f32::from_ne_bytes(bytes.try_into().map_err(|_| Error::Output)?);
    value
        .is_finite()
        .then_some(value)
        .ok_or(Error::NonFiniteLoss)
}

pub(crate) fn finish<'a>(
    loss: &burn::tensor::Tensor<1>,
    outputs: impl Iterator<Item = &'a CubeTensor> + Send,
) -> Result<f32, Error> {
    read_report(loss, 1, outputs, loss_value)
}

// A captured group may have one packed loss vector instead of separate
// scalars. Check every independent optimizer write at the same barrier.
#[cfg(feature = "profile-rolling")]
pub(crate) fn finish_vector<'a>(
    losses: &burn::tensor::Tensor<1>,
    steps: usize,
    outputs: impl Iterator<Item = &'a CubeTensor> + Send,
) -> Result<Vec<f32>, Error> {
    read_report(losses, steps, outputs, |bytes| {
        let (words, tail) = bytes.as_chunks::<{ size_of::<f32>() }>();
        if !tail.is_empty() || words.len() != steps {
            return Err(Error::Output);
        }
        words.iter().map(|word| loss_value(word)).collect()
    })
}

fn read_report<'a, T>(
    loss: &burn::tensor::Tensor<1>,
    steps: usize,
    outputs: impl Iterator<Item = &'a CubeTensor> + Send,
    decode: impl FnOnce(&[u8]) -> Result<T, Error>,
) -> Result<T, Error> {
    let tensor = super::raw(loss).ok_or(Error::Output)?;
    if tensor.handle.service != tensor.client.service_id()
        || tensor.handle.stream != StreamId::current()
        || steps == 0
        || tensor.shape().num_elements() != steps
    {
        return Err(Error::Output);
    }
    let args = CopyDescriptor::new(
        tensor.handle.binding(),
        tensor.meta.shape().clone(),
        tensor.meta.strides().clone(),
        size_of::<f32>(),
    );
    // As in read_one_tensor_async, build the descriptor list on the
    // service thread. The one-step path needs no vector of decoded losses.
    collect(
        &tensor.client,
        outputs,
        move || vec![args],
        |bytes| match bytes {
            [loss] => decode(loss),
            _ => Err(Error::Output),
        },
    )
}

// A replay overwrites the recorded scalar. Each earlier result must
// have its own allocation before the next replay reuses that address.
pub(crate) fn finish_group<'a>(
    losses: &[CubeTensor],
    outputs: impl Iterator<Item = &'a CubeTensor> + Send,
) -> Result<Vec<f32>, Error> {
    finish_reports(losses, 1, outputs)
}

// Check and enqueue all copies together. Whether an update emits one
// loss or a vector, no previous output may alias the next replay.
pub(crate) fn finish_reports<'a>(
    losses: &[CubeTensor],
    width: usize,
    outputs: impl Iterator<Item = &'a CubeTensor> + Send,
) -> Result<Vec<f32>, Error> {
    let [first, _, ..] = losses else {
        return Err(Error::Output);
    };
    let bytes_per_group = width
        .checked_mul(size_of::<f32>())
        .filter(|&n| n != 0)
        .ok_or(Error::Output)?;
    let count = losses.len().checked_mul(width).ok_or(Error::Output)?;
    let service = first.client.service_id();
    let stream = StreamId::current();
    let mut ids = std::collections::HashSet::with_capacity(losses.len());
    let mut copies = Vec::with_capacity(losses.len());
    for loss in losses {
        let binding = loss.handle.clone().binding();
        let strides: &[usize] = loss.meta.strides();
        if binding.service != service
            || binding.stream != stream
            || loss.dtype != DType::F32
            || loss.meta.is_tiled()
            || loss.meta.shape().as_slice() != [width]
            || strides != [1]
            || loss.handle.size_in_used() < bytes_per_group as u64
            || !ids.insert(binding.memory.id())
        {
            return Err(Error::Output);
        }
        copies.push(CopyDescriptor::new(
            binding,
            loss.meta.shape().clone(),
            loss.meta.strides().clone(),
            size_of::<f32>(),
        ));
    }
    collect(
        &first.client,
        outputs,
        move || copies,
        |bytes| {
            if bytes.len() != losses.len() {
                return Err(Error::Output);
            }
            let mut values = Vec::with_capacity(count);
            for block in bytes {
                if block.len() != bytes_per_group {
                    return Err(Error::Output);
                }
                for word in block.as_chunks::<{ size_of::<f32>() }>().0 {
                    values.push(loss_value(word)?);
                }
            }
            Ok(values)
        },
    )
}

// A loss can succeed independently of the optimizer's writes. Check both
// in one service call. CubeCL enqueues every copy before one stream fence.
fn collect<'a, T>(
    client: &Client,
    outputs: impl Iterator<Item = &'a CubeTensor> + Send,
    copies: impl FnOnce() -> Vec<CopyDescriptor> + Send,
    decode: impl FnOnce(&[Bytes]) -> Result<T, Error>,
) -> Result<T, Error> {
    use cubecl::cuda::CudaRuntime;
    use cubecl_common::device_handle::DeviceHandle;
    use cubecl_environment::future::reader::read_sync;
    use cubecl_server::runtime::Runtime;

    let service = client.service_id();
    let device = DeviceHandle::<<CudaRuntime as Runtime>::Server>::new(service.device);
    if device.service_id() != service {
        return Err(Error::Output);
    }
    let (writes, read) = device
        .exclusive(move || {
            (
                client.check(outputs.map(|v| &v.handle)),
                client.read_tensor_async(copies()),
            )
        })
        .map_err(|_| Error::Cuda("collecting Burn graph results"))?;
    // Always complete an enqueued read, even when an output was rejected.
    let bytes = read_sync(read).map_err(|_| Error::Output)?;
    let value = decode(&bytes)?;
    writes.map_err(|_| Error::Cuda("applying gradients after Burn graph replay"))?;
    Ok(value)
}

#[cfg(all(test, not(feature = "cpu")))]
pub(crate) mod tests;
