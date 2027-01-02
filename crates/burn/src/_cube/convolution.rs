//! Biasless F32 convolutions on the eager CUDA service. Use the Burn
//! gradient accumulator and the ordinary module kernels on a capability miss.
//! This provider covers odd kernels with symmetric same padding.
use super::{
    Import,
    vendor::{Buffers, Server, error},
};
use burn::{
    backend::{
        Cuda, DType,
        ops::{ConvOptions, ModuleOps},
        tensor::FloatTensor,
    },
    tensor::Tensor,
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_cubecl::{CubeDevice, kernel::into_contiguous, tensor::CubeTensor};
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::stream::StreamId;
use service::Operation;

mod library;
mod service;

#[cfg(all(test, not(feature = "cpu")))]
mod tests;

type Grid = FloatTensor<Cuda>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    input: [i32; 4],
    filter: [i32; 4],
    output: [i32; 4],
    padding: [i32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Forward,
    Data,
    Filter,
}

impl Geometry {
    fn same([n, c, h, w]: [usize; 4], [k, channels, r, s]: [usize; 4]) -> Option<Self> {
        if c != channels || r % 2 == 0 || s % 2 == 0 {
            return None;
        }
        // The descriptor addresses a signed 32-bit number of elements.
        let dims = |shape: [usize; 4]| {
            if shape.contains(&0) {
                return None;
            }
            i32::try_from(shape.into_iter().try_fold(1usize, usize::checked_mul)?).ok()?;
            Some(shape.map(|x| x as i32))
        };
        Some(Self {
            input: dims([n, c, h, w])?,
            filter: dims([k, c, r, s])?,
            output: dims([n, k, h, w])?,
            padding: [(r / 2) as i32, (s / 2) as i32],
        })
    }
}

// A permuted grid, a pitched filter upload and a gradient may all start
// with different strides. Keep each operand packed across its uses. In
// particular, the two adjoints share a single conversion of their delta.
fn packed(grid: Grid, filter: bool) -> Option<CubeTensor> {
    let raw = Cuda::eager(grid)?;
    if raw.dtype != DType::F32
        || raw.meta.is_tiled()
        || raw.qparams.is_some()
        || !matches!(raw.device, CubeDevice::Cuda(_))
        || (filter && raw.meta.strides().last() != Some(&1))
    {
        return None;
    }
    Some(into_contiguous(raw))
}

fn fits(x: &CubeTensor, shape: [i32; 4]) -> bool {
    let dims = shape.map(|n| n as usize);
    let span = dims.iter().product();
    let h = &x.handle;
    x.meta.shape().as_slice() == dims
        && x.is_contiguous()
        && super::f32_extent(
            1,
            span,
            span,
            h.size(),
            h.offset_start.unwrap_or(0),
            h.offset_end.unwrap_or(0),
        )
        .is_some()
}

fn run(shape: Geometry, pass: Pass, left: &CubeTensor, right: &CubeTensor) -> Option<Grid> {
    let (a, b, c) = match pass {
        Pass::Forward => (shape.input, shape.filter, shape.output),
        Pass::Data => (shape.output, shape.filter, shape.input),
        Pass::Filter => (shape.input, shape.output, shape.filter),
    };
    if left.device != right.device || !fits(left, a) || !fits(right, b) {
        return None;
    }
    let (dst, base) = super::vendor::destination(
        left,
        cubecl::server::MemoryLayoutDescriptor::contiguous(
            c.map(|n| n as usize).into(),
            size_of::<f32>(),
        ),
    )?;
    if !fits(&dst, c) {
        return None;
    }
    let op = Operation { shape, pass };
    let id = StreamId::current();
    let service = dst.handle.service;
    let device = DeviceHandle::<Server>::new(service.device);
    let tensors = [left, right, &dst].map(|t| t.handle.clone().binding());
    if service != device.service_id()
        || dst.handle.stream != id
        || tensors.iter().any(|t| t.service != service)
    {
        return None;
    }
    let bytes = op.bytes(&device, service, id)?;
    let scratch = if bytes == 0 {
        None
    } else {
        let size = bytes.checked_add(255)?;
        #[cfg(feature = "cuda-graph")]
        let buffer = crate::_capture::workspace::request(&dst, size)
            .unwrap_or_else(|| dst.client.empty(size).binding());
        #[cfg(not(feature = "cuda-graph"))]
        let buffer = dst.client.empty(size).binding();
        if buffer.stream != id || buffer.service != service {
            return None;
        }
        Some(buffer)
    };
    let buffers = Buffers {
        base,
        tensors,
        third: None,
        scratch,
    };
    device.submit(move |server| op.launch(server, id, buffers));
    Some(Cuda::import(dst))
}

#[derive(Debug)]
struct Convolution;

impl Backward<Cuda, 2> for Convolution {
    type State = (CubeTensor, CubeTensor, Geometry);
    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let [input, weight] = ops.parents;
        let (x, w, shape) = ops.state;
        let options = ConvOptions::new([1, 1], shape.padding.map(|n| n as usize), [1, 1], 1);
        let grad = grads.consume::<Cuda>(&ops.node);
        let delta = packed(grad.clone(), false);
        if let Some(parent) = input {
            let dx = delta
                .as_ref()
                .and_then(|dy| run(shape, Pass::Data, dy, &w))
                .unwrap_or_else(|| {
                    Cuda::conv2d_x_backward(
                        Cuda::import(x.clone()),
                        Cuda::import(w.clone()),
                        grad.clone(),
                        options.clone(),
                    )
                });
            grads.register::<Cuda>(parent.id, dx);
        }
        if let Some(parent) = weight {
            let dw = delta
                .as_ref()
                .and_then(|dy| run(shape, Pass::Filter, &x, dy))
                .unwrap_or_else(|| {
                    Cuda::conv2d_weight_backward(Cuda::import(x), Cuda::import(w), grad, options)
                });
            grads.register::<Cuda>(parent.id, dw);
        }
    }
}

pub(crate) fn try_same(input: &Tensor<4>, kernel: &Tensor<4>) -> Option<Tensor<4>> {
    if !super::eager_cuda(&input.device().inner()) || input.device() != kernel.device() {
        return None;
    }
    let shape = Geometry::same(input.dims(), kernel.dims())?;
    if !input.device().is_autodiff() {
        let x = packed(input.clone().try_into_primitive::<Cuda>().ok()?, false)?;
        let w = packed(kernel.clone().try_into_primitive::<Cuda>().ok()?, true)?;
        return Some(Tensor::from_primitive::<Cuda>(run(
            shape,
            Pass::Forward,
            &x,
            &w,
        )?));
    }
    let (x, nx) = input
        .clone()
        .try_into_primitive::<Autodiff<Cuda>>()
        .ok()?
        .into_parts();
    let (w, nw) = kernel
        .clone()
        .try_into_primitive::<Autodiff<Cuda>>()
        .ok()?
        .into_parts();
    let x = packed(x, false)?;
    let w = packed(w, true)?;
    let prep = Convolution
        .prepare::<NoCheckpointing>([nx, nw])
        .compute_bound()
        .stateful();
    let y = run(shape, Pass::Forward, &x, &w)?;
    let out = match prep {
        OpsKind::Tracked(op) => op.finish((x, w, shape), y),
        OpsKind::UnTracked(op) => op.finish(y),
    };
    Some(Tensor::from_primitive::<Autodiff<Cuda>>(out))
}
