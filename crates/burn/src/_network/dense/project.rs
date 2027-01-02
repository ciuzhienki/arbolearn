//! Rank-two F32 projections. Register one operation on the Burn tape and
//! keep its ordinary gradient accumulation for all tracked parents.
#[cfg(feature = "cube-blas")]
use burn::backend::ops::FloatTensorOps;
use burn::{
    backend::{Backend, DType, DispatchKindConversion, DispatchTensor, tensor::FloatTensor},
    nn::Linear,
    tensor::Tensor,
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, NodeGuard, Ops, OpsKind},
};

// The optional vendor provider also serves both rank-two products in the
// adjoint. Every other backend keeps Burn's own linear derivatives.
trait Products: Backend {
    fn matrix(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_matmul(x, w)
    }

    fn bias_gradient(dy: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::linear_bias_backward(dy)
    }
    fn activation_gradient(out: FloatTensor<Self>, dy: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::relu_backward(out, dy)
    }
    fn input_gradient(w: FloatTensor<Self>, dy: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::linear_x_backward(w, dy)
    }
    fn weight_gradient(x: FloatTensor<Self>, dy: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::linear_weight_backward(x, dy)
    }
}

#[cfg(feature = "cpu-fast")]
impl Products for burn::backend::Flex {}

#[cfg(feature = "cube-linear")]
impl Products for burn::backend::Cuda {
    #[cfg(feature = "cube-blas")]
    fn matrix(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        crate::_cube::blas::matmul(x, w)
    }

    fn bias_gradient(dy: FloatTensor<Self>) -> FloatTensor<Self> {
        super::cube::bias_gradient(dy)
    }
    fn activation_gradient(out: FloatTensor<Self>, dy: FloatTensor<Self>) -> FloatTensor<Self> {
        super::super::rectifier::gradient(out, dy)
    }
    #[cfg(feature = "cube-blas")]
    fn input_gradient(w: FloatTensor<Self>, dy: FloatTensor<Self>) -> FloatTensor<Self> {
        crate::_cube::blas::matmul(dy, Self::float_swap_dims(w, 0, 1))
    }
    #[cfg(feature = "cube-blas")]
    fn weight_gradient(x: FloatTensor<Self>, dy: FloatTensor<Self>) -> FloatTensor<Self> {
        crate::_cube::blas::matmul(Self::float_swap_dims(x, 0, 1), dy)
    }
}

#[derive(Debug)]
struct Projection;

impl<B: Products, const N: usize> Backward<B, N> for Projection {
    type State = (
        Option<FloatTensor<B>>,
        Option<FloatTensor<B>>,
        Option<FloatTensor<B>>,
    );

    fn backward(self, ops: Ops<Self::State, N>, grads: &mut Gradients, _: &mut Checkpointer) {
        debug_assert!(matches!(N, 2 | 3));
        let mut parents = ops.parents.into_iter();
        let input = parents.next().flatten();
        let weight = parents.next().flatten();
        let bias = parents.next().flatten();
        let (x, w, activation) = ops.state;
        let mut grad = grads.consume::<B>(&ops.node);
        if let Some(out) = activation {
            grad = B::activation_gradient(out, grad);
        }
        debug_assert_eq!(input.is_some(), w.is_some());
        debug_assert_eq!(weight.is_some(), x.is_some());
        if let Some((parent, w)) = input.zip(w) {
            grads.register::<B>(parent.id, B::input_gradient(w, grad.clone()));
        }
        if let Some((parent, x)) = weight.zip(x) {
            grads.register::<B>(parent.id, B::weight_gradient(x, grad.clone()));
        }
        if let Some(parent) = bias {
            grads.register::<B>(parent.id, B::bias_gradient(grad));
        }
    }
}

pub(super) fn apply<const RELU: bool>(layer: &Linear, input: &Tensor<2>) -> Option<Tensor<2>> {
    let device = input.device();
    #[cfg(feature = "cpu-fast")]
    if device == crate::Device::flex() {
        return typed::<burn::backend::Flex, RELU>(layer, input, |x, w, b| {
            Some(super::flex::affine::<RELU>(x, w, b))
        });
    }
    #[cfg(feature = "cube-linear")]
    if crate::_cube::eager_cuda(&device.inner()) {
        return typed::<burn::backend::Cuda, RELU>(layer, input, |x, w, b| {
            Some(super::cube::affine::<RELU>(x, w, b))
        });
    }
    None
}

// A prefix of full rows keeps the CUDA address and row pitch.
// Trim only the binding's length. Keep the already valid start of an
// aligned subview. A suffix would need a different start
// address, so leave that slice and every other layout to Burn.
#[cfg(all(feature = "profile-graph", feature = "cube-lt"))]
pub(crate) fn first(values: &Tensor<2>, rows: usize) -> Tensor<2> {
    use crate::_cube::Import;
    use burn::backend::{Cuda, DType};
    let [n, width] = values.dims();
    if (1..n).contains(&rows)
        && width > 0
        && !values.is_autodiff()
        && let Ok(raw) = values.clone().try_into_primitive::<Cuda>()
        && let Some(mut x) = Cuda::eager(raw)
        && matches!(x.device, burn_cubecl::CubeDevice::Cuda(_))
        && x.dtype == DType::F32
        && x.qparams.is_none()
        && !x.meta.is_tiled()
        && let &[pitch, 1] = &x.meta.strides()[..]
        && x.handle.stream == cubecl_environment::stream::StreamId::current()
        && crate::_cube::f32_extent(
            n,
            width,
            pitch,
            x.handle.size(),
            x.handle.offset_start.unwrap_or_default(),
            x.handle.offset_end.unwrap_or_default(),
        )
        .is_some()
        && let Some(keep) = rows
            .checked_mul(pitch)
            .and_then(|len| len.checked_mul(size_of::<f32>()))
            .and_then(|bytes| u64::try_from(bytes).ok())
        && let Some(drop_bytes) = x.handle.size_in_used().checked_sub(keep)
    {
        // A narrowed replay slot can have trailing allocation padding.
        // End at the next row even if the parent binding extends further.
        x.handle = x.handle.offset_end(drop_bytes);
        x.meta.shape = [rows, width].into();
        return Tensor::<2>::from_primitive::<Cuda>(Cuda::import(x));
    }
    values.clone().narrow(0, 0, rows)
}

// Evaluate every row once, but attach only the prefix to the projection.
// Its input, activation and incoming gradient then have the same row count.
#[cfg(all(feature = "profile-graph", feature = "cube-lt"))]
pub(in crate::_network) fn prefix<const RELU: bool>(
    layer: &Linear,
    input: &Tensor<2>,
    all: Tensor<2>,
) -> Option<(Tensor<2>, Tensor<2>)> {
    use burn::backend::Cuda;
    let [rows, _] = input.dims();
    // This path needs the joint affine closure to produce both outputs.
    layer.bias.as_ref()?;
    let all = all.try_into_primitive::<Cuda>().ok()?;
    let mut full = None;
    let tracked = typed::<Cuda, RELU>(layer, input, |_, w, b| {
        let values = Tensor::<2>::from_primitive::<Cuda>(super::cube::affine::<RELU>(all, w, b));
        let prefix = first(&values, rows);
        full = Some(values);
        prefix.try_into_primitive::<Cuda>().ok()
    })?;
    Some((tracked, full?))
}

fn typed<B: Products, const RELU: bool>(
    layer: &Linear,
    input: &Tensor<2>,
    affine: impl FnOnce(FloatTensor<B>, FloatTensor<B>, FloatTensor<B>) -> Option<FloatTensor<B>>,
) -> Option<Tensor<2>>
where
    DispatchTensor: DispatchKindConversion<B> + DispatchKindConversion<Autodiff<B>>,
{
    let device = input.device();
    let weight = layer.weight.val();
    let [rows, inner] = input.dims();
    let [height, width] = weight.dims();
    if rows == 0
        || inner == 0
        || width == 0
        || height != inner
        || input.dtype() != DType::F32
        || weight.dtype() != DType::F32
    {
        return None;
    }
    let bias = layer.bias.as_ref().map(|bias| bias.val());
    if bias
        .as_ref()
        .is_some_and(|b| b.dims() != [width] || b.dtype() != DType::F32)
    {
        return None;
    }
    let plain = |x, w| {
        let y = B::matrix(x, w);
        Some(if RELU { B::relu(y) } else { y })
    };
    if !device.is_autodiff() {
        let x = input.clone().try_into_primitive::<B>().ok()?;
        let w = weight.try_into_primitive::<B>().ok()?;
        let y = match bias {
            Some(b) => affine(x, w, b.try_into_primitive::<B>().ok()?)?,
            None => plain(x, w)?,
        };
        return Some(Tensor::from_primitive::<B>(y));
    }
    let x = input.clone().try_into_primitive::<Autodiff<B>>().ok()?;
    let w = weight.try_into_primitive::<Autodiff<B>>().ok()?;
    // Only the opposite derivative needs each operand. In particular, a
    // frozen head must not keep its input alive just to differentiate bias.
    let save_x = w.is_tracked();
    let save_w = x.is_tracked();
    let (x, nx) = x.into_parts();
    let (w, nw) = w.into_parts();
    let inputs = save_x.then(|| x.clone());
    let weights = save_w.then(|| w.clone());
    if let Some(b) = bias {
        let (b, nb) = b.try_into_primitive::<Autodiff<B>>().ok()?.into_parts();
        record::<B, RELU, 3>([nx, nw, nb], inputs, weights, || affine(x, w, b))
    } else {
        record::<B, RELU, 2>([nx, nw], inputs, weights, || plain(x, w))
    }
}

// A biasless head has exactly two parents. Reuse the same tape operation
// and product provider, with no synthetic zero vector or bias derivative.
fn record<B: Products, const RELU: bool, const N: usize>(
    parents: [NodeGuard; N],
    inputs: Option<FloatTensor<B>>,
    weights: Option<FloatTensor<B>>,
    forward: impl FnOnce() -> Option<FloatTensor<B>>,
) -> Option<Tensor<2>>
where
    DispatchTensor: DispatchKindConversion<Autodiff<B>>,
{
    let op = <Projection as Backward<B, N>>::prepare::<NoCheckpointing>(Projection, parents);
    let result = match op.compute_bound().stateful() {
        OpsKind::Tracked(prep) => {
            let y = forward()?;
            // Burn masks gradients at and below zero. The post-activation
            // output has the same mask, including the NaN case.
            prep.finish((inputs, weights, RELU.then(|| y.clone())), y)
        }
        OpsKind::UnTracked(prep) => prep.finish(forward()?),
    };
    Some(Tensor::from_primitive::<Autodiff<B>>(result))
}
