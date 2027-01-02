//! Use Burn's reduction and broadcast its scalar adjoint. This works for
//! per-sample objectives, multi-player heads and strided views alike.
use burn::{
    backend::{Backend, DType, DispatchKindConversion, DispatchTensor, tensor::FloatTensor},
    tensor::Tensor,
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, unary},
};

pub(super) fn inverse_count(count: usize) -> f64 {
    1_f64 / count as f64
}

/// Keep reduction order independent of the derivative implementation.
pub(super) trait Reduction: Backend {
    const SINGLE_AXIS: bool;

    fn mean(x: FloatTensor<Self>, dims: [usize; 2]) -> FloatTensor<Self> {
        let value = match dims {
            [1, 1] => x,
            [_, 1] if Self::SINGLE_AXIS => Self::float_mean_dim(x, 0),
            [1, _] if Self::SINGLE_AXIS => Self::float_mean_dim(x, 1),
            _ => Self::float_mean(x),
        };
        Self::float_reshape(value, [1].into())
    }

    // Leave the adjoint as a scalar until an operation needs its values.
    fn scale(grad: FloatTensor<Self>, count: usize) -> FloatTensor<Self> {
        let incoming = Self::float_reshape(grad, [1, 1].into());
        if count == 1 {
            incoming
        } else {
            Self::float_mul_scalar(incoming, inverse_count(count).into())
        }
    }

    fn try_weighted(
        _slope: &FloatTensor<Self>,
        _grad: &FloatTensor<Self>,
        _count: usize,
    ) -> Option<FloatTensor<Self>> {
        None
    }

    fn weighted(
        slope: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        count: usize,
    ) -> FloatTensor<Self> {
        Self::try_weighted(&slope, &grad, count)
            .unwrap_or_else(|| Self::float_mul(slope, Self::scale(grad, count)))
    }
}

#[cfg(feature = "cpu-fast")]
impl Reduction for burn::backend::Flex {
    // Flex mean_dim adds values in a different order from a full reduction.
    const SINGLE_AXIS: bool = false;

    fn weighted(
        slope: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        count: usize,
    ) -> FloatTensor<Self> {
        use burn::backend::ops::FloatTensorOps;

        // The scalar is already on the CPU. Keep the f32 rounding of
        // scale() before multiplying, and let Flex reuse an owned slope.
        if slope.dtype() == DType::F32
            && let Some(&[g]) = grad.as_slice::<f32>()
        {
            let weight = if count == 1 {
                g
            } else {
                g * inverse_count(count) as f32
            };
            return Self::float_mul_scalar(slope, weight.into());
        }
        Self::float_mul(slope, Self::scale(grad, count))
    }
}

#[cfg(feature = "cube-loss")]
impl Reduction for burn::backend::Cuda {
    const SINGLE_AXIS: bool = true;

    fn try_weighted(
        slope: &FloatTensor<Self>,
        grad: &FloatTensor<Self>,
        count: usize,
    ) -> Option<FloatTensor<Self>> {
        super::cube::weighted(slope, grad, count)
    }
}

#[derive(Debug)]
struct Mean;

impl<B: Reduction> Backward<B, 1> for Mean {
    type State = [usize; 2];

    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        unary::<B, _>(ops.parents, ops.node, grads, |grad| {
            let [rows, width] = ops.state;
            let incoming = B::scale(grad, rows * width);
            if rows == 1 && width == 1 {
                incoming
            } else {
                B::float_expand(incoming, ops.state.into())
            }
        });
    }
}

pub(super) fn apply(values: &Tensor<2>) -> Option<Tensor<1>> {
    if !values.is_autodiff() || values.dtype() != DType::F32 || values.dims().contains(&0) {
        return None;
    }
    let device = values.device();
    #[cfg(feature = "cpu-fast")]
    if device == crate::Device::flex() {
        return typed::<burn::backend::Flex>(values);
    }
    #[cfg(feature = "cube-loss")]
    if crate::_cube::eager_cuda(&device.inner()) {
        return typed::<burn::backend::Cuda>(values);
    }
    None
}

fn typed<B: Reduction>(values: &Tensor<2>) -> Option<Tensor<1>>
where
    DispatchTensor: DispatchKindConversion<Autodiff<B>>,
{
    let dims = values.dims();
    let [rows, width] = dims;
    rows.checked_mul(width)?;
    let x = values.clone().try_into_primitive::<Autodiff<B>>().ok()?;
    let op = <Mean as Backward<B, 1>>::prepare::<NoCheckpointing>(Mean, [x.node()]);
    let scalar = B::mean(x.into_primitive(), dims);
    let result = match op.compute_bound().stateful() {
        OpsKind::Tracked(prep) => prep.finish(dims, scalar),
        OpsKind::UnTracked(prep) => prep.finish(scalar),
    };
    Some(Tensor::from_primitive::<Autodiff<B>>(result))
}
