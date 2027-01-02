//! Reuse one pass for plain ReLU, bias plus ReLU, and the adjoint.
//! The CUDA tensor primitive carries its rank in metadata. The same
//! operation applies to both projection matrices and spatial features.
use crate::_cube::Import;
use burn::backend::{Cuda, DType, TensorMetadata, ops::ActivationOps, tensor::FloatTensor};
use burn::tensor::Tensor;
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{calculate_cube_count_elemwise, prelude::*, std::tensor::layout::linear::LinearView};

type Floats = FloatTensor<Cuda>;

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn activation(
    input: LinearView<'_, f32>,
    operand: ComptimeOption<LinearView<'_, f32>>,
    out: &mut [f32],
    width: u32,
    #[comptime] backward: bool,
) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let x = input.read_checked(i);
        // Match Burn's comparison for NaN and negative zero. A mask
        // selects zero even if the inactive gradient is nonfinite.
        let result = #[comptime]
        match operand {
            ComptimeOption::None => {
                if x <= 0.0f32 {
                    0.0f32
                } else {
                    x
                }
            }
            ComptimeOption::Some(other) => {
                if comptime!(backward) {
                    if x <= 0.0f32 {
                        0.0f32
                    } else {
                        other.read_checked(i)
                    }
                } else {
                    let y = x + other.read_checked(i % width as usize);
                    if y <= 0.0f32 { 0.0f32 } else { y }
                }
            }
        };
        out[i] = result;
    }
}

fn activate<const BACKWARD: bool>(input: &Floats, operand: Option<&Floats>) -> Option<Floats> {
    let x = Cuda::eager(input.clone())?;
    let valid = |t: &CubeTensor| {
        t.dtype == DType::F32
            && !t.meta.is_tiled()
            && t.qparams.is_none()
            && t.handle.size() <= u64::from(u32::MAX)
    };
    let size = |t: &CubeTensor| {
        t.meta
            .shape()
            .as_slice()
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
    };
    let n = size(&x)?;
    let bytes = n.checked_mul(size_of::<f32>())?;
    if n == 0 || bytes > u32::MAX as usize || !valid(&x) {
        return None;
    }
    let (b, width) = match operand {
        Some(t) => {
            let b = Cuda::eager(t.clone())?;
            if x.device != b.device || !valid(&b) {
                return None;
            }
            let width = if BACKWARD {
                if b.meta.shape() != x.meta.shape() {
                    return None;
                }
                1
            } else {
                let &width = x.meta.shape().as_slice().last()?;
                if size(&b)? != width {
                    return None;
                }
                u32::try_from(width).ok()?
            };
            (Some(b.into_linear_view()), width)
        }
        None if !BACKWARD => (None, 1),
        None => return None,
    };
    let client = x.client.clone();
    let output = CubeTensor::new_contiguous(
        client.clone(),
        x.device.clone(),
        x.shape(),
        client.empty(bytes),
        DType::F32,
    );
    let dim = CubeDim::new(&client, n);
    activation::launch(
        &client,
        calculate_cube_count_elemwise(&client, n, dim),
        dim,
        x.into_linear_view(),
        b.into(),
        output.clone().into_buffer_arg(),
        width,
        BACKWARD,
    );
    Some(Cuda::import(output))
}

pub(super) fn with_bias(x: &Floats, bias: &Floats) -> Option<Floats> {
    activate::<false>(x, Some(bias))
}

pub(super) fn gradient(out: Floats, dy: Floats) -> Floats {
    activate::<true>(&out, Some(&dy)).unwrap_or_else(|| Cuda::relu_backward(out, dy))
}

#[derive(Debug)]
struct Relu;

impl Backward<Cuda, 1> for Relu {
    type State = Floats;
    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        if let [Some(parent)] = ops.parents {
            let dy = grads.consume::<Cuda>(&ops.node);
            grads.register::<Cuda>(parent.id, gradient(ops.state, dy));
        }
    }
}

fn apply<const D: usize>(input: &Tensor<D>) -> Option<Tensor<D>> {
    if !crate::_cube::eager_cuda(&input.device().inner()) {
        return None;
    }
    if !input.device().is_autodiff() {
        let x = input.clone().try_into_primitive::<Cuda>().ok()?;
        return Some(Tensor::from_primitive::<Cuda>(activate::<false>(&x, None)?));
    }
    let (x, parent) = input
        .clone()
        .try_into_primitive::<Autodiff<Cuda>>()
        .ok()?
        .into_parts();
    let y = activate::<false>(&x, None)?;
    let op = Relu
        .prepare::<NoCheckpointing>([parent])
        .compute_bound()
        .stateful();
    let output = match op {
        OpsKind::Tracked(op) => op.finish(y.clone(), y),
        OpsKind::UnTracked(op) => op.finish(y),
    };
    Some(Tensor::from_primitive::<Autodiff<Cuda>>(output))
}

pub(crate) fn relu<const D: usize>(input: Tensor<D>) -> Tensor<D> {
    apply(&input).unwrap_or_else(|| burn::tensor::activation::relu(input))
}

#[cfg(all(test, not(feature = "cpu")))]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::{Tensor, apply};
    use burn::tensor::{TensorData, activation};

    fn same(a: TensorData, b: TensorData) {
        assert_eq!(a.shape(), b.shape());
        for (&x, &y) in a
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(b.as_slice::<f32>().unwrap())
        {
            if y.is_nan() {
                assert!(x.is_nan());
            } else {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    #[test]
    fn forward_and_adjoint_match_burn_on_permuted_feature_maps() {
        if !crate::cuda_tests_enabled() {
            return;
        }
        let d = crate::Device::cuda(0);
        if !crate::_cube::eager_cuda(&d) {
            return;
        }
        let values = [
            -1.,
            -0.,
            0.,
            1.,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            3.,
            -7.,
        ];
        let slopes = [f32::NAN, f32::INFINITY, 4., -0., -3., 5., 9., 8., 0.125];
        let input = |values: &[f32], device: &crate::Device| {
            Tensor::<4>::from_data(TensorData::new(values.repeat(15), [3, 5, 3, 3]), device)
                .permute([0, 3, 1, 2])
        };
        let data = input(&values, &d);
        same(
            apply(&data).unwrap().into_data(),
            activation::relu(data).into_data(),
        );
        let d = d.autodiff();
        let x = input(&values, &d).require_grad();
        let dy = input(&slopes, &d);
        let y = apply(&x).unwrap();
        let reference = input(&values, &d).require_grad();
        let want = activation::relu(reference.clone());
        let grad = (y.clone() * dy.clone()).sum().backward();
        let expected = (want.clone() * dy).sum().backward();
        same(y.into_data(), want.into_data());
        same(
            x.grad(&grad).unwrap().into_data(),
            reference.grad(&expected).unwrap().into_data(),
        );
    }
}
