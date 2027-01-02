//! Bias handling for eager F32 projections.
use crate::_cube::Import;
use burn::backend::{
    Cuda, DType, TensorMetadata,
    ops::{ActivationOps, FloatTensorOps, ModuleOps},
    tensor::FloatTensor,
};
type Matrix = FloatTensor<Cuda>;

pub(super) fn bias_gradient(dy: Matrix) -> Matrix {
    // The sum of one row is that row. A shared bias can accumulate in
    // place, so keep expanded, tiled and cross-stream views on Burn's
    // reduction path. Avoid keeping a larger parent allocation alive.
    if let &[1, width] = dy.shape().as_slice()
        && let Some(raw) = Cuda::eager(dy.clone())
        && raw.handle.stream == cubecl_environment::stream::StreamId::current()
        && raw.dtype == DType::F32
        && !raw.meta.is_tiled()
        && raw.is_contiguous()
        && let Some(bytes) = width.checked_mul(size_of::<f32>())
        && u64::try_from(bytes).ok() == Some(raw.handle.size_in_used())
    {
        return Cuda::float_reshape(dy, [width].into());
    }
    Cuda::linear_bias_backward(dy)
}

pub(super) fn affine<const RELU: bool>(x: Matrix, w: Matrix, bias: Matrix) -> Matrix {
    #[cfg(feature = "cube-lt")]
    if let Some(result) = crate::_cube::blas::try_affine(&x, &w, &bias, RELU) {
        return result;
    }
    #[cfg(not(feature = "cube-blas"))]
    let product = Cuda::float_matmul(x, w);
    #[cfg(feature = "cube-blas")]
    let product = crate::_cube::blas::matmul(x, w);
    if RELU && let Some(result) = super::super::rectifier::with_bias(&product, &bias) {
        return result;
    }
    let width = bias.shape().num_elements();
    let b = Cuda::float_reshape(bias, [1, width].into());
    let y = Cuda::float_add(product, b);
    if RELU { Cuda::relu(y) } else { y }
}
