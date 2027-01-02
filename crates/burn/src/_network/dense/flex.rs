//! Add the bias and optional activation to a fresh Flex product in place.
use crate::_matrix::packed_f32;
use burn::backend::{Flex, ops::FloatTensorOps, tensor::FloatTensor};

type Matrix = FloatTensor<Flex>;

pub(super) fn affine<const RELU: bool>(x: Matrix, w: Matrix, bias: Matrix) -> Matrix {
    let mut product = packed_f32(Flex::float_matmul(x, w));
    let bias = packed_f32(bias);
    crate::_network::activation::bias::<RELU>(product.storage_mut::<f32>(), bias.storage::<f32>());
    product
}
