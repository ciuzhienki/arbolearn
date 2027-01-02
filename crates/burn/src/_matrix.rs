//! Common row-major projections, outer products, and transposed gradients.

use burn::backend::{Flex, tensor::FloatTensor};

#[cfg(feature = "mlp-plan")]
pub(crate) mod fit;

// Flex 0.22 clones the strides even when `to_contiguous` only returns the same storage. Move an owned tensor through if the whole buffer is already packed. A contiguous slice can still have an offset or a longer backing allocation.
#[inline]
pub(crate) fn packed_f32(x: FloatTensor<Flex>) -> FloatTensor<Flex> {
    if x.as_slice::<f32>()
        .is_some_and(|v| std::mem::size_of_val(v) == x.bytes().len())
    {
        x
    } else {
        x.to_contiguous()
    }
}

// The two gradient operations use the same checked matrices, with one transposed operand.
#[inline]
pub(crate) fn product<const LEFT: bool, const RIGHT: bool, const ADD: bool>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    assert_eq!(m.checked_mul(k), Some(a.len()));
    assert_eq!(k.checked_mul(n), Some(b.len()));
    assert_eq!(m.checked_mul(n), Some(c.len()));
    // SAFETY: The three matrices occupy entire contiguous slices with the checked nonzero shapes above. Positive row strides keep every access inside its slice. Rust's exclusive borrow of c precludes overlap. Parallel workers own disjoint output chunks.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            n as isize,
            ADD,
            a.as_ptr(),
            if LEFT { m as isize } else { 1 },
            if LEFT { 1 } else { k as isize },
            b.as_ptr(),
            if RIGHT { k as isize } else { 1 },
            if RIGHT { 1 } else { n as isize },
            if ADD { 1. } else { 0. },
            1.,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tensor;

    fn source() -> Tensor<2> {
        Tensor::from_data([[1.0_f32, 2.], [3., 4.], [5., 6.]], &crate::Device::flex())
    }

    #[test]
    fn packed_storage_is_reused_until_a_real_alias_requires_copy_on_write() {
        let raw = source().try_into_primitive::<Flex>().unwrap();
        let data = raw.bytes().as_ptr();
        let mut packed = packed_f32(raw);
        assert_eq!(packed.storage_mut::<f32>().as_ptr().cast::<u8>(), data);
        let saved = packed.clone();
        let mut next = packed_f32(packed);
        next.storage_mut::<f32>().fill(-1.);
        assert_eq!(saved.storage::<f32>(), [1., 2., 3., 4., 5., 6.]);
        assert_eq!(next.storage::<f32>(), [-1.; 6]);
    }

    #[test]
    fn packed_views_expose_only_logical_values_in_row_order() {
        for start in 0..=1 {
            let x = source().slice([start..start + 2, 0..2]);
            let raw = x.try_into_primitive::<Flex>().unwrap();
            let packed = packed_f32(raw);
            let offset = 2. * start as f32;
            assert_eq!(
                packed.storage::<f32>(),
                [1., 2., 3., 4.].map(|x| x + offset)
            );
        }
        let raw = source().transpose().try_into_primitive::<Flex>().unwrap();
        assert_eq!(packed_f32(raw).storage::<f32>(), [1., 3., 5., 2., 4., 6.]);
    }
}
