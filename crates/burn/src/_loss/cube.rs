//! CUDA row objectives on eager Burn storage. Burn reduces the row values
//! and supplies the upstream gradient, including contributions from shared uses.
use super::rows::{Kind, Objective};
use crate::_cube::{Import, raw};
use burn::{
    backend::{BoolStore, Cuda, DType, tensor::FloatTensor},
    tensor::Tensor as BurnTensor,
};
use burn_autodiff::Autodiff;
use burn_cubecl::tensor::CubeTensor;
use cubecl::{calculate_cube_count_elemwise, prelude::*, std::tensor::layout::linear::LinearView};

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn weighted_slope(
    slope: LinearView<'_, f32>,
    grad: LinearView<'_, f32>,
    inverse: f32,
    out: &mut [f32],
) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        // Preserve the scalar rounding point, including non-unit adjoints.
        let weight = grad.read_checked(0usize) * inverse;
        out[i] = slope.read_checked(i) * weight;
    }
}

pub(super) fn weighted(
    slope: &FloatTensor<Cuda>,
    grad: &FloatTensor<Cuda>,
    count: usize,
) -> Option<FloatTensor<Cuda>> {
    if count <= 1 {
        return None;
    }
    let slope = Cuda::eager(slope.clone())?;
    let grad = Cuda::eager(grad.clone())?;
    let &[rows, width] = slope.meta.shape().as_slice() else {
        return None;
    };
    let n = rows.checked_mul(width)?;
    let bytes = n.checked_mul(size_of::<f32>())?;
    if (rows != count && n != count)
        || width == 0
        || bytes > u32::MAX as usize
        || grad.meta.shape().as_slice() != [1]
        || !matches!(slope.device, burn_cubecl::CubeDevice::Cuda(_))
        || slope.device != grad.device
        || slope.handle.service != grad.handle.service
        || [&slope, &grad].iter().any(|t| {
            t.dtype != DType::F32
                || t.qparams.is_some()
                || t.meta.is_tiled()
                || t.handle.size() > u64::from(u32::MAX)
        })
    {
        return None;
    }
    let client = slope.client.clone();
    let out = CubeTensor::new_contiguous(
        client.clone(),
        slope.device.clone(),
        [rows, width].into(),
        client.empty(bytes),
        DType::F32,
    );
    let dim = CubeDim::new(&client, n);
    weighted_slope::launch(
        &client,
        calculate_cube_count_elemwise(&client, n, dim),
        dim,
        slope.into_linear_view(),
        grad.into_linear_view(),
        super::mean::inverse_count(count) as f32,
        out.clone().into_buffer_arg(),
    );
    Some(Cuda::import(out))
}

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn squared(x: LinearView<'_, f32>, y: LinearView<'_, f32>, values: &mut [f32], slopes: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < slopes.len() {
        let d = x.read_checked(i) - y.read_checked(i);
        values[i] = d * d;
        slopes[i] = 2.0f32 * d;
    }
}

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn selected_huber(
    width: u32,
    x: LinearView<'_, f32>,
    indices: LinearView<'_, i32>,
    y: LinearView<'_, f32>,
    values: &mut [f32],
    slopes: &mut [f32],
) {
    let i = ABSOLUTE_POS;
    if i < slopes.len() {
        let row = i / width as usize;
        let col = (i % width as usize) as u32;
        let index = indices.read_checked(row) as u32;
        let mut slope = 0.0f32;
        if col == index {
            let error = x.read_checked(i) - y.read_checked(row);
            slope = f32::clamp(error, -1., 1.);
            values[row] = slope * (error - 0.5 * slope);
        } else if col == 0 && index >= width {
            // Validated on upload. Never return an uninitialized row.
            values[row] = f32::reinterpret(0x7fc0_0000u32);
        }
        slopes[i] = slope;
    }
}

#[cube]
fn blocked(masks: &Sequence<LinearView<'_, u8>>, i: usize) -> bool {
    if comptime!(masks.len() == 1) {
        masks.index(0usize).read_checked(i) != 0u8
    } else {
        false.runtime()
    }
}

/// One warp owns a row. Its lanes reuse the output buffer as scratch.
/// Each lane revisits only its own entries after the warp reductions.
#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn categorical(
    width: u32,
    logits: LinearView<'_, f32>,
    target: LinearView<'_, f32>,
    masks: Sequence<LinearView<'_, u8>>,
    values: &mut [f32],
    slopes: &mut [f32],
) {
    let row = ABSOLUTE_POS / 32;
    if row < values.len() {
        let start = row * width as usize;
        let end = start + width as usize;
        let first = start + UNIT_POS_PLANE as usize;
        let mut peak = (-f32::MAX).runtime();
        let mut valid = true;
        let mut i = first;
        while i < end {
            let x = logits.read_checked(i);
            valid = valid && x.abs() <= f32::MAX;
            if !blocked(&masks, i) {
                peak = f32::max(peak, x);
            }
            i += 32;
        }
        let high = plane_max(peak);
        let mut mass = 0.0f32;
        let mut total = 0.0f32;
        let mut expected = 0.0f32;
        i = first;
        while i < end {
            let label = target.read_checked(i);
            let z = logits.read_checked(i) - high;
            let masked = blocked(&masks, i);
            if label != 0. {
                valid = valid && !masked;
                expected += label * z;
            }
            let e = if masked { 0.0f32 } else { f32::exp(z) };
            slopes[i] = e;
            total += e;
            mass += label;
            i += 32;
        }
        let sum = plane_sum(total);
        let weight = plane_sum(mass);
        let dot = plane_sum(expected);
        let errors = plane_ballot(!valid);
        let ok = sum > 0. && errors.extract(0usize) == 0;
        if UNIT_POS_PLANE == 0 {
            values[row] = if ok {
                weight * f32::ln(sum) - dot
            } else {
                f32::reinterpret(0x7fc0_0000u32)
            };
        }
        i = first;
        while i < end {
            slopes[i] = if ok {
                slopes[i] * (weight / sum) - target.read_checked(i)
            } else {
                0.0f32
            };
            i += 32;
        }
    }
}

pub(super) fn evaluate(
    scores: &BurnTensor<2>,
    targets: &BurnTensor<2>,
    kind: Kind<'_>,
) -> Option<Objective<Cuda>> {
    type Tracked = Autodiff<Cuda>;
    let [rows, width] = scores.dims();
    let n = rows.checked_mul(width)?;
    if n > u32::MAX as usize / size_of::<f32>() || rows > u32::MAX as usize / 32 {
        return None;
    }
    let parent = scores.clone().try_into_primitive::<Tracked>().ok()?;
    let x = raw(&scores.clone().inner())?;
    let y = raw(&targets.clone().inner())?;
    if x.device != y.device {
        return None;
    }
    let client = x.client.clone();
    let empty = |columns| {
        CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            [rows, columns].into(),
            client.empty(rows * columns * size_of::<f32>()),
            DType::F32,
        )
    };
    let buffers = || (empty(1), empty(width));
    let compatible = |t: &CubeTensor| {
        t.device == x.device && !t.meta.is_tiled() && t.handle.size() <= u64::from(u32::MAX)
    };
    let (values, slopes) = match kind {
        Kind::Squared => {
            let (values, slopes) = (empty(width), empty(width));
            let dim = CubeDim::new(&client, n);
            squared::launch(
                &client,
                calculate_cube_count_elemwise(&client, n, dim),
                dim,
                x.into_linear_view(),
                y.into_linear_view(),
                values.clone().into_buffer_arg(),
                slopes.clone().into_buffer_arg(),
            );
            (values, slopes)
        }
        Kind::Huber(slots) => {
            let indices = Cuda::indices(slots.clone().inner().try_into_primitive::<Cuda>().ok()?)?;
            if indices.dtype != DType::I32 || !compatible(&indices) {
                return None;
            }
            let (values, slopes) = buffers();
            let dim = CubeDim::new(&client, n);
            selected_huber::launch(
                &client,
                calculate_cube_count_elemwise(&client, n, dim),
                dim,
                width as u32,
                x.into_linear_view(),
                indices.into_linear_view(),
                y.into_linear_view(),
                values.clone().into_buffer_arg(),
                slopes.clone().into_buffer_arg(),
            );
            (values, slopes)
        }
        Kind::Policy(mask) => {
            let mut masks = SequenceArg::new();
            if let Some(mask) = mask {
                let flags = Cuda::mask(mask.clone().inner().try_into_primitive::<Cuda>().ok()?)?;
                if !matches!(flags.dtype, DType::Bool(BoolStore::U8 | BoolStore::Native))
                    || !compatible(&flags)
                {
                    return None;
                }
                masks.push(flags.into_linear_view());
            }
            let (values, slopes) = buffers();
            let dim = CubeDim::new_1d(128);
            categorical::launch(
                &client,
                calculate_cube_count_elemwise(&client, 32 * rows, dim),
                dim,
                width as u32,
                x.into_linear_view(),
                y.into_linear_view(),
                masks,
                values.clone().into_buffer_arg(),
                slopes.clone().into_buffer_arg(),
            );
            (values, slopes)
        }
    };
    Some(Objective {
        input: parent,
        values: Cuda::import(values),
        slope: Cuda::import(slopes),
    })
}

#[cfg(all(test, not(feature = "cpu"), not(feature = "fusion")))]
mod tests {
    #![allow(clippy::unwrap_used)]
    use crate::{
        _cube::eager_cuda,
        _loss::{mean::Reduction, rows},
        Device,
    };
    use burn::{
        backend::{Cuda, DType, ops::FloatTensorOps, tensor::FloatTensor},
        tensor::{Int, Tensor},
    };

    fn primitive<const D: usize>(tensor: Tensor<D>) -> FloatTensor<Cuda> {
        tensor.try_into_primitive::<Cuda>().ok().unwrap()
    }

    #[test]
    fn weighted_slope_matches_two_burn_ops_on_views() {
        let d = Device::cuda(0);
        assert!(eager_cuda(&d));
        let slope =
            primitive(Tensor::<2>::from_data([[0.9f32, -0., 0.1], [0., -0.4, 1.]], &d).transpose());
        // At 0.9 and -2.3, both reassociations of the product change one bit.
        for g in [-2.3f32, 0.73, f32::INFINITY, f32::NAN] {
            let grad = primitive(Tensor::<1>::from_data([42., g, 77.], &d).narrow(0, 1, 1));
            let actual = Cuda::try_weighted(&slope, &grad, 3).unwrap();
            let expected = Cuda::float_mul(slope.clone(), Cuda::scale(grad, 3));
            let read = |x| {
                let t = Tensor::<2>::from_primitive::<Cuda>(x);
                assert_eq!(t.dims(), [3, 2]);
                t.try_into_vec_as::<f32>().unwrap()
            };
            for (a, b) in read(actual).into_iter().zip(read(expected)) {
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "{a} != {b}"
                );
            }
        }
    }

    #[test]
    fn weighted_slope_preserves_a_sliced_parent_across_streams() {
        use cubecl_environment::stream::StreamId;

        let d = Device::cuda(0);
        let producer = StreamId::allocate();
        let consumer = StreamId::allocate();
        let parent = producer.executes(|| {
            Tensor::<2>::from_data([[0., 0., 0., 0.], [1., 2., 3., 4.], [5., 6., 7., 8.]], &d) * 2.
        });
        let slope = producer.executes(|| primitive(parent.clone().slice([1..3, 1..3]).transpose()));
        let scalar = primitive(Tensor::<1>::ones([1], &d) * -2.);
        let actual = consumer.executes(|| Cuda::try_weighted(&slope, &scalar, 2).unwrap());
        let out = Tensor::<2>::from_primitive::<Cuda>(actual);
        assert_eq!(
            out.try_into_vec_as::<f32>().unwrap(),
            [-4., -12., -6., -14.]
        );
        assert_eq!(
            parent.try_into_vec_as::<f32>().unwrap(),
            [0., 0., 0., 0., 2., 4., 6., 8., 10., 12., 14., 16.]
        );
    }

    #[test]
    fn weighted_slope_requires_compatible_scalar_and_rows() {
        let d = Device::cuda(0);
        assert!(eager_cuda(&d));
        let slope = primitive(Tensor::<2>::ones([3, 2], &d));
        let scalar = primitive(Tensor::<1>::ones([1], &d));
        let row = primitive(Tensor::<2>::ones([1, 2], &d));
        let weights = primitive(Tensor::<1>::ones([3], &d));
        let half = primitive(Tensor::<1>::ones([1], &d).cast(DType::F16));
        assert!(Cuda::try_weighted(&row, &scalar, 1).is_none());
        assert!(Cuda::try_weighted(&slope, &scalar, 2).is_none());
        assert!(Cuda::try_weighted(&slope, &weights, 3).is_none());
        assert!(Cuda::try_weighted(&slope, &half, 3).is_none());
        #[cfg(feature = "cuda-fast")]
        if cudarc::driver::CudaContext::device_count().unwrap() > 1 {
            let other = primitive(Tensor::<1>::ones([1], &Device::cuda(1)));
            assert!(Cuda::try_weighted(&slope, &other, 3).is_none());
        }
    }

    #[test]
    fn weighted_slope_respects_mean_and_independent_row_adjoints() {
        let d = Device::cuda(0).autodiff();
        let taken = Tensor::<2, Int>::from_data([[0i32], [1], [0]], &d);
        let y = Tensor::<2>::zeros([3, 1], &d);
        for mean in [true, false] {
            let x = Tensor::<2>::from_data([[0.9f32, 2.], [3., -0.4], [2., 9.]], &d).require_grad();
            let (cost, [a, b, c]) = if mean {
                let g = -2.3f32;
                let loss = rows::mean_huber(&x, &taken, &y).unwrap();
                assert_eq!(loss.dims(), [1]);
                (loss * g, [g * (1. / 3.); 3])
            } else {
                let loss = rows::evaluate::<2>(&x, &y, rows::Kind::Huber(&taken)).unwrap();
                assert_eq!(loss.dims(), [3, 1]);
                let weights = Tensor::<2>::from_data([[0.25f32], [-0.5], [2.]], &d);
                ((loss * weights).sum(), [0.25, -0.5, 2.])
            };
            let dx = x
                .grad(&cost.backward())
                .unwrap()
                .try_into_vec_as::<f32>()
                .unwrap();
            assert_eq!(dx, [0.9 * a, 0., 0., -0.4 * b, c, 0.]);
        }
    }
}
