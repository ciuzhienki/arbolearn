#![allow(clippy::unwrap_used)]
use super::try_same;
use crate::{_cube::Import, Device};
use burn::{
    backend::Cuda,
    tensor::{Tensor, TensorData, module::conv2d, ops::ConvOptions},
};
use burn_cubecl::tensor::CubeTensor;

fn device() -> Option<Device> {
    if !crate::cuda_tests_enabled() {
        return None;
    }
    let d = Device::cuda(0);
    assert!(crate::_cube::eager_cuda(&d));
    Some(d)
}

fn raw<const D: usize>(t: &Tensor<D>) -> CubeTensor {
    Cuda::eager(t.clone().try_into_primitive::<Cuda>().ok().unwrap()).unwrap()
}

// Small multiples of 1/8 keep every product and partial sum exact in f32.
fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((7 * i + i / 11 + seed) % 17) as f32 * 0.125 - 1.)
        .collect()
}

fn native(x: Tensor<4>, w: Tensor<4>) -> Tensor<4> {
    conv2d(x, w, None, ConvOptions::new([1, 1], [1, 2], [1, 1], 1))
}

fn offset(d: &Device, pitch: usize, shape: [usize; 4], seed: usize) -> Tensor<4> {
    let n = shape.iter().product::<usize>();
    let mut data = vec![f32::NAN; 2 * pitch + n];
    data.get_mut(pitch..pitch + n)
        .unwrap()
        .copy_from_slice(&values(n, seed));
    let source = Tensor::<1>::from_data(TensorData::new(data, [2 * pitch + n]), d);
    let view = source.clone().narrow(0, pitch, n).reshape(shape);
    let full = raw(&source).handle;
    let part = raw(&view).handle;
    assert_eq!(part.memory.binding().id(), full.memory.binding().id());
    assert_eq!(
        part.offset_start.unwrap_or(0),
        full.offset_start.unwrap_or(0) + (pitch * 4) as u64
    );
    view
}

#[test]
fn channels_last_input_and_packed_filter_respect_both_offsets() {
    let Some(d) = device() else { return };
    let sample = raw(&Tensor::<1>::zeros([1], &d));
    let pitch = (sample.client.properties().memory.alignment as usize).max(4) / 4;
    let x = offset(&d, pitch, [2, 5, 7, 3], 3).permute([0, 3, 1, 2]);
    let w = offset(&d, 2 * pitch, [4, 3, 3, 5], 6);
    assert!(raw(&w).is_contiguous());
    let y = try_same(&x, &w).unwrap();
    assert_eq!(y.dims(), [2, 4, 5, 7]);
    assert_eq!(y.into_data(), native(x, w).into_data());
}

#[test]
fn padded_filter_matches_burn_for_every_set_of_tracked_parents() {
    let Some(d) = device() else { return };
    let upload =
        |shape: [usize; 4], seed| TensorData::new(values(shape.iter().product(), seed), shape);
    let filter = upload([4, 3, 3, 5], 2);
    assert!(!raw(&Tensor::<4>::from_data(filter.clone(), &d)).is_contiguous());
    for (input, weight) in [(true, false), (false, true), (true, true)] {
        let run = |specialized| {
            let d = d.clone().autodiff();
            let x = Tensor::<4>::from_data(upload([2, 3, 5, 7], 1), &d);
            let w = Tensor::<4>::from_data(filter.clone(), &d);
            let x = if input { x.require_grad() } else { x };
            let w = if weight { w.require_grad() } else { w };
            let y = if specialized {
                try_same(&x, &w).unwrap()
            } else {
                native(x.clone(), w.clone())
            };
            // A nonuniform upstream gradient also exercises the channel stride.
            let dy = Tensor::<4>::from_data(upload([2, 5, 7, 4], 8), &d);
            let grads = (y.clone().permute([0, 2, 3, 1]) * dy).sum().backward();
            (
                y.into_data(),
                x.grad(&grads).map(Tensor::into_data),
                w.grad(&grads).map(Tensor::into_data),
            )
        };
        let actual = run(true);
        assert_eq!(actual.1.is_some(), input);
        assert_eq!(actual.2.is_some(), weight);
        assert_eq!(actual, run(false));
    }
}

#[test]
fn pointwise_preserves_low_mantissa_bits() {
    let Some(d) = device() else { return };
    let value = 1. + f32::EPSILON;
    let x = Tensor::<4>::full([1, 8, 4, 4], value, &d);
    let w = Tensor::<4>::ones([8, 8, 1, 1], &d);
    let y = try_same(&x, &w).unwrap();
    assert_eq!(
        y.into_data(),
        TensorData::new(vec![8. * value; 128], [1, 8, 4, 4])
    );
}

#[test]
fn rejects_even_axes_mismatched_channels_and_transposed_filter() {
    let Some(d) = device() else { return };
    let x = Tensor::<4>::zeros([2, 3, 5, 7], &d);
    for shape in [[4, 3, 2, 5], [4, 3, 3, 4], [4, 2, 3, 5]] {
        assert!(try_same(&x, &Tensor::zeros(shape, &d)).is_none());
    }
    let w = Tensor::<4>::zeros([4, 3, 5, 3], &d).permute([0, 1, 3, 2]);
    assert!(try_same(&x, &w).is_none());
}

#[cfg(feature = "cuda-graph")]
#[test]
fn a_recording_keeps_its_own_filters_between_stream_changes() -> Result<(), crate::Error> {
    use cubecl_environment::stream::StreamId;
    let Some(d) = device() else { return Ok(()) };
    let x = Tensor::from_data(TensorData::new(values(2 * 3 * 5 * 7, 1), [2, 3, 5, 7]), &d);
    let w = Tensor::from_data(TensorData::new(values(3 * 3 * 3 * 5, 3), [3, 3, 3, 5]), &d);
    let expected = native(native(x.clone(), w.clone()), w.clone()).into_data();
    let mut graph = crate::_capture::Recording::new(&d, || {
        let y = try_same(&x, &w).ok_or(crate::Error::Dimensions)?;
        try_same(&y, &w).ok_or(crate::Error::Dimensions)
    })?;
    let other = StreamId::allocate();
    for n in 1..=5 {
        let temporary = other.executes(|| {
            let a = Tensor::<4>::full([2, 3, 5, 7], n as f32, &d);
            let b = Tensor::<4>::ones([3, 3, 3, 5], &d);
            try_same(&a, &b).unwrap()
        });
        // SAFETY: x and w stay private to this graph. Each download
        // completes on the recording stream before the next replay.
        let out = unsafe { graph.read(|v| Ok(v.clone().into_data())) }?;
        assert_eq!(out, expected);
        assert_eq!(temporary.max().into_scalar::<f32>(), (45 * n) as f32);
    }
    Ok(())
}
