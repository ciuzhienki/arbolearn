#![allow(clippy::unwrap_used)]
use super::{Group, Packed};
use crate::{_cube::eager_cuda, Device, Error};
use burn::{
    module::Param,
    optim::GradientsParams,
    tensor::{Tensor, TensorData},
};

#[test]
fn packed_flags_cover_all_groups_and_preserve_the_original_scalars() {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return;
    }
    let limit = super::super::LIMIT;
    let good = Tensor::<1>::from_data([limit.next_down()], &d);
    // Only a thread outside the first cube sees the bad gradient.
    let mut bad = vec![0.0f32; 4096];
    bad.push(-limit);
    let bad = Tensor::<1>::from_data(TensorData::new(bad, [4097]), &d);
    let mut packed = Packed::new(7);
    let saved = Tensor::<1>::from_data([-0.0f32, -2.25, f32::INFINITY], &d);
    for (slot, failure) in [None, None, None, Some(0), Some(7), Some(8), Some(10)]
        .into_iter()
        .enumerate()
    {
        let loss = saved.clone().narrow(0, slot % 3, 1);
        let mut group = Group::new(&loss).unwrap();
        for i in 0..11 {
            assert!(group.push(if Some(i) == failure { &bad } else { &good }));
        }
        assert!(packed.push(&group));
    }
    let values = packed.finish().unwrap().try_into_vec_as::<f32>().unwrap();
    let original = saved.try_into_vec_as::<f32>().unwrap();
    assert_eq!(original, [-0., -2.25, f32::INFINITY]);
    let (valid, invalid) = values.split_at(3);
    assert_eq!(valid, original);
    assert_eq!(valid.first().unwrap().to_bits(), (-0.0f32).to_bits());
    assert_eq!(invalid.len(), 4);
    assert!(invalid.iter().all(|x| x.is_nan()));
}

#[test]
fn a_step_without_gradients_keeps_the_packed_prefix_and_scalar_suffix() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let model = Param::from_tensor(Tensor::<1>::zeros([1], &d));
    let mut good = GradientsParams::new();
    good.register(model.id, Tensor::<1>::from_data([1.0f32], &d));
    let empty = GradientsParams::new();
    let mut losses = super::super::Losses::new(4);
    for (i, grads) in [&good, &good, &empty, &good].into_iter().enumerate() {
        let loss = Tensor::from_data([i as f32 + 0.25], &d);
        let check = super::super::inspect(&model, grads, &loss)?;
        losses.push(loss, check)?;
    }
    let chunks = losses.into_tensors();
    assert_eq!(
        chunks.iter().map(Tensor::dims).collect::<Vec<_>>(),
        [[2], [1], [1]]
    );
    let actual = Tensor::cat(chunks, 0).try_into_vec_as::<f32>().unwrap();
    assert_eq!(actual, [0.25, 1.25, 2.25, 3.25]);
    Ok(())
}

#[cfg(feature = "cuda-graph")]
#[test]
fn replay_clears_the_previous_failure_before_writing_again() -> Result<(), Error> {
    use super::raw;
    use cubecl::ir::{ElemType, FloatKind};

    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let gradient = Tensor::<1>::zeros([1], &d);
    let dst = raw(&gradient).unwrap();
    let loss = Tensor::<1>::from_data([0.75f32], &d);
    let mut graph = crate::_capture::Recording::new(&d, || {
        let mut group = Group::new(&loss).unwrap();
        assert!(group.push(&gradient));
        let mut packed = Packed::new(2);
        assert!(packed.push(&group));
        assert!(packed.push(&group));
        packed.finish().ok_or(Error::Output)
    })?;
    let original = raw(&loss).unwrap();
    for (value, scalar) in [
        (f32::NAN, 2.5f32),
        (0., 0.75),
        (1., 2.25),
        (f32::INFINITY, 3.5),
        (1., -0.0),
    ] {
        let updated = Tensor::<1>::from_data([scalar], &d);
        cubecl::std::tensor::copy_into(
            &original.client,
            raw(&updated).unwrap().binding(),
            original.clone().binding(),
            ElemType::Float(FloatKind::F32),
        );
        let src = Tensor::<1>::from_data([value], &d);
        cubecl::std::tensor::copy_into(
            &dst.client,
            raw(&src).unwrap().binding(),
            dst.clone().binding(),
            ElemType::Float(FloatKind::F32),
        );
        // SAFETY: All inputs stay private on this stream. Each read waits
        // for the previous replay before the next gradient is copied in.
        let values = unsafe {
            graph.read(|out| {
                out.clone()
                    .try_into_vec_as::<f32>()
                    .map_err(|_| Error::Output)
            })
        }?;
        assert_eq!(values.len(), 2);
        if value.is_finite() {
            assert!(values.iter().all(|x| x.to_bits() == scalar.to_bits()));
        } else {
            assert!(values.iter().all(|v| v.is_nan()));
        }
    }
    Ok(())
}

#[test]
fn packed_checks_read_foreign_streams_and_reject_a_different_writer() {
    use cubecl_environment::stream::StreamId;
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return;
    }
    let producer = StreamId::allocate();
    let writer = StreamId::allocate();
    let mut packed = Packed::new(3);
    for (i, scale) in [1.0f32, f32::INFINITY, -2.].into_iter().enumerate() {
        let loss = producer.executes(|| Tensor::<1>::ones([1], &d) * (i as f32 + 0.5));
        let g = producer.executes(|| Tensor::<1>::ones([257], &d) * scale);
        let mut group = Group::new(&loss).unwrap();
        assert!(group.push(&g));
        if i > 0 {
            assert!(!producer.executes(|| packed.push(&group)));
        }
        assert!(writer.executes(|| packed.push(&group)));
    }
    let actual = writer
        .executes(|| packed.finish().unwrap().try_into_vec_as::<f32>())
        .unwrap();
    assert!(matches!(&actual[..], [0.5, x, 2.5] if x.is_nan()));
}
