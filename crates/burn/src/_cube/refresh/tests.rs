use super::*;
use crate::{
    _cube::{Import, eager_cuda, raw},
    Device,
};
use burn::{
    backend::Cuda,
    tensor::{Int, Tensor as BurnTensor, TensorData},
};

#[cube(launch)]
#[allow(clippy::indexing_slicing)]
fn reject_write(dst: &mut [f32], #[comptime] cause: String) {
    push_validation_error(cause);
    if ABSOLUTE_POS < dst.len() {
        dst[ABSOLUTE_POS] = 0.;
    }
}

pub(crate) fn mark_stale(failed: &CubeTensor) {
    reject_write::launch(
        &failed.client,
        CubeCount::new_single(),
        CubeDim::new_1d(1),
        failed.clone().into_buffer_arg(),
        "deliberate refresh rejection".to_owned(),
    );
    assert!(failed.client.check([&failed.handle]).is_err());
}

#[test]
fn grouped_read_preserves_earlier_losses_and_requires_distinct_storage() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let scalar = |x: f32| raw(&BurnTensor::<1>::from_data([x], &d)).ok_or(Error::Output);
    let recorded = scalar(-0.25)?;
    let saved = recorded.copy();
    let mut write = Inputs::default();
    write.push(&recorded, scalar(3.5)?)?;
    write.upload(|| Ok(()))?;
    let losses = [saved, recorded.clone()];
    let read = |xs: &[CubeTensor]| finish_group(xs, std::iter::empty());
    assert_eq!(read(&losses)?, [-0.25, 3.5]);
    assert_eq!(read(&[recorded.clone(), recorded]), Err(Error::Output));
    assert_eq!(
        StreamId::allocate().executes(|| read(&losses)),
        Err(Error::Output)
    );
    Ok(())
}

#[test]
fn grouped_read_checks_the_prefix_and_independent_optimizer_writes() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let scalar = |x: f32| raw(&BurnTensor::<1>::from_data([x], &d)).ok_or(Error::Output);
    let next = scalar(2.)?;
    let seed = scalar(1.)?;
    let losses = [scalar(0.5)?, scalar(0.25)?];
    assert_eq!(
        finish_group(&[scalar(f32::NAN)?, scalar(3.)?], [&next].into_iter()),
        Err(Error::NonFiniteLoss)
    );
    mark_stale(&seed);
    assert!(matches!(
        finish_group(&losses, [&next, &seed].into_iter()),
        Err(Error::Cuda(_))
    ));
    assert_eq!(finish_group(&losses, [&next].into_iter())?, [0.5, 0.25]);
    let rejected = scalar(-1.)?;
    mark_stale(&rejected);
    assert_eq!(
        finish_group(&[rejected, scalar(3.)?], [&next].into_iter()),
        Err(Error::Output)
    );
    Ok(())
}

#[cfg(feature = "profile-rolling")]
#[test]
fn vector_report_rejects_a_failed_last_write_even_with_finite_losses() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let values = BurnTensor::<1>::from_data([3., -1.], &d);
    let ok = raw(&BurnTensor::<1>::ones([4], &d)).ok_or(Error::Output)?;
    let bad = ok.copy();
    let read = |n| finish_vector(&values, n, [&ok].into_iter());
    assert_eq!(read(0), Err(Error::Output));
    assert_eq!(read(1), Err(Error::Output));
    assert_eq!(read(2)?, [3., -1.]);
    mark_stale(&bad);
    assert!(matches!(
        finish_vector(&values, 2, [&ok, &bad].into_iter()),
        Err(Error::Cuda(_))
    ));
    let overflow = BurnTensor::<1>::from_data([0., f32::INFINITY], &d);
    assert_eq!(
        finish_vector(&overflow, 2, [&ok].into_iter()),
        Err(Error::NonFiniteLoss)
    );
    assert_eq!(read(2)?, [3., -1.]);
    Ok(())
}

#[test]
fn reject_aliases_between_groups_before_any_copy() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let base = BurnTensor::<2>::from_floats([[1., 2.], [3., 4.]], &d);
    let dst = raw(&base).ok_or(Error::Dimensions)?;
    let view = raw(&base.clone().transpose()).ok_or(Error::Dimensions)?;
    let source = raw(&BurnTensor::<2>::ones([2, 2], &d)).ok_or(Error::Dimensions)?;
    for duplicate in [true, false] {
        let mut work = Inputs::default();
        work.push(&dst, source.clone())?;
        let allocate = || raw(&BurnTensor::<2>::zeros([2, 2], &d)).ok_or(Error::Dimensions);
        for _ in 0..7 {
            work.push(&allocate()?, source.clone())?;
        }
        if duplicate {
            work.push(&view, source.clone())?;
        } else {
            work.push(&allocate()?, view.clone())?;
        }
        assert_eq!(work.upload(|| Ok(())), Err(Error::Dimensions));
    }
    assert_eq!(
        base.try_into_vec_as::<f32>().map_err(|_| Error::Output)?,
        [1., 2., 3., 4.]
    );
    Ok(())
}

#[test]
fn a_skipped_copy_cannot_reuse_previous_inputs() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let buffer = |value| raw(&BurnTensor::<1>::from_floats([value], &d)).ok_or(Error::Dimensions);
    let dst = buffer(17.)?;
    let failed = buffer(42.)?;
    mark_stale(&failed);
    // A valid loss must not mask a failed optimizer output. Nor may
    // that failure leave a DMA outstanding on the next update.
    let loss = BurnTensor::<1>::from_floats([1.25], &d);
    assert!(matches!(
        finish(&loss, [&dst, &failed].into_iter()),
        Err(Error::Cuda(_))
    ));
    // Conversely, a failed scalar write must not publish a stale loss
    // even when every optimizer output is available.
    let stale = BurnTensor::<1>::from_primitive::<Cuda>(Cuda::import(failed.clone()));
    assert_eq!(finish(&stale, std::iter::once(&dst)), Err(Error::Output));
    assert_eq!(finish(&loss, std::iter::once(&dst)), Ok(1.25));
    let mut bad = Inputs::default();
    bad.push(&dst, failed)?;
    // A healthy second group must not hide a failure in the first.
    for _ in 0..8 {
        bad.push(&buffer(4.)?, buffer(-3.)?)?;
    }
    assert!(matches!(
        bad.upload(|| Err(Error::Output)),
        Err(Error::Cuda(_))
    ));
    let mut retry = Inputs::default();
    retry.push(&dst, buffer(3.)?)?;
    let stream = StreamId::current();
    retry.upload(move || {
        if StreamId::current() != stream {
            return Err(Error::Dimensions);
        }
        Ok(())
    })?;
    let result = BurnTensor::<1>::from_primitive::<Cuda>(Cuda::import(dst));
    assert_eq!(
        result.try_into_scalar::<f32>().map_err(|_| Error::Output)?,
        3.
    );
    Ok(())
}

#[test]
fn copy_pitched_views_indices_and_several_groups() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let mut work = Inputs::default();
    let int_view = |x: BurnTensor<2, Int>| -> Result<CubeTensor, Error> {
        Cuda::indices(
            x.try_into_primitive::<Cuda>()
                .map_err(|_| Error::Dimensions)?,
        )
        .ok_or(Error::Dimensions)
    };
    let ints = [i32::MIN, -3, i32::MAX, 77, 15, -1];
    let source = BurnTensor::<2, Int>::from_data(TensorData::new(ints.to_vec(), [2, 3]), &d);
    let destination = BurnTensor::<2, Int>::from_data(TensorData::new(vec![0i32; 6], [3, 2]), &d);
    work.push(
        &int_view(destination.clone().transpose())?,
        int_view(source)?,
    )?;
    let mut outputs = Vec::new();
    for n in [1, 7, 19, 31, 32, 51, 223, 256, 1_009] {
        let data = (0..n * 3).map(|x| x as f32 - 5.).collect::<Vec<_>>();
        let src = BurnTensor::<2>::from_data(TensorData::new(data.clone(), [n, 3]), &d);
        let dst = BurnTensor::<2>::zeros([3, n], &d);
        work.push(
            &raw(&dst).ok_or(Error::Dimensions)?,
            raw(&src.transpose()).ok_or(Error::Dimensions)?,
        )?;
        outputs.push((dst, data));
    }
    work.upload(|| Ok(()))?;
    let actual = destination
        .transpose()
        .try_into_vec_as::<i32>()
        .map_err(|_| Error::Output)?;
    assert_eq!(actual, ints);
    for (y, expected) in outputs {
        assert_eq!(
            y.transpose()
                .try_into_vec_as::<f32>()
                .map_err(|_| Error::Output)?,
            expected
        );
    }
    Ok(())
}

#[test]
fn invalid_suffix_does_not_change_an_earlier_input() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let input = BurnTensor::<1>::from_data([-0.25f32, 3.5], &d);
    let dst = raw(&input).ok_or(Error::Dimensions)?;
    let mut work = Inputs::default();
    work.push(
        &dst,
        raw(&BurnTensor::<1>::zeros([2], &d)).ok_or(Error::Dimensions)?,
    )?;
    let wrong = raw(&BurnTensor::<2>::ones([2, 1], &d)).ok_or(Error::Dimensions)?;
    assert_eq!(work.push(&dst, wrong), Err(Error::Dimensions));
    drop(work);
    assert_eq!(
        input.try_into_vec_as::<f32>().map_err(|_| Error::Output)?,
        [-0.25, 3.5]
    );
    Ok(())
}

#[test]
fn packed_reports_reject_wrong_shapes_aliasing_and_non_finite_prefixes() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let row = |x: [f32; 2]| raw(&BurnTensor::<1>::from_data(x, &d)).ok_or(Error::Output);
    let first = row([1., -2.])?;
    let last = row([3., -4.])?;
    let rows = [first.clone(), last.clone()];
    let read = |xs: &[CubeTensor], n| finish_reports(xs, n, std::iter::empty());
    assert_eq!(read(&rows, 2)?, [1., -2., 3., -4.]);
    for n in [0, 1, 3, usize::MAX] {
        assert_eq!(read(&rows, n), Err(Error::Output));
    }
    assert_eq!(read(&[first.clone(), first], 2), Err(Error::Output));
    assert_eq!(
        read(&[row([1., f32::INFINITY])?, last], 2),
        Err(Error::NonFiniteLoss)
    );
    Ok(())
}
