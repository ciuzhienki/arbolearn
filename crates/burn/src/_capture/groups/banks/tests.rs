use super::*;
use crate::{_cube::eager_cuda, Device, Dqn, DqnConfig, Mlp};

fn overwrite(dst: &[CubeTensor], src: Vec<CubeTensor>) -> Result<(), Error> {
    assert_eq!(dst.len(), src.len());
    let mut work = Inputs::default();
    for (dst, src) in dst.iter().zip(src) {
        work.push(dst, src)?;
    }
    work.upload(|| Ok(()))
}

#[test]
fn padded_initial_views_become_disjoint_packed_banks_in_optimizer_order() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let mut initial = Mlp::new(5, 7, 3, &d, 91)?.export()?;
    for (i, x) in initial.data.iter_mut().enumerate() {
        *x = (i + 1) as f64 / 128.;
    }
    let learner = Dqn::new(Mlp::from_weights(&initial, &d)?, &d, DqnConfig::default())?;
    let online = private(learner.model(), true)?;
    let target = private(learner.target(), false)?;
    // All four IDs in each private model are distinct from the other
    // models' IDs, despite the two input roles sharing a backing store.
    crate::_network::check_parameters(&(learner.model().clone(), online.clone(), target.clone()))?;
    let slots = parameters(&online)?;
    let bootstrap = frozen(&target)?;
    let [a, b, c, e] = slots.as_slice() else {
        return Err(Error::Dimensions);
    };
    assert_eq!(a.shape().as_slice(), [5, 7]);
    assert_eq!(b.shape().as_slice(), [7]);
    assert_eq!(c.shape().as_slice(), [7, 3]);
    assert_eq!(e.shape().as_slice(), [3]);
    assert!(
        slots.iter().chain(&bootstrap).all(|x| x.is_contiguous()
            && x.handle.size_in_used() == (x.shape().num_elements() * 4) as u64)
    );
    let init = copies(&slots)?;
    let zeros = zeros_like(&slots)?;
    disjoint(&[&slots, &bootstrap, &init, &zeros])?;
    let source = gather(learner.model(), true)?;
    check(&[&source, &slots, &bootstrap, &init, &zeros], true)?;
    assert_eq!(online.export()?, initial);
    assert_eq!(target.export()?, initial);

    overwrite(&slots, zeros)?;
    assert!(online.export()?.data.iter().all(|&x| x == 0.));
    assert_eq!(target.export()?, initial);
    assert_eq!(learner.model().export()?, initial);
    assert_eq!(learner.target().export()?, initial);
    overwrite(&slots, init)?;
    assert_eq!(online.export()?, initial);
    assert_eq!(learner.updates(), 0);
    Ok(())
}

#[test]
fn reject_wrong_role_storage_id_view_and_stream_before_any_copy() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let x = Tensor::<1>::from_floats([1., 2., 3., 4.], &d).autodiff();
    let p = Param::from_tensor(x.clone());
    let q = Param::from_tensor(x);
    assert!(matches!(
        parameters(&(p.clone(), q)),
        Err(Error::Dimensions)
    ));
    let mut other = Param::from_tensor(Tensor::<1>::ones([4], &d).autodiff());
    other.id = p.id;
    assert!(matches!(
        parameters(&(p.clone(), other)),
        Err(Error::DuplicateParameter)
    ));
    assert!(matches!(frozen(&p), Err(Error::NoGradient)));
    assert!(matches!(parameters(&p.valid()), Err(Error::NoGradient)));
    let valid = parameters(&p)?;
    let alias = frozen(&p.valid())?;
    assert_eq!(disjoint(&[&valid, &alias]), Err(Error::Dimensions));
    assert_eq!(
        StreamId::allocate().executes(|| disjoint(&[&valid])),
        Err(Error::Dimensions)
    );

    let transposed = Param::from_tensor(Tensor::<2>::ones([3, 2], &d).transpose().autodiff());
    assert!(matches!(parameters(&transposed), Err(Error::Dimensions)));
    let source = valid.first().ok_or(Error::Dimensions)?;
    let mut offset = source.clone();
    offset.handle = offset.handle.offset_start(1);
    assert!(matches!(copies(&[offset]), Err(Error::Dimensions)));
    let mut non_float = source.clone();
    non_float.dtype = DType::I32;
    assert!(matches!(copies(&[non_float]), Err(Error::Dimensions)));
    assert_eq!(
        p.val()
            .inner()
            .try_into_vec_as::<f32>()
            .map_err(|_| Error::Output)?,
        [1., 2., 3., 4.]
    );
    Ok(())
}
