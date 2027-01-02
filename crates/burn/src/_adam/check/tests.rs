use super::*;
use crate::default_device;

#[derive(Module, Debug)]
struct Branches {
    used: Param<Tensor<1>>,
    unused: Param<Tensor<1>>,
    frozen: Param<Tensor<1>>,
}

#[test]
fn the_single_pass_and_burn_extract_the_same_parameter_gradients() -> Result<(), Error> {
    let device = default_device().autodiff();
    let weight = || Param::from_tensor(Tensor::<1>::from_floats([1., -1.], &device));
    let model = Branches {
        used: weight(),
        unused: weight(),
        frozen: weight().set_require_grad(false),
    };
    let loss = || {
        let active = model.used.val();
        (active.clone() * active + model.frozen.val()).sum()
    };
    let expected = GradientsParams::from_grads(loss().backward(), &model);
    let (value, actual, mixed) = backward(&model, loss())?;
    assert!(!mixed);
    assert_eq!(
        value.try_into_scalar::<f32>().map_err(|_| Error::Output)?,
        2.
    );
    assert_eq!(expected.len(), 1);
    assert_eq!(actual.len(), 1);
    for p in [&model.used, &model.unused, &model.frozen] {
        let get = |grads: &GradientsParams| {
            grads
                .get::<1>(p.id)
                .map(|g| g.try_into_vec_as::<f32>().map_err(|_| Error::Output))
                .transpose()
        };
        assert_eq!(get(&actual)?, get(&expected)?);
    }
    Ok(())
}

#[cfg(feature = "cpu-fast")]
#[test]
fn inspect_only_the_logical_elements_of_a_gradient_view() {
    use crate::Device;
    let device = Device::flex();
    let loss = Tensor::from_data([0f32], &device);
    let check = |g: Tensor<2>| {
        let mut validity = Check::new(&loss);
        validity.add(&g);
        validity.validated().map(|_| ())
    };
    let just = LIMIT.next_down();
    let all = Tensor::<2>::from_data(
        [
            [f32::NAN, LIMIT],
            [just, -just],
            [1., 2.],
            [-LIMIT, f32::INFINITY],
        ],
        &device,
    );
    // A nonzero offset and an oversized backing allocation. Its invalid
    // prefix and suffix are outside both views.
    let finite = all.clone().slice([1..3, 0..2]);
    assert_eq!(check(finite.clone()), Ok(()));
    assert_eq!(check(finite.transpose()), Ok(()));
    for bad in [all.clone().slice([0..3, 0..2]), all.slice([1..4, 0..2])] {
        assert_eq!(check(bad.clone()), Err(Error::NonFiniteLoss));
        assert_eq!(check(bad.transpose()), Err(Error::NonFiniteLoss));
    }
    for x in [LIMIT, -LIMIT, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            check(Tensor::from_data([[x]], &device)),
            Err(Error::NonFiniteLoss)
        );
    }
}
