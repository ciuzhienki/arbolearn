use super::*;

fn bits(xs: &[f32]) -> Vec<u32> {
    xs.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn same_address_both_layouts_and_shape_changes() -> Result<(), Error> {
    let c = config();
    let weights = (0..c.parameters()?)
        .map(|i| ((37 * i % 103) as f32 - 51.) / 1024.)
        .collect::<Vec<_>>();
    for load in [
        CudaResidual::from_weights,
        CudaResidual::from_weights_winograd,
    ] {
        let mut model = load(c, &weights, 0)?;
        assert!(matches!(Fixed::new(&model, 0), Err(Error::Dimensions)));
        assert!(matches!(
            Fixed::new(&model, usize::MAX),
            Err(Error::Dimensions)
        ));
        for n in [1, 32, 1] {
            {
                let mut fixed = Fixed::new(&model, n)?;
                let input = |j| {
                    (0..n * 128)
                        .map(|i| ((7 * i + j) % 17) as f32 / 16.)
                        .collect::<Vec<_>>()
                };
                let first = input(1);
                assert!(fixed.capture().is_err());
                assert!(fixed.predict(&first, true).is_err());
                let expected = model.predict(&first)?;
                assert_eq!(bits(&fixed.predict(&first, false)?), bits(&expected));
                fixed.capture()?;
                fixed.capture()?;
                for j in [2, 5, 8, 0, 1] {
                    let data = input(j);
                    let reference = bits(&model.predict(&data)?);
                    assert_eq!(bits(&fixed.predict(&data, j % 2 == 0)?), reference);
                    assert_eq!(bits(&fixed.predict(&data, j % 2 != 0)?), reference);
                }
                for bad in [
                    vec![],
                    vec![0.; first.len() - 1],
                    vec![0.; first.len() + 1],
                    vec![f32::INFINITY; first.len()],
                    vec![f32::NAN; first.len()],
                ] {
                    assert_eq!(fixed.predict(&bad, true), Err(Error::Observation));
                }
                let busy = model.cache.borrow_mut();
                assert_eq!(
                    fixed.predict(&first, true),
                    Err(Error::Cuda("concurrent inference"))
                );
                drop(busy);
                assert_eq!(bits(&fixed.predict(&first, true)?), bits(&expected));
            }
            model.clear_cache();
            assert!(model.cache.borrow().storage.is_none());
        }
    }
    Ok(())
}

#[test]
fn interrupted_upload_releases_or_quarantines_every_owner() -> Result<(), Error> {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        rc::Rc,
    };
    let model = super::super::tiny_model()?;
    let input = [0.5];
    let owners = Rc::strong_count(&model.weights);
    for unwind in [false, true] {
        let mut fixed = Fixed::new(&model, 1)?;
        let expected = model.predict(&input)?;
        fixed.predict(&input, false)?;
        fixed.capture()?;
        assert_eq!(fixed.predict(&[f32::MAX], true), Err(Error::Output));
        assert_eq!(fixed.predict(&input, true)?, expected);
        let result = catch_unwind(AssertUnwindSafe(|| {
            fixed
                .guarded(|b, m| {
                    m.stream
                        .memcpy_htod(&b.input, &mut b.buffers.features)
                        .map_err(|_| Error::Cuda("test upload"))?;
                    b.graph
                        .as_ref()
                        .ok_or(Error::Dimensions)?
                        .launch()
                        .map_err(|_| Error::Cuda("test launch"))?;
                    if unwind {
                        std::panic::resume_unwind(Box::new("interrupted"));
                    }
                    Err(Error::Cuda("interrupted"))
                })
                .map(|_| ())
        }));
        match result {
            Ok(err) => {
                assert!(!unwind);
                assert_eq!(err, Err(Error::Cuda("interrupted")));
            }
            Err(reason) => {
                assert!(unwind);
                assert_eq!(reason.downcast_ref::<&str>(), Some(&"interrupted"));
            }
        }
        assert_eq!(
            fixed.predict(&input, true),
            Err(Error::Cuda("disabled host batch"))
        );
        assert_eq!(Rc::strong_count(&model.weights), owners);
        assert_eq!(model.predict(&input)?, expected);
    }
    Ok(())
}
