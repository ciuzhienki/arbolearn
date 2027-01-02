use super::*;
use crate::{Error, TraceColumns};

fn bits(values: Vec<f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

fn check(batch: TraceBatch) -> Result<(), Error> {
    assert!(!batch.reversed);
    let mut reversed =
        TraceBatch::from_planes(batch.lanes, batch.len, batch.stride, batch.data.clone());
    reversed.flip_time();
    let mut expected = vec![0.; batch.len];
    for candidate in [&batch, &reversed] {
        candidate.write_into(0., 1., &mut expected)?;
        assert!(candidate.uniform.get().is_none());
    }
    for (gamma, lambda) in [
        (1., 1.),
        (0.97, 0.85),
        (0., 1.),
        (1., 0.),
        (1., 0.5f64.next_down()),
        (1., 0.5),
        (1., 0.5f64.next_up()),
        (f64::from_bits(1), 0.125),
        (1., 1.),
    ] {
        // Use the unplanned forward sweep as the oracle for both
        // physical orders, even when both snapshots cache a plan.
        let reference = if batch.only_edges() {
            if gamma == 0. || lambda == 0. {
                batch.copy_rewards(&mut expected);
                Ok(())
            } else {
                batch.write_edges(gamma, lambda, &mut expected)
            }
        } else {
            batch.columns().write_into(gamma, lambda, &mut expected)
        }
        .map(|()| bits(expected.clone()));
        for candidate in [&batch, &reversed] {
            assert_eq!(
                candidate.run(gamma, lambda).map(bits),
                reference,
                "gamma={gamma} lambda={lambda} reversed={}",
                candidate.reversed
            );
            assert!(candidate.uniform.get().is_some_and(Option::is_some));
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::indexing_slicing)]
fn ordinary_and_shared_paths_preserve_rounding_and_independent_final_values() -> Result<(), Error> {
    for lanes in [16, 37, 128] {
        let n = lanes * 257;
        let m = n - lanes;
        let r: Vec<_> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    -0.
                } else {
                    (i % 73) as f64 / 23. - 1.
                }
            })
            .collect();
        let values: Vec<_> = (0..n).map(|i| (i % 79) as f64 / 111. - 0.5).collect();
        let mut d = vec![0.91; n];
        d[m..].fill(0.18);
        let mut pi = vec![0.75; m];
        check(TraceBatch::from_edge_columns(lanes, &r, &d, |x| *x)?)?;
        let batch = |d: &[f64], p: &[f64]| {
            TraceColumns {
                rewards: &r,
                discounts: d,
                values: &values,
                q: &values[..m],
                target: p,
                behavior: None,
                lanes,
            }
            .prepare()
        };
        check(batch(&d, &pi)?)?;
        // Both zero signs are possible, with a nonzero bootstrap
        // in the independent last row.
        let mut zeros = vec![-0.; n];
        zeros[..m].iter_mut().step_by(2).for_each(|x| *x = 0.);
        zeros[m..].fill(1.);
        check(TraceBatch::from_columns(
            lanes,
            &r,
            &d,
            &zeros,
            &zeros[..m],
            &pi,
            None,
        )?)?;
        d[m - 1] = -0.;
        assert!(Uniform::detect(&TraceBatch::from_edge_columns(lanes, &r, &d, |x| *x)?).is_none());
        check(batch(&d, &pi)?)?;
        pi[m - 1] = 0.;
        let mixed = batch(&d, &pi)?;
        assert!(matches!(
            Uniform::detect(&mixed),
            Some(Uniform::Shared {
                weight: None,
                shape: Shape::Product(0.75),
                ..
            })
        ));
        check(mixed)?;
    }
    Ok(())
}

#[test]
fn recovery_preserves_the_first_nonfinite_row() -> Result<(), Error> {
    let mut r = vec![0.; 8192];
    r.get_mut(4096..4096 + 96)
        .ok_or(Error::Dimensions)?
        .fill(f64::MAX);
    let d = vec![1.; r.len()];
    check(TraceBatch::from_edge_columns(32, &r, &d, |x| *x)?)?;
    let pi = vec![1.; r.len() - 32];
    check(
        TraceColumns {
            lanes: 32,
            rewards: &r,
            discounts: &d,
            values: &d,
            q: &pi,
            target: &pi,
            behavior: None,
        }
        .prepare()?,
    )
}

#[test]
fn product_matches_both_full_pair_additions_at_the_precision_boundary() {
    let boundary = 2f64.powi(-969);
    let tiny = f64::from_bits(1);
    let shape = |v, c| Shape::detect(&[1., v], &[1., 1.], &[1., c]).0;
    assert!(matches!(shape(boundary.next_down(), 0.5), Shape::General));
    assert!(matches!(
        shape(boundary, 0.5f64.next_down()),
        Shape::General
    ));
    assert!(matches!(shape(tiny, 0.), Shape::Product(_)));
    assert!(matches!(shape(boundary, 0.5), Shape::Product(_)));
    for v in [0., boundary, boundary.next_up(), 0.3, 1., 1.1, f64::MAX]
        .into_iter()
        .flat_map(|x| [x, -x])
    {
        for c in [-0., 0.5, 0.5f64.next_up(), 0.85, 1f64.next_down(), 1.] {
            for d in [-0., tiny, 0.5, 0.97, 1.] {
                let p = d * ((1. - c) * v);
                for r in [-0., -p, -p.next_down(), -p.next_up(), -0.5 * p, -v, v] {
                    if !r.is_finite() {
                        continue;
                    }
                    for later in [-0., -v, v, 0.125] {
                        let expected = advance::<true, false>(r, d, v, v, c, later);
                        let actual = shared::product(r, d, v, c, later);
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "{r} {d} {v} {c} {later}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn minimum_live_weight_and_runtime_lambda_determine_product_eligibility() {
    let tiny = f64::from_bits(1);
    let (shape, weight) = Shape::detect(
        &[1., tiny, tiny, -0., 3.],
        &[1., 0., 1., 1., 1.],
        &[1., 0.1, 0., 0.1, 0.75],
    );
    assert_eq!(weight, None);
    assert_eq!(shape, Shape::Product(0.75));
    let boundary = 2f64 / 3.;
    assert_eq!(shape.at(boundary.next_down()), Shape::General);
    assert_eq!(shape.at(boundary), shape);
    assert_eq!(shape.at(boundary.next_up()), shape);
    assert_eq!(
        Shape::detect(&[1., 2.], &[1., 1.], &[0., 0.25]),
        (Shape::General, None)
    );
}

#[test]
fn continuation_flags_ignore_inactive_predictions_in_both_orders() -> Result<(), Error> {
    let tiny = f64::from_bits(1);
    let values = [1., tiny, -0., 2., -1., tiny, -0., 0., 3.];
    let discounts = [1., 1., 1., 0.5, 1., -0., 1., 1., 1.];
    for target in [
        [1., -0., 1., 0., 1., 0.],
        [1., -0., 1., 0., 1., 1.],
        [1., -0., 0.25, 0., 1., 0.],
    ] {
        let batch = TraceColumns {
            lanes: 3,
            rewards: &[-0.; 9],
            discounts: &discounts,
            values: &values,
            q: values.split_at(6).0,
            target: &target,
            behavior: None,
        }
        .prepare()?;
        assert!(matches!(
            Uniform::detect(&batch),
            Some(Uniform::Shared {
                weight: None,
                shape: Shape::Product(1.),
                ..
            })
        ));
        check(batch)?;
    }
    Ok(())
}

#[test]
fn constant_weights_distinguish_closed_rows_from_live_predictions() {
    let tiny = f64::from_bits(1);
    let weights = [0.75; 3];
    for (values, discounts, expected) in [
        ([0., -0., 0.], [1.; 3], Shape::Zero),
        ([0., 1., -0.], [1., -0., 1.], Shape::Product(1.)),
        ([0., 1., -0.], [0., 1., 0.], Shape::Product(0.75)),
        ([tiny, 1., 0.], [-0., 1., 1.], Shape::Product(0.75)),
        ([tiny, 1., 0.], [1.; 3], Shape::General),
    ] {
        assert_eq!(
            Shape::detect(&values, &discounts, &weights),
            (expected, Some(0.75))
        );
    }
    assert_eq!(super::repeated(&[-0., 0.]), None);
    assert_eq!(super::repeated(&[1., 1., 1., 0.]), None);
    assert_eq!(super::repeated(&weights), Some(0.75));
}

#[test]
fn ineligible_products_keep_the_low_word() -> Result<(), Error> {
    let small = 2f64.powi(-969).next_down();
    let c = 0.75f64.next_down();
    let d = 0.5 + f64::EPSILON;
    let half = 0.5f64.next_down();
    for (v, w, lambda, discount, reward, want) in [
        (1., half, 1., 1., -0.5, 2f64.powi(-54).to_bits()),
        (1., 1., half, 1., -0.5, 2f64.powi(-54).to_bits()),
        (
            small,
            c,
            1.,
            d,
            -(d * ((1. - c) * small)),
            0x0002_0000_0000_0001,
        ),
    ] {
        let values = [v, v, 0., 0.];
        let input = TraceColumns {
            lanes: 2,
            rewards: &[reward, reward, 0., 0.],
            discounts: &[discount, discount, 0., 0.],
            values: &values,
            q: values.split_at(2).0,
            target: &[w, w],
            behavior: None,
        };
        let mut expected = [0.; 4];
        input.write_into(1., lambda, &mut expected)?;
        assert_eq!(expected.map(f64::to_bits), [want, want, 0, 0]);
        check(input.prepare()?)?;
    }
    Ok(())
}

#[test]
fn short_zero_predictions_match_the_ordinary_scan_bit_for_bit() -> Result<(), Error> {
    let values = [
        -0., 0., -0., 0., -0., 0., -0., 0., -0., -0., 1., -1., 0., 0., 1., -1.,
    ];
    let rows = TraceColumns {
        lanes: 8,
        rewards: &[-0.; 16],
        discounts: &[
            1., 1., -0., 0., 0.5, 0.5, 1., 1., 1., 1., 1., 1., 0., -0., 1., 1.,
        ],
        values: &values,
        q: values.split_at(8).0,
        target: &[1., 1., 0.25, 0.25, 0., -0., 0.5, 1.],
        behavior: None,
    };
    let batch = rows.prepare()?;
    assert!(matches!(
        Uniform::detect(&batch),
        Some(Uniform::Shared {
            shape: Shape::Zero,
            ..
        })
    ));
    check(batch)
}

#[test]
#[cfg(not(target_family = "wasm"))]
fn concurrent_scans_only_share_the_classification() -> Result<(), Error> {
    let input = TraceColumns {
        lanes: 2,
        rewards: &[-0.5, -0.5, 0.25, -1., 1., -0.],
        discounts: &[1., 1., 1., 1., 0., 1.],
        values: &[1., 1., 2., 3., 0., 0.5],
        q: &[1., 1., 2., 3.],
        target: &[1., 1., 0., 1.],
        behavior: None,
    };
    let mut batch = input.prepare()?;
    assert!(batch.uniform.get().is_none());
    let readers = [(1., 0.5f64.next_down()), (0.99, 0.85), (1., 1.)];
    std::thread::scope(|scope| {
        for (gamma, lambda) in readers {
            let shared = &batch;
            scope.spawn(move || {
                let mut expected = [0.; 6];
                assert_eq!(input.write_into(gamma, lambda, &mut expected), Ok(()));
                assert_eq!(
                    shared.run(gamma, lambda).map(bits),
                    Ok(expected.map(f64::to_bits).to_vec())
                );
            });
        }
    });
    assert!(matches!(
        batch.uniform.get(),
        Some(Some(Uniform::Shared {
            shape: Shape::Product(_),
            ..
        }))
    ));
    // Changing physical order keeps the same set of open edges.
    batch.flip_time();
    for (gamma, lambda) in readers {
        let mut expected = [0.; 6];
        input.write_into(gamma, lambda, &mut expected)?;
        assert_eq!(bits(batch.run(gamma, lambda)?), expected.map(f64::to_bits));
    }
    Ok(())
}
