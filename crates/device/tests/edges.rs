//! Compare compact ordinary paths to explicit search backups and to the general trace format.

use arbolearn::utility::Backup;
use arbolearn_device::{Error, TraceBatch};

#[path = "edges/predictions.rs"]
mod predictions;

#[test]
fn compact_paths_agree_with_both_the_tree_and_the_general_scan() {
    for (lanes, steps, period) in [
        (1, 1, 1),
        (8, 12, 4),
        (16, 257, usize::MAX),
        (17, 518, 5),
        (3, 4097, usize::MAX),
        (1, 8192, 127),
    ] {
        let n: usize = steps * lanes;
        let rewards: Vec<_> = (0..n).map(|i| ((i * 11 % 19) as f64 - 9.) / 8.).collect();
        let discounts: Vec<_> = (0..n)
            .map(|i| {
                if (i / lanes + i % lanes + 1).is_multiple_of(period) {
                    0.
                } else {
                    1.
                }
            })
            .collect();
        let edges: Vec<_> = rewards
            .iter()
            .zip(&discounts)
            .map(|(&reward, &discount)| Backup { reward, discount })
            .collect();
        let batch = TraceBatch::from_edges(lanes, &edges).unwrap();
        let columns = TraceBatch::from_edge_columns(lanes, &rewards, &discounts, |x| *x).unwrap();
        let general = TraceBatch::from_columns(
            lanes,
            &rewards,
            &discounts,
            &vec![0.; n],
            &vec![0.; n - lanes],
            &vec![1.; n - lanes],
            None,
        )
        .unwrap();
        assert_eq!(batch.shape(), (steps, lanes));
        let mut out = vec![f64::NAN; n];
        #[cfg(feature = "cuda")]
        let mut device = batch.cuda(0);
        #[cfg(feature = "cuda")]
        let mut dense = general.cuda(0);
        for (gamma, lambda) in [(1., 1.), (0., 0.7), (0.5, 0.), (0.97, 0.85), (0.5, 1.)] {
            let mut expected = vec![0.; n];
            for lane in 0..lanes {
                let mut tail = 0.;
                for index in (lane..n).step_by(lanes).rev() {
                    let mut step = edges[index];
                    step.discount *= gamma;
                    step.discount *= lambda;
                    tail = step.apply(tail);
                    expected[index] = tail;
                }
            }
            columns.write_into(gamma, lambda, &mut out).unwrap();
            assert_eq!(out, expected);
            assert_eq!(batch.run(gamma, lambda).unwrap(), expected);
            assert_eq!(general.run(gamma, lambda).unwrap(), expected);
            #[cfg(feature = "cuda")]
            {
                assert_eq!(device.run(gamma, lambda).unwrap(), expected);
                assert_eq!(dense.run(gamma, lambda).unwrap(), expected);
            }
        }
    }
}

#[test]
fn validate_last_rows_and_report_the_first_overflow_after_a_cut() {
    let edge = |reward, discount| Backup { reward, discount };
    let bad = |cells: &[Backup<f64>]| TraceBatch::from_edges(1, cells).err().unwrap();
    assert_eq!(bad(&[]), Error::Dimensions);
    assert_eq!(
        bad(&[edge(0., 0.), edge(1., -0.1)]),
        Error::Transition { row: 1 }
    );
    assert_eq!(bad(&[edge(f64::NAN, 0.)]), Error::Transition { row: 0 });
    assert!(matches!(
        TraceBatch::from_edge_columns(2, &[1., 2.], &[1.], |x| *x),
        Err(Error::Dimensions)
    ));
    let paths = [edge(1., 0.), edge(f64::MAX, 1.), edge(f64::MAX, 1.)];
    let batch = TraceBatch::from_edges(1, &paths).unwrap();
    assert_eq!(batch.run(1., 1.), Err(Error::Numerical { row: 1 }));
    #[cfg(feature = "cuda")]
    assert_eq!(batch.cuda(0).run(1., 1.), Err(Error::Numerical { row: 1 }));
    assert_eq!(batch.run(1., 0.).unwrap(), [1., f64::MAX, f64::MAX]);
    assert_eq!(
        batch.write_into(0., 1., &mut [0.; 2]),
        Err(Error::Dimensions)
    );
    assert_eq!(batch.run(f64::NAN, 1.), Err(Error::Config));
}

#[test]
fn compensated_lanes_retain_low_terms_and_clear_them_at_cuts() {
    let m = 2f64.powi(54);
    let batch =
        TraceBatch::from_edge_columns(2, &[-m, -m, m, m, 1., 1.], &[1., 1., 1., 0., 1., 1.], |v| {
            *v
        })
        .unwrap();
    assert_eq!(
        batch.run_compensated(1., 1.).unwrap(),
        [1., 0., m, m, 1., 1.]
    );
    assert_eq!(
        batch.run_compensated(0., 1.).unwrap(),
        [-m, -m, m, m, 1., 1.]
    );
    assert_eq!(batch.run_compensated(-1., 1.), Err(Error::Config));
    #[cfg(feature = "cuda")]
    {
        let mut gpu = batch.cuda(0);
        assert_eq!(gpu.run_compensated(1., 1.).unwrap(), [1., 0., m, m, 1., 1.]);
        assert_eq!(gpu.run_compensated(1., 0.).unwrap(), [-m, -m, m, m, 1., 1.]);
        assert_eq!(gpu.run_compensated(1., 1.1), Err(Error::Config));
    }
    assert_eq!(
        batch.write_compensated(1., 1., &mut [0.; 5]),
        Err(Error::Dimensions)
    );
    let bad =
        TraceBatch::from_edge_columns(1, &[1., f64::MAX, f64::MAX], &[0., 1., 1.], |x| *x).unwrap();
    assert_eq!(
        bad.run_compensated(1., 1.),
        Err(Error::Numerical { row: 1 })
    );
    assert_eq!(
        bad.run_compensated(1., 0.).unwrap(),
        [1., f64::MAX, f64::MAX]
    );
}

fn check_compensated(batch: TraceBatch, lambda: f64, expected: &[f64]) {
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    #[cfg(feature = "cuda")]
    assert_eq!(
        bits(&batch.cuda(0).run_compensated(1., lambda).unwrap()),
        bits(expected)
    );
    assert_eq!(
        bits(&batch.run_compensated(1., lambda).unwrap()),
        bits(expected)
    );
}

#[test]
fn a_live_bootstrap_preserves_its_residual_across_an_overflowing_difference() {
    // At MAX, three half-ulps round to a loss of one ulp. The
    // difference r - h overflows, but the residual is exactly -u.
    let u = 2f64.powi(970);
    let r = -3. * u;
    let h = f64::MAX + r;
    assert!((r - h).is_infinite());
    for b in [1, 4] {
        let batch = TraceBatch::from_columns(
            b,
            &[vec![-h; b], vec![r; b]].concat(),
            &vec![1.; 2 * b],
            &[vec![0.; b], vec![f64::MAX; b]].concat(),
            &vec![0.; b],
            &vec![1.; b],
            None,
        )
        .unwrap();
        check_compensated(batch, 1., &[vec![-u; b], vec![h; b]].concat());
    }
}

#[test]
fn one_rounding_error_can_move_a_representable_return_above_max() {
    // In units of 2^970 the exact sum is 2^54 - 1.5, which rounds to MAX.
    // Rounding .75*v first gives 2^54 - 1, exactly the threshold for overflow.
    let v = (3. * 2f64.powi(51) + 1.) * 2f64.powi(971);
    let r = (7. * 2f64.powi(50) - 3.) * 2f64.powi(970);
    assert_eq!(v.mul_add(0.75, r), f64::MAX);
    assert!((r + 0.75 * v).is_infinite());
    let d = [0.75, 0.];
    for (q, weight, lambda) in [
        (v, 1., 0.),
        (v, 2f64.powi(-538), 2f64.powi(-538)),
        (0., 0., 1.),
    ] {
        let cols =
            TraceBatch::from_columns(1, &[r, 0.], &d, &[v, 0.], &[q], &[weight], None).unwrap();
        assert_eq!(cols.run(1., lambda).unwrap(), [f64::MAX, 0.]);
        #[cfg(feature = "cuda")]
        assert_eq!(cols.cuda(0).run(1., lambda).unwrap(), [f64::MAX, 0.]);
        check_compensated(cols, lambda, &[f64::MAX, 0.]);
    }
    let compact = TraceBatch::from_edge_columns(1, &[r, v], &d, |x| *x).unwrap();
    assert_eq!(compact.run(1., 1.).unwrap(), [f64::MAX, v]);
    #[cfg(feature = "cuda")]
    assert_eq!(compact.cuda(0).run(1., 1.).unwrap(), [f64::MAX, v]);
    check_compensated(compact, 1., &[f64::MAX, v]);
}

#[test]
fn the_tail_can_bring_an_overflowing_intercept_back_to_max() -> Result<(), Error> {
    let (m, u) = (f64::MAX, 2f64.powi(971));
    let signed = |x: f64| [x, -x, x, -x];
    let tail = [m.next_down(), -m.next_down(), -u, u];
    // Both cases give ±(MAX + (0.75 - λ) ulp), including across the step 15/16 boundary.
    for repeats in [1, 11, 171] {
        let rows = |a, b| [a, b, [0.; 4]].repeat(repeats).into_flattened();
        let n = 12 * repeats - 4;
        let batch = TraceBatch::from_columns(
            4,
            &rows(signed(0.75 * u), tail),
            &rows([1.; 4], [0.; 4]),
            &rows(signed(m), [0.; 4]),
            &rows([m, -m, 0., 0.], [0.; 4])[..n],
            &vec![1.; n],
            None,
        )?;
        #[cfg(feature = "cuda")]
        let mut gpu = batch.cuda(0);
        let finite = Ok(rows(signed(m), tail));
        let overflow = Err(Error::Numerical { row: 0 });
        for (lambda, expected) in [(0.375, finite), (0.25, overflow)] {
            assert_eq!(batch.run(1., lambda), expected);
            assert_eq!(batch.run_compensated(1., lambda), expected);
            #[cfg(feature = "cuda")]
            {
                assert_eq!(gpu.run(1., lambda), expected);
                assert_eq!(gpu.run_compensated(1., lambda), expected);
            }
        }
    }
    Ok(())
}

#[test]
fn cancellation_keeps_a_scaled_correction_when_the_difference_overflows() -> Result<(), Error> {
    let v = f64::MAX;
    let reward = -0.75 * v;
    // The difference V - Q exceeds MAX. Its discounted value fits and
    // cancels most of the immediate reward.
    let batch =
        TraceBatch::from_columns(1, &[reward, 0.], &[0.5, 0.], &[v, 0.], &[-v], &[1.], None)?;
    let expected = [reward + v, 0.];
    assert_eq!(batch.run(1., 1.)?, expected);
    #[cfg(feature = "cuda")]
    assert_eq!(batch.cuda(0).run(1., 1.)?, expected);
    check_compensated(batch, 1., &expected);
    Ok(())
}

#[test]
fn an_underflowed_discount_product_does_not_split_the_corrected_branch() {
    let tiny = 2f64.powi(-600);
    let large = 2f64.powi(1023);
    let cols = TraceBatch::from_columns(
        1,
        &[0., large],
        &[tiny, 0.],
        &[0., 0.],
        &[0.],
        &[tiny],
        None,
    )
    .unwrap();
    check_compensated(cols, 1., &[2f64.powi(-177), large]);
    let batch = TraceBatch::from_columns(
        33,
        &lanes(&[[0., 0., -0.], [large, large, 1.]]),
        &lanes(&[[tiny, tiny, 0.], [0.; 3]]),
        &[0.; 66],
        &lanes(&[[0., 1., 0.]]),
        &[tiny; 33],
        None,
    )
    .unwrap();
    check_compensated(
        batch,
        1.,
        &lanes(&[[2f64.powi(-177), 2f64.powi(-177), -0.], [large, large, 1.]]),
    );
}

#[test]
fn a_zero_branch_weight_keeps_a_small_bootstrap_for_the_parent_and_isolates_errors() {
    let m = 2f64.powi(54);
    let v = 2f64.powi(60);
    let make = |r, last| {
        TraceBatch::from_columns(
            1,
            &[-m, m, r],
            &[1.; 3],
            &[0., 1., last],
            &[0., 0.],
            &[1., 0.],
            None,
        )
        .unwrap()
    };
    check_compensated(make(v, 0.), 1., &[1., m, v]);
    let bad = make(f64::MAX, f64::MAX);
    let expected = Err(Error::Numerical { row: 2 });
    assert_eq!(bad.run_compensated(1., 1.), expected);
    #[cfg(feature = "cuda")]
    assert_eq!(bad.cuda(0).run_compensated(1., 1.), expected);
}

#[test]
fn an_edge_cut_preserves_the_sign_of_a_zero_reward() {
    let tiny = 2f64.powi(-600);
    let edges = TraceBatch::from_edge_columns(1, &[-0., 1.], &[tiny, 0.], |x| *x).unwrap();
    check_compensated(edges, tiny, &[-0., 1.]);
}

// Repeat the small fixtures across SIMD registers, warp boundaries, and a scalar tail.
fn lanes(rows: &[[f64; 3]]) -> Vec<f64> {
    rows.iter().flat_map(|row| row.repeat(11)).collect()
}

#[test]
fn one_lane_needs_rescaling_while_the_next_needs_the_smallest_subnormal() {
    let v = (3. * 2f64.powi(51) + 1.) * 2f64.powi(971);
    let r = (7. * 2f64.powi(50) - 3.) * 2f64.powi(970);
    let u = f64::from_bits(1);
    let tiny = 2f64.powi(-600);
    let batch = TraceBatch::from_edge_columns(
        33,
        &lanes(&[[-f64::MAX, 0., -0.], [r, u, -0.], [v, 0., -1.]]),
        &lanes(&[[1., 1., 0.], [0.75, 0.75, tiny], [0.; 3]]),
        |v| *v,
    )
    .unwrap();
    check_compensated(
        batch,
        1.,
        &lanes(&[[2f64.powi(969), u, -0.], [f64::MAX, u, -tiny], [v, 0., -1.]]),
    );
}

#[test]
fn opposite_endpoints_and_opposite_extremes_share_the_same_row() {
    let unit = 2f64.powi(52);
    let half_ulp = 2f64.powi(-53);
    let large = 2f64.powi(1023);
    let values = lanes(&[[0.; 3], [4. * unit, 4. * unit, -large], [0.; 3], [0.; 3]]);
    let batch = TraceBatch::from_columns(
        33,
        &lanes(&[
            [-(unit + 1.), -3. * unit, large],
            [0.; 3],
            [1., 1., large],
            [half_ulp, half_ulp, 0.],
        ]),
        &lanes(&[[1.; 3], [1.; 3], [1.; 3], [0.; 3]]),
        &values,
        &values[..99],
        &lanes(&[[1.; 3], [0.75, 0.25, half_ulp / 2.], [1.; 3]]),
        None,
    )
    .unwrap();
    // In the third lane the difference would overflow. Both weights matter even though 1 - w rounds to 1.
    let residual = 2f64.powi(970);
    check_compensated(
        batch,
        1.,
        &lanes(&[
            [-0.25 + half_ulp, 0.25, residual],
            [unit + 1., 3. * unit, -large + residual],
            [1., 1., large],
            [half_ulp, half_ulp, 0.],
        ]),
    );
}

#[test]
fn report_the_first_affected_time_after_staggered_discount_and_weight_cuts() {
    let batch = TraceBatch::from_columns(
        33,
        &lanes(&[
            [0.; 3],
            [1., f64::MAX, 0.],
            [f64::MAX, f64::MAX, 0.],
            [f64::MAX, 0., 0.],
        ]),
        &lanes(&[[1., 0., 1.], [1.; 3], [1.; 3], [0.; 3]]),
        &[0.; 132],
        &lanes(&[[0.; 3], [1., 0., 0.], [0.; 3]]),
        &lanes(&[[1.; 3], [0., 1., 1.], [1.; 3]]),
        None,
    )
    .unwrap();
    // (time 1, lane 1) is earlier in the flattened output than (time 2, lane 0).
    let expected = Err(Error::Numerical { row: 34 });
    assert_eq!(batch.run_compensated(1., 1.), expected);
    #[cfg(feature = "cuda")]
    assert_eq!(batch.cuda(0).run_compensated(1., 1.), expected);
}
