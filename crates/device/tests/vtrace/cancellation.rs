use super::*;

#[test]
fn a_finite_target_can_outlive_an_overflowing_partial_backup() {
    for (steps, lanes) in [(2, 1), (2, 7), (1025, 67)] {
        let n = steps * lanes;
        let k = n - 2 * lanes;
        let mut d = vec![0.; n];
        d[k..k + lanes].fill(1.);
        for shared in [true, false] {
            let mut r = vec![0.; n];
            let mut next = vec![0.; n];
            let mut values = vec![0.; n];
            let lambda = if shared { 0.5 } else { 1. };
            for j in 0..lanes {
                let i = k + j;
                let m = if j % 2 == 0 { f64::MAX } else { -f64::MAX };
                // Shared: M + (M/2 - M/2). Distinct: M/2 + (M - M).
                // Both partial rewards overflow before adding the continuation.
                r[i] = if shared { m } else { m * 0.5 };
                r[i + lanes] = -m;
                next[i] = m;
                if shared {
                    values[i + lanes] = m;
                }
            }
            let data = VTraceColumns {
                lanes,
                rewards: &r,
                discounts: &d,
                values: &values,
                next_values: &next,
                target: None,
                behavior: None,
                cuts: None,
            };
            assert_eq!(data.run(1., lambda).unwrap(), r);
            assert_eq!(data.run_parallel(1., lambda, 4).unwrap(), r);
            let batch = data.prepare().unwrap();
            assert_eq!(batch.run(1., lambda).unwrap(), r);
            assert_eq!(batch.run_compensated(1., lambda).unwrap(), r);
            #[cfg(feature = "cuda")]
            {
                let mut gpu = batch.into_cuda(0);
                assert_eq!(gpu.run(1., lambda).unwrap(), r);
                assert_eq!(gpu.run_compensated(1., lambda).unwrap(), r);
            }
        }
    }
}

#[test]
fn accurate_predictions_cancel_before_weighting_across_state_scan_layouts() {
    // The successor differs by just one ulp. Rounding a large intercept
    // first can invent 0.5 or erase the 0.4 that should reach the parent.
    let q = 2_f64.powi(54);
    for (steps, lanes) in [(2, 1), (2, 4), (2, 7), (2, 8), (8, 32), (1025, 1), (65, 67)] {
        let n = steps * lanes;
        let mut r = vec![0.; n];
        let mut d = vec![0.; n];
        let mut v = vec![0.; n + lanes];
        let mut expected = vec![0.; n];
        let prob = vec![0.75; n];
        let mut cut = vec![false; n];
        for i in 0..lanes {
            let residual = if i % 2 == 0 { 4. } else { 0. };
            r[i] = -q;
            d[i] = 1.;
            v[i + lanes] = q;
            r[i + lanes] = q + residual;
            expected[i] = 0.1 * residual;
            expected[i + lanes] = r[i + lanes];
            cut[i + lanes] = true;
        }
        let separate = v[lanes..].to_vec();
        for next in [&v[lanes..], &separate] {
            for off in [false, true] {
                let cols = VTraceColumns {
                    lanes,
                    rewards: &r,
                    discounts: &d,
                    values: &v[..n],
                    next_values: next,
                    target: off.then_some(&prob),
                    behavior: off.then_some(&prob),
                    cuts: Some(&cut),
                };
                let batch = cols.prepare().unwrap();
                for result in [
                    batch.run_compensated(1., 0.1),
                    batch.run(1., 0.1),
                    cols.run(1., 0.1),
                    cols.run_parallel(1., 0.1, 3),
                ] {
                    let got = result.unwrap();
                    for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
                        assert_eq!(a, b, "lanes={lanes}, off={off}, row={i}");
                    }
                }
                #[cfg(feature = "cuda")]
                if off && std::ptr::eq(next, separate.as_slice()) {
                    assert_eq!(batch.into_cuda(0).run(1., 0.1).unwrap(), expected);
                }
            }
        }
    }
}
