//! Compare the packed bits, including signed zeros and tail padding.

use super::*;

#[test]
fn clipping_is_identical_for_subnormals_saturation_and_partial_rows() -> Result<(), Error> {
    let n = 1029;
    let tiny = f64::from_bits(1);
    let cases = [
        (-0., 1.),
        (tiny, tiny),
        (tiny, tiny + tiny),
        (1., tiny),
        (0., tiny),
        (0.25, 0.25_f64.next_up()),
        (1., 1.),
        (1., 0.2),
    ];
    let (p, mu): (Vec<_>, Vec<_>) = cases.into_iter().cycle().take(n - 7).unzip();
    let v = vec![-0.; n];
    let q = vec![0.; n - 7];
    let columns = TraceColumns {
        lanes: 7,
        values: &v,
        rewards: &v,
        discounts: &v,
        q: &q,
        target: &p,
        behavior: Some(&mu),
    };
    assert_eq!(columns.plane_count(|x| *x)?, 5);
    let mut reference = vec![f64::NAN; n + 7];
    let mut dst = reference.clone();
    for i in 0..5 {
        assert!(columns.pack_plane::<1>(i, 5, &mut reference, |x| *x)?);
        assert!(columns.write_plane(i, 5, &mut dst, |x| *x)?);
        assert!(
            dst.iter()
                .zip(&reference)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }
    let shared = TraceColumns {
        q: v.split_at(n - 7).0,
        ..columns
    };
    assert_eq!(shared.plane_count(|x| *x)?, 4);
    assert!(shared.write_plane(3, 4, &mut dst, |x| *x)?);
    assert_eq!(dst, reference);
    Ok(())
}

#[test]
#[ignore = "release timing of individual checked copies and Retrace coefficients"]
#[allow(clippy::indexing_slicing)]
fn compare_plane_packing() -> Result<(), Error> {
    use std::{hint::black_box, time::Instant};
    let n = 128 * 2048;
    let m = n - 128;
    let samples = |k| {
        (0..n)
            .map(|i| ((i * k % 1021) + 1) as f64 / 1024.)
            .collect::<Vec<_>>()
    };
    let [r, d, v, q, p, mu] = [3, 13, 137, 241, 421, 653].map(samples);
    let columns = TraceColumns {
        lanes: 128,
        values: &v,
        rewards: &r,
        discounts: &d,
        q: &q[..m],
        target: &p[..m],
        behavior: Some(&mu[..m]),
    };
    let mut dst = vec![0.; n];
    let mut reference = dst.clone();
    for i in [0, 1, 4] {
        assert!(columns.pack_plane::<1>(i, 5, &mut reference, |x| *x)?);
        let mut times: [Vec<f64>; 3] = Default::default();
        for round in 0..=66 {
            for k in [round % 3, (round + 1) % 3, (round + 2) % 3] {
                let input = black_box(&columns);
                let start = Instant::now();
                let good = match k {
                    0 => input.pack_plane::<1>(i, 5, &mut dst, |x| *x)?,
                    1 => input.pack_plane::<4>(i, 5, &mut dst, |x| *x)?,
                    _ => input.write_plane(i, 5, &mut dst, |x| *x)?,
                };
                let us = start.elapsed().as_secs_f64() * 1e6;
                assert!(good);
                assert_eq!(dst, reference);
                if round > 0 {
                    times[k].push(us);
                }
            }
        }
        for (k, mut t) in times.into_iter().enumerate() {
            t.sort_unstable_by(f64::total_cmp);
            eprintln!(
                "plane index={i} variant={k} median_us={:.2} p95_us={:.2}",
                t[32].midpoint(t[33]),
                t[62]
            );
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::indexing_slicing)]
fn a_bad_packed_lane_or_remainder_requests_checked_replay() -> Result<(), Error> {
    let n = 1031;
    let valid = vec![0.5; n];
    let mut dest = vec![0.; n];
    for i in [0, 1, 2, 3, n - 4, n - 3, n - 2] {
        let mut invalid = valid.clone();
        invalid[i] = f64::NAN;
        let row = TraceColumns {
            lanes: 1,
            rewards: &invalid,
            discounts: &invalid,
            values: &invalid,
            q: &invalid[..n - 1],
            target: &invalid[..n - 1],
            behavior: Some(&valid[..n - 1]),
        };
        for k in 0..5 {
            assert!(!row.write_plane(k, 5, &mut dest, |x| *x)?);
        }
        for x in [-0., -1., f64::MIN, f64::NAN, f64::INFINITY, 1_f64.next_up()] {
            let mut mu = valid.clone();
            mu[i] = x;
            let input = TraceColumns {
                target: &valid[..n - 1],
                behavior: Some(&mu[..n - 1]),
                ..row
            };
            assert!(!input.write_plane(4, 5, &mut dest, |v| *v)?);
        }
    }
    Ok(())
}
