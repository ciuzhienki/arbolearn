//! The checked scalar backup is the bitwise reference, including signed zeros and cut positions.

use super::*;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
enum Kind {
    Edges,
    Same,
    Zero,
    Distinct,
    Mixed,
}

const KINDS: [Kind; 5] = [
    Kind::Edges,
    Kind::Same,
    Kind::Zero,
    Kind::Distinct,
    Kind::Mixed,
];

fn batch(lanes: usize, steps: usize, kind: Kind, cuts: bool) -> TraceBatch {
    let n = lanes * steps;
    let mut rng = arbolearn::rng::Rng::new(21423);
    let mut draw = || (rng.next_u64() as i64 as f64) * (1. / i64::MAX as f64);
    let rewards = (0..n).map(|_| draw()).collect::<Vec<_>>();
    let discounts = (0..n)
        .map(|i| {
            if cuts && (i / lanes + i % lanes * 7).is_multiple_of(23) {
                0.
            } else {
                1.
            }
        })
        .collect::<Vec<_>>();
    if matches!(kind, Kind::Edges) {
        return TraceBatch::from_edge_columns(lanes, &rewards, &discounts, |x| *x).unwrap();
    }
    let values = (0..n)
        .map(|_| {
            if matches!(kind, Kind::Zero) {
                0.
            } else {
                draw()
            }
        })
        .collect::<Vec<_>>();
    let q = values[..n - lanes]
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if matches!(kind, Kind::Distinct) || (matches!(kind, Kind::Mixed) && i % 3 == 0) {
                draw()
            } else {
                x
            }
        })
        .collect::<Vec<_>>();
    let target = (0..n - lanes)
        .map(|_| {
            if matches!(kind, Kind::Zero) {
                1.
            } else {
                draw().abs()
            }
        })
        .collect::<Vec<_>>();
    TraceBatch::from_columns(lanes, &rewards, &discounts, &values, &q, &target, None).unwrap()
}

fn check(batch: &TraceBatch, gamma: f64, lambda: f64) {
    let mut expected = vec![0.; batch.len];
    let mut actual = vec![0.; batch.len];
    let old = batch.scalar(gamma, lambda, &mut expected);
    let new = batch.write_compensated(gamma, lambda, &mut actual);
    assert_eq!(old, new);
    if new.is_ok() {
        for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row {i} {gamma} {lambda} {a} {b}");
        }
    }
}

#[test]
fn prepared_scans_match_scalar_backups_through_tails_and_mixed_cuts() {
    for b in [1, 3, 4, 5, 7, 8, 11, 16, 33, 128] {
        for kind in KINDS {
            let batch = batch(b, 49, kind, true);
            for (gamma, lambda) in [
                (0., 0.),
                (1., 0.),
                (1., 1.),
                (0.97, 0.85),
                (0.97, 0.5),
                (1., 1f64.next_down()),
                (0.75, f64::from_bits(1)),
            ] {
                check(&batch, gamma, lambda);
            }
        }
    }
}

#[test]
fn closed_traces_keep_the_bootstrap_sign_and_roundoff() -> Result<(), Error> {
    let m = 2f64.powi(54);
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    // The middle bootstrap 1 + m rounds to m. Its residual survives
    // cancellation against -m, even though the unused G - Q overflows.
    let batch = TraceBatch::from_columns(
        4,
        &[-m, -0., -0., -0., 1., 0., 1., -0., max, 2., -0., -0.],
        &[1., 0.75, 0., 0.5, 1., 1., 1., 0.5, 0., 0., 0.75, 0.5],
        &[0., -0., max, -tiny, m, 0., 0., -tiny, max, max, -0., -tiny],
        &[0., max, max, max, -max, 0., 1., max],
        &[1., 0., 1., tiny, 0., 1., 1., 0.],
        None,
    )?;
    #[cfg(feature = "cuda")]
    let mut gpu = batch.cuda(0);
    let bits = |xs: Vec<f64>| xs.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    for lambda in [0., 0.5, 1.] {
        let mut expected = [0.; 12];
        batch.scalar(1., lambda, &mut expected)?;
        let expected = expected.map(f64::to_bits);
        for i in [1, 2, 7, 10, 11] {
            assert_eq!(expected[i], (-0f64).to_bits(), "row {i}");
        }
        if lambda == 1. {
            assert_eq!(expected[0], 1f64.to_bits());
        } else {
            // Half the smallest subnormal closes the trace, too.
            assert_eq!(expected[3], (-0f64).to_bits());
        }
        assert_eq!(bits(batch.run_compensated(1., lambda)?), expected);
        #[cfg(feature = "cuda")]
        assert_eq!(bits(gpu.run_compensated(1., lambda)?), expected);
    }
    Ok(())
}

#[test]
fn exact_children_round_once_on_edges_and_all_trace_paths() -> Result<(), Error> {
    // Rounding the product to two words before adding 1 ties the lower neighbour. The uncorrected child must take the fused path.
    let x = 0.1562499999999993;
    let r = [1., 1., 1., -0., x, 0., 0., -0.];
    let d = [0.99, 0.99, 0.99, 1., 0., 0., 0., 0.];
    let edges = TraceBatch::from_edge_columns(4, &r, &d, |x| *x)?;
    let expected = 0.99_f64.mul_add(x, 1.);
    let edge = edges.run_compensated(1., 1.)?;
    assert_eq!(edge[0], expected);
    assert_eq!(edge[3].to_bits(), (-0_f64).to_bits());
    check(&edges, 1., 1.);

    // Interpolation, distinct Q with correction, closed trace, and a tie at zero.
    let values = [0., x, x, 0., 0., 0., 0., 0.];
    let traces = TraceBatch::from_columns(4, &r, &d, &values, &[0.; 4], &[1., 1., 0., 1.], None)?;
    let out = traces.run_compensated(1., 1.)?;
    assert_eq!((out[0], out[2]), (expected, expected));
    // A distinct Q still adds a tail after the intercept. Check the intercept separately and compare the full sum with the scalar fold.
    assert_eq!(
        crate::returns::pair::intercept(1., 0.99, x, 0., 1., false).high,
        expected
    );
    assert_eq!(out[3].to_bits(), (-0_f64).to_bits());
    check(&traces, 1., 1.);
    #[cfg(feature = "cuda")]
    for (batch, expected) in [(&edges, &edge), (&traces, &out)] {
        let device = batch.cuda(0).run_compensated(1., 1.)?;
        assert_eq!(device.len(), expected.len());
        for (a, b) in device.iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    Ok(())
}

#[test]
fn signed_zeros_subnormals_and_large_exponent_gaps() {
    let mut rng = arbolearn::rng::Rng::new(911);
    let rates = [
        0.,
        f64::from_bits(1),
        2f64.powi(-600),
        2f64.powi(-60),
        0.5,
        0.5f64.next_up(),
        0.75,
        1f64.next_down(),
        1.,
    ];
    let mut draw = || {
        let bits = rng.next_u64();
        let exp = [0, 1, 423, 969, 1023, 1077, 1623, 2044, 2046][bits as usize % 9];
        if bits & 8 == 0 {
            0f64.copysign(f64::from_bits(bits))
        } else {
            f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (exp << 52))
        }
    };
    for b in [4, 7, 9, 33] {
        for round in 0..27 {
            let n = b * 13;
            let r: Vec<_> = (0..n).map(|_| draw()).collect();
            let d: Vec<_> = (0..n)
                .map(|i| rates[(i * 7 + round) % rates.len()])
                .collect();
            let edges = TraceBatch::from_edge_columns(b, &r, &d, |x| *x).unwrap();
            let v: Vec<_> = (0..n).map(|_| draw()).collect();
            let q: Vec<_> = (0..n - b)
                .map(|i| if (i + round) % 3 == 0 { v[i] } else { draw() })
                .collect();
            let c: Vec<_> = (0..n - b)
                .map(|i| rates[(i + round * 5) % rates.len()])
                .collect();
            let traces = TraceBatch::from_columns(b, &r, &d, &v, &q, &c, None).unwrap();
            for &gamma in &[1., 0.97, 2f64.powi(-600)] {
                let lambda = rates[round % rates.len()];
                check(&edges, gamma, lambda);
                check(&traces, gamma, lambda);
            }
        }
    }
}

#[test]
#[ignore = "paired timings on an otherwise idle CPU"]
fn compare_compensated_cpu() {
    for (steps, lanes) in [(2048, 128), (8192, 8), (128, 64)] {
        for kind in KINDS {
            let b = batch(lanes, steps, kind, true);
            let mut expected = vec![0.; b.len];
            let mut actual = vec![0.; b.len];
            let mut costs = [vec![], vec![]];
            for turn in 0..23 {
                for order in 0..2 {
                    let i = (turn + order) % 2;
                    let start = Instant::now();
                    if i == 0 {
                        b.scalar(0.97, 0.85, &mut expected).unwrap();
                    } else {
                        b.write_compensated(0.97, 0.85, &mut actual).unwrap();
                    }
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    if turn >= 2 {
                        costs[i].push(ms);
                    }
                }
                assert!(
                    expected
                        .iter()
                        .zip(&actual)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
            let [old, new] = costs.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            });
            println!(
                "paired {steps}x{lanes} {kind:?} scalar={old:.4} fast={new:.4} gain={:.2}",
                old / new
            );
        }
    }
}
