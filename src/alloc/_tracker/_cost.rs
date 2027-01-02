//! Isolate bulk deficit tracking from policy construction and inference.

use super::{Waterfill, track, track_threshold};
use std::{hint::black_box, time::Instant};

fn measure(
    method: &str,
    shape: &str,
    d: &[f64],
    k: u32,
    mut run: impl FnMut(&mut Waterfill, &[f64], u32, &mut [u32]),
) -> Vec<u32> {
    let mut work = Waterfill::new();
    let mut out = vec![0; d.len()];
    run(&mut work, d, k, &mut out);
    let mut calls = 1;
    let nanos = loop {
        let start = Instant::now();
        for _ in 0..calls {
            out.fill(0);
            run(&mut work, black_box(d), black_box(k), black_box(&mut out));
            black_box(&out);
        }
        let elapsed = start.elapsed().as_nanos();
        if elapsed >= 2_000_000 || calls >= 1 << 16 {
            break elapsed;
        }
        calls *= 2;
    };
    assert_eq!(out.iter().map(|&n| u64::from(n)).sum::<u64>(), u64::from(k));
    let checksum = out
        .iter()
        .fold(0u64, |h, &n| h.rotate_left(7) ^ u64::from(n));
    println!(
        "tracker,{method},{shape},{},{k},{calls},{nanos},{checksum}",
        d.len()
    );
    out
}

/// Each row gives the method, distribution, edge count, packet size,
/// repetitions, total elapsed nanoseconds, and final allocation checksum.
#[test]
#[ignore = "time deficit tracking in release builds"]
fn tracking_cost() {
    for width in [3, 17, 129] {
        let unit = width as u32;
        for k in [unit - 1, 64 * unit, 4096 * unit, u32::MAX] {
            for shape in ["tied", "mixed"] {
                let d: Vec<_> = (0..width)
                    .map(|i| match shape {
                        "tied" => 0.,
                        _ => ((i * 19 + 11) % 29) as f64 / 8. - (i % 7) as f64,
                    })
                    .collect();
                let dense = measure("dense", shape, &d, k, track);
                let level = measure("level", shape, &d, k, track_threshold);
                let sparse = measure("sparse", shape, &d, k, |work, d, k, out| {
                    work.track_sparse(d.iter().copied().enumerate().rev(), k, |i, n| out[i] = n);
                });
                assert_eq!(dense, level);
                assert_eq!(dense, sparse);
            }
        }
    }
}
