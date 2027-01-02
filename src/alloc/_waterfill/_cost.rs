//! Time the same marginal rules with a rotating edge order to vary score ties.

use super::Waterfill;
use std::{hint::black_box, time::Instant};

fn measure<const INVERSE: bool>(width: usize, k: u32) {
    let mut s = Waterfill::new();
    let offsets: Vec<f64> = (0..width)
        .map(|i| ((i * 7 + 19) % 23) as f64 / 32.)
        .collect();
    let calls = (200_000 / ((width + k as usize).max(4))).max(12);
    let mut out = vec![0; width];
    let start = Instant::now();
    let mut checksum = 0;
    for round in 0..calls {
        out.fill(0);
        let t = black_box(round % width);
        s.assign(black_box(&mut out), k, |edge, count| {
            let prior = offsets[(t + edge) % width];
            if INVERSE {
                prior / (1. + f64::from(count))
            } else {
                prior - f64::from(count)
            }
        });
        checksum += u64::from(black_box(&out)[t]);
    }
    let elapsed = start.elapsed().as_nanos();
    assert_eq!(out.iter().map(|&n| u64::from(n)).sum::<u64>(), u64::from(k));
    println!(
        "{} {} {} {} {} {}",
        u8::from(INVERSE),
        width,
        k,
        calls,
        checksum,
        elapsed
    );
}
/// Each row gives the rule (0 for deficit and 1 for inverse count), width, packet size, calls, checksum, and elapsed nanoseconds.
#[test]
#[ignore = "time the allocator in release builds"]
fn allocation_cost_by_width() {
    for width in [2, 3, 5, 12, 64, 512] {
        for k in [2, 4, 8, 16, 32, 128, 1024] {
            measure::<false>(width, k);
            measure::<true>(width, k);
        }
    }
}
