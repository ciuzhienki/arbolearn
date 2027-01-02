//! Exercise both sides of the amortization threshold using the full paired call.
use super::{Arm, matches, task};
use std::hint::black_box;

const ROWS: [usize; 14] = [
    15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1024, 4096,
];
const OPTIONS: [&str; 6] = ["ordinary", "ones", "peak", "sparse", "wide", "floor"];

pub(super) fn run(arms: &[Arm]) {
    assert_eq!(arms.len(), 2);
    for seed in 41..45u64 {
        for n in ROWS {
            for k in [4, 2 * n - 1, 2 * n, 2 * n + 1, 4 * n, 16 * n] {
                let cases = if k == 4 { &["sharp"][..] } else { &OPTIONS };
                let calls = 8192usize.div_ceil(k);
                for &name in cases {
                    let mut input = task(seed, name, n, k);
                    match name {
                        "ones" => input.counts.fill(1),
                        "sparse" => {
                            for (i, c) in input.counts.iter_mut().enumerate() {
                                *c = if i % 64 == 7 { 1 + *c } else { 0 }
                            }
                        }
                        _ => {}
                    }
                    let (d, hash, end) = matches(&input, arms, calls);
                    let mut order = [0, 1];
                    if (seed as usize + n + k) % 2 != 0 {
                        order.reverse();
                    }
                    let mut times = [0u128; 2];
                    for b in 0..3 {
                        for a in order {
                            let sample = (arms[a].run)(black_box(&input), calls, end);
                            if b != 0 {
                                times[a] += sample.block;
                            }
                        }
                        order.reverse();
                    }
                    println!(
                        "{seed} {name} {n} {k} {calls} {d} {hash} {} {}",
                        times[0], times[1]
                    );
                }
            }
        }
    }
}
