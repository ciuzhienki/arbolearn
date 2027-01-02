//! Compare two builds of the public search on exactly the same request streams.

use std::hint::black_box;
use std::time::Instant;

mod original {
    use super::*;
    use control as api;
    include!("tree.rs");
}
mod revised {
    use super::*;
    use proposal as api;
    include!("tree.rs");
}

#[derive(Clone, Copy, Debug)]
struct Plan {
    width: u32,
    visits: u32,
    packet: u32,
    case: &'static str,
}

const PLANS: [(u32, u32, u32, &str); 14] = [
    (4, 8, 1, "drawn"),
    (16, 8, 1, "drawn"),
    (16, 16, 1, "drawn"),
    (16, 32, 1, "drawn"),
    (64, 16, 1, "drawn"),
    (64, 32, 1, "drawn"),
    (256, 16, 1, "drawn"),
    (16, 128, 1, "drawn"),
    (16, 16, 1, "uniform"),
    (64, 16, 1, "masked"),
    (16, 16, 1, "reuse"),
    (16, 16, 1, "gumbel"),
    (16, 16, 8, "drawn"),
    (16, 32, 4, "drawn"),
];

fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

type Run = fn(Plan, u64, &mut Vec<u64>) -> u32;

fn time(run: Run, plan: Plan, offset: u64, count: u64) -> (u128, u64) {
    let mut unused = Vec::new();
    let start = Instant::now();
    let mut sum = 0;
    for i in 0..count {
        let seed = mix(offset + i);
        let action = black_box(run(black_box(plan), seed, &mut unused));
        sum = mix(sum ^ u64::from(action) ^ seed);
    }
    (start.elapsed().as_nanos(), sum)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap();
    let base: u64 = args.next().unwrap().parse().unwrap();
    let count: u64 = args.next().unwrap().parse().unwrap();
    let blocks: u64 = args.next().unwrap().parse().unwrap();
    assert!(count > 0 && blocks > 0 && args.next().is_none());
    assert!(matches!(mode.as_str(), "audit" | "clock" | "sham"));
    let control = original::run::<false> as Run;
    let changed = if mode == "sham" {
        control
    } else {
        revised::run::<false>
    };

    for block in 0..blocks {
        // Mix the order of rows so a slow period does not always hit one case.
        let mut rows: Vec<usize> = (0..PLANS.len()).collect();
        rows.sort_by_key(|&r| mix(base ^ (block << 16) ^ r as u64));
        for r in rows {
            let (width, visits, packet, case) = PLANS[r];
            let plan = Plan {
                width,
                visits,
                packet,
                case,
            };
            let offset = base + (block * PLANS.len() as u64 + r as u64) * count;
            if mode == "audit" {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                let mut sum = 0;
                let mut words = 0;
                for i in 0..count {
                    let seed = mix(offset + i);
                    let left = original::run::<true>(plan, seed, &mut a);
                    let right = revised::run::<true>(plan, seed, &mut b);
                    assert_eq!(left, right, "{plan:?} {seed}");
                    assert!(!a.is_empty() && a == b, "transcript {plan:?} {seed}");
                    words += a.len();
                    sum = a.iter().fold(sum, |v, x| mix(v ^ x));
                    a.clear();
                    b.clear();
                }
                println!("{r}\t{block}\t{offset}\t{count}\t{words}\t{sum}");
                continue;
            }
            let order = mix(offset ^ 0x2019_1247_9713_1213) & 1;
            let (a, b) = if order == 0 {
                (control, changed)
            } else {
                (changed, control)
            };
            // Warm both paths outside the timing windows.
            let _ = time(a, plan, offset, 8);
            let _ = time(b, plan, offset, 8);
            let results = [a, b, b, a].map(|f| time(f, plan, offset, count));
            let sum = results[0].1;
            assert!(results.iter().all(|x| x.1 == sum));
            let [x, y, z, w] = results.map(|x| x.0);
            println!("{r}\t{block}\t{offset}\t{count}\t{order}\t{x}\t{y}\t{z}\t{w}\t{sum}");
        }
    }
}
