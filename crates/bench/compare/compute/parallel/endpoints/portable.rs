//! Generate the input locally on each architecture. No archived menus.

#[path = "../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;

use arbolearn::rng::Rng;
use sampler::Plan;

fn main() {
    let top = u64::MAX;
    for (kind, (n, low, high)) in [
        (1, 1, top),
        (2, 2, 4),
        (3, 3, 10),
        (7, 1, 7),
        (15, top - 1, top),
        (32, 6_171_993, 45_605_201),
        (63, 1, top),
        (128, 12, 13),
        (361, 6_171_993, 45_605_201),
        (513, 1, 2048),
    ]
    .into_iter()
    .enumerate()
    {
        for seed in 0..32 {
            let mut input = Rng::new(seed + 256 * kind as u64);
            let mut prior: Vec<_> = (0..n).map(|_| 1 + input.next_u64() % 1_000_000).collect();
            if seed % 3 == 1 {
                let leftover = top - prior.iter().sum::<u64>();
                let i = input.index(n).unwrap();
                prior[i] += leftover;
            }
            let m: Vec<_> = (0..n)
                .map(|i| match i % 4 {
                    0 => low,
                    1 => high,
                    _ => low + input.next_u64() % (high - low + 1),
                })
                .collect();
            let q: Vec<_> = (0..n)
                .map(|_| ((input.next_u64() >> 32) as i32) as f64 / (1u64 << 31) as f64)
                .collect();
            let mut stream = Rng::new(seed);
            let mut next = || stream.next_u64();
            let plan = Plan::draw(&prior, low, high, 4, &mut next).unwrap();
            let paid = plan.needs().to_vec();
            let multipliers: Vec<_> = paid.iter().map(|&i| m[i]).collect();
            let scores: Vec<_> = paid.iter().map(|&i| q[i]).collect();
            let value = plan.value(&multipliers, &scores).unwrap();
            assert!(value >= scores.iter().copied().reduce(f64::min).unwrap());
            assert!(value <= scores.iter().copied().reduce(f64::max).unwrap());
            print!(
                "{kind} {seed} {:016x} {paid:?} {:?}",
                value.to_bits(),
                plan.lists()
            );
            let slots = plan.finish(&multipliers, &mut next).unwrap();
            for i in slots {
                print!(" {} {:016x}", paid[i], scores[i].to_bits());
            }
            println!(" {:?}", stream.state());
        }
    }
}
