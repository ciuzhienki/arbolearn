//! Compare signed entries, conditional masses and the retained stream on two CPU architectures.
//! All inputs come from the integer generator. The test needs no saved weights.

#[path = "../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;

use arbolearn::rng::Rng;
use sampler::{Plan, behavior::Context};

fn main() {
    let top = u64::MAX;
    for (case, (n, low, high)) in [
        (1, 1, top),
        (4, 1, top),
        (19, 1, 1 + (1 << 60)),
        (32, 6_171_993, 45_605_201),
        (64, 2, 3),
        (257, top - 1, top),
        (361, 6_171_993, 45_605_201),
        (511, 1, 1024),
    ]
    .into_iter()
    .enumerate()
    {
        let actions = (0..n).collect::<Vec<_>>();
        for seed in 0..32 {
            let mut source = Rng::new(seed + 64 * case as u64);
            let mut p: Vec<_> = actions
                .iter()
                .map(|_| 1 + source.next_u64() % 1_000_000)
                .collect();
            if n == 19 {
                p.fill(1);
            } else if seed % 2 == 0 {
                let free = top - p.iter().sum::<u64>();
                p[source.index(n).unwrap()] += free;
            }
            let total = p.iter().sum::<u64>();
            let student: Vec<_> = p.iter().map(|&z| z as f64 / total as f64).collect();
            let mut rng = Rng::new(seed);
            let mut next = || rng.next_u64();
            let plan = Plan::draw(&p, low, high, 4, &mut next).unwrap();
            let ids = plan.needs();
            let m = ids
                .iter()
                .map(|i| match i % 4 {
                    _ if n == 19 => high - 1,
                    0 => low,
                    1 => high,
                    _ => low + source.next_u64() % (high - low + 1),
                })
                .collect::<Vec<_>>();
            let q = ids
                .iter()
                .map(|_| ((source.next_u64() >> 32) as i32) as f64 / (1_u64 << 31) as f64)
                .collect::<Vec<_>>();
            let info = plan.training(&m, &q).unwrap();
            assert_eq!(info.value.to_bits(), plan.value(&m, &q).unwrap().to_bits());
            let gradient = info.logit_gradient(&p, &student).unwrap();
            assert!(gradient.iter().sum::<f64>().abs() < 1e-11);
            let context = Context::new(&actions, &plan, &m).unwrap();
            print!(
                "{case} {seed} {:016x} {:016x}",
                info.value.to_bits(),
                info.factor().to_bits()
            );
            let mut sum = 0.;
            for (i, mass) in info.replacements() {
                let scaled = context.mixed(&i, 0.75, 0.25 / n as f64).unwrap();
                sum += scaled;
                let plain = context.probability(&i).map_or(u64::MAX, f64::to_bits);
                print!(
                    " {i}:{:016x}:{:016x}:{plain:016x}:{:016x}",
                    mass.to_bits(),
                    gradient[i].to_bits(),
                    scaled.to_bits()
                );
            }
            assert!((sum + (n - ids.len()) as f64 * (0.25 / n as f64) - 1.).abs() < 1e-11);
            let wins = plan.finish(&m, &mut next).unwrap();
            println!(" {wins:?} {:?}", rng.state());
        }
    }
}
