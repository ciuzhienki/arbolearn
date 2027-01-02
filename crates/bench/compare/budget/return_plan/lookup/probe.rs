// prepare.py inserts the plan types and query methods at the three markers.
use std::{hint::black_box, num::NonZeroUsize, time::Instant};

// @types

impl ReturnPlan {
    // @weights

    pub fn original(&self, depth: NonZeroUsize) -> Lambda {
        let mut stop = 0.;
        let mut later = 0.;
        for (n, mass) in self.weights() {
            if n == depth.get() {
                stop = mass;
            } else if n > depth.get() {
                later += mass;
            }
        }
        Lambda(if later > 0. {
            later / (stop + later)
        } else {
            0.
        })
    }

    // @queries
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn random(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn sample(limit: usize, mode: usize, seed: &mut u64) -> ReturnPlan {
    let limit = nz(limit);
    let mut weights: Vec<f64> = horizons(limit)
        .enumerate()
        .map(|(i, n)| match mode {
            0 => 1.,
            1 => f64::from(i == 0),
            2 => f64::from(n == limit.get()),
            3 => f64::from(i % 3 == 0),
            4 => f64::from(n <= 8),
            5 => {
                if i == 0 {
                    1.
                } else if i % 2 == 1 {
                    0.
                } else {
                    f64::from_bits(1)
                }
            }
            6 => {
                if n == limit.get() {
                    1.
                } else {
                    -0.
                }
            }
            7 => {
                if i == 0 || n == limit.get() {
                    1.
                } else {
                    0.
                }
            }
            _ => {
                let r = random(seed);
                if i != 0 && r % 4 == 0 {
                    0.
                } else if mode % 2 == 0 {
                    f64::from_bits(1 + r % (1_f64.to_bits() - 1))
                } else {
                    r as f64 / u64::MAX as f64
                }
            }
        })
        .collect();
    let total = weights.iter().sum::<f64>();
    for w in &mut weights {
        *w /= total;
    }
    ReturnPlan {
        limit,
        best: NonZeroUsize::MIN,
        weights,
    }
}

fn check() {
    let mut limits: Vec<usize> = (1..=130)
        .chain((0..usize::BITS).flat_map(|shift| {
            let n = 1usize << shift;
            [n.saturating_sub(1).max(1), n, n + 1]
        }))
        .chain([usize::MAX - 1, usize::MAX])
        .collect();
    limits.sort_unstable();
    limits.dedup();
    let mut seed = 589_301;
    let mut checked = 0_u64;
    for &n in &limits {
        let mut probes = limits.clone();
        probes.extend([n.saturating_sub(1).max(1), n, n.saturating_add(1)]);
        for _ in 0..16 {
            probes.push(1 + random(&mut seed) as usize % n);
        }
        for mode in 0..48 {
            let p = sample(n, mode, &mut seed);
            for d in probes.iter().copied().map(nz) {
                let expected = p.original(d).0.to_bits();
                assert_eq!(p.lambda(d).0.to_bits(), expected, "sparse {d} {p:?}");
                assert_eq!(p.suffix(d).0.to_bits(), expected, "suffix {d} {p:?}");
                checked += 1;
            }
        }
    }
    println!(
        "{} limits, 48 mass patterns each, {} bit-for-bit checks per candidate",
        limits.len(),
        checked
    );
}

macro_rules! runner {
    ($name:ident, $method:ident) => {
        #[inline(never)]
        fn $name(p: &ReturnPlan, depths: &[NonZeroUsize], rounds: usize) -> f64 {
            let mut total = 0.;
            for _ in 0..rounds {
                let p = black_box(p);
                for &d in black_box(depths) {
                    total += p.$method(d).0;
                }
            }
            black_box(total)
        }
    };
}
runner!(old, original);
runner!(new, lambda);
runner!(sum, suffix);

fn bench(rounds: usize, pairs: usize) {
    let cases = [
        ("one", 1, 1, 1),
        ("two", 2, 0, 2),
        ("four", 4, 0, 4),
        ("seven", 7, 7, 7),
        ("thirteen", 13, 0, 13),
        ("shallow", 128, 0, 4),
        ("mixed", 128, 3, 16),
        ("interior", 128, 0, 128),
        ("inactive", 128, 4, 8),
        ("terminal", 128, 2, 128),
        ("huge", usize::MAX, 0, 128),
        ("huge_inactive", usize::MAX, 4, 8),
    ];
    let mut seed = 589_301;
    let mut workloads = Vec::new();
    for (name, limit, mode, n) in cases {
        let plan = sample(limit, mode, &mut seed);
        let depths = (0..4096)
            .map(|_| nz(1 + random(&mut seed) as usize % n))
            .collect::<Vec<_>>();
        let baseline = old(&plan, &depths, 2);
        assert_eq!(baseline.to_bits(), new(&plan, &depths, 2).to_bits());
        assert_eq!(baseline.to_bits(), sum(&plan, &depths, 2).to_bits());
        workloads.push((name, plan, depths));
    }
    println!("case,pair,arm,position,ns,lookups");
    let runner = [
        old as fn(&ReturnPlan, &[NonZeroUsize], usize) -> f64,
        new,
        old,
        sum,
    ];
    let labels = ["old", "new", "control", "suffix"];
    let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    for pair in 0..pairs {
        let start = random(&mut seed) as usize % workloads.len();
        for offset in 0..workloads.len() {
            let i = (start + offset) % workloads.len();
            let (name, plan, depths) = &workloads[i];
            let mut ns = [0u128; 4];
            let mut checks = [0u64; 4];
            let order = orders[(pair + i) % 4];
            for (position, arm) in order.into_iter().enumerate() {
                let run = runner[arm];
                let t = Instant::now();
                let total = run(plan, depths, rounds);
                ns[position] = t.elapsed().as_nanos();
                checks[arm] = total.to_bits();
            }
            assert!(checks.iter().all(|&x| x == checks[0]));
            for (position, arm) in order.into_iter().enumerate() {
                println!(
                    "{name},{pair},{},{position},{},{}",
                    labels[arm],
                    ns[position],
                    rounds * depths.len()
                );
            }
        }
    }
}
fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        None => check(),
        Some("time") => bench(
            args.next().unwrap().parse().unwrap(),
            args.next().unwrap().parse().unwrap(),
        ),
        _ => panic!(),
    }
}
