//! Use the public call path of each linked library, including validation and allocation.

mod boundary;
use std::{
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};

#[derive(Debug)]
struct Input {
    counts: Vec<u64>,
    scores: Vec<u64>,
    high: u64,
    draws: usize,
    seed: u64,
}

#[derive(Debug, PartialEq)]
struct Snapshot {
    slots: Vec<usize>,
    winners: Vec<usize>,
    requested: [u64; 4],
    resolved: [u64; 4],
}

#[derive(Default)]
struct Stage {
    setup: u128,
    plan: u128,
    score: u128,
    finish: u128,
    block: u128,
}

macro_rules! worker {
    ($name:ident, $lib:ident) => {
        mod $name {
            use super::{Input, Instant, Snapshot, Stage, black_box};
            use $lib::{rng::Rng, root::VisitSampler};

            pub fn audit(input: &Input, calls: usize) -> Vec<Snapshot> {
                let mut prior: VisitSampler = input.counts.iter().copied().collect();
                let intact = prior.clone();
                let mut rng = Rng::new(input.seed);
                let result = (0..calls)
                    .map(|_| {
                        let plan = prior
                            .posterior(input.draws, 1..=input.high, &mut rng)
                            .unwrap();
                        let slots = plan.slots().to_vec();
                        let requested = rng.state();
                        let replies = slots.iter().map(|&i| input.scores[i]).collect::<Vec<_>>();
                        let winners = plan.finish(&replies, &mut rng).unwrap();
                        Snapshot {
                            slots,
                            winners,
                            requested,
                            resolved: rng.state(),
                        }
                    })
                    .collect();
                assert_eq!(prior, intact);
                result
            }

            #[inline(never)]
            pub fn run(input: &Input, calls: usize, end: [u64; 4]) -> Stage {
                let mut times = Stage::default();
                let setup = Instant::now();
                let mut prior: VisitSampler = input.counts.iter().copied().collect();
                times.setup = setup.elapsed().as_nanos();
                let intact = prior.clone();
                let mut rng = Rng::new(input.seed);
                let begin = Instant::now();
                for _ in 0..calls {
                    let plan = prior
                        .posterior(input.draws, 1..=input.high, &mut rng)
                        .unwrap();
                    let replies = plan
                        .slots()
                        .iter()
                        .map(|&i| input.scores[i])
                        .collect::<Vec<_>>();
                    let winners = plan.finish(&replies, &mut rng).unwrap();
                    black_box(&winners);
                }
                times.block = begin.elapsed().as_nanos();
                assert_eq!(rng.state(), end);
                assert_eq!(prior, intact);
                // A separate pass measures components. Never add these clocks to the full call.
                let mut rng = Rng::new(input.seed);
                for _ in 0..calls {
                    let begin = Instant::now();
                    let plan = prior
                        .posterior(input.draws, 1..=input.high, &mut rng)
                        .unwrap();
                    times.plan += begin.elapsed().as_nanos();
                    let begin = Instant::now();
                    let replies = plan
                        .slots()
                        .iter()
                        .map(|&i| input.scores[i])
                        .collect::<Vec<_>>();
                    times.score += begin.elapsed().as_nanos();
                    let begin = Instant::now();
                    let winners = plan.finish(&replies, &mut rng).unwrap();
                    black_box(&winners);
                    times.finish += begin.elapsed().as_nanos();
                }
                assert_eq!(rng.state(), end);
                assert_eq!(prior, intact);
                times
            }
        }
    };
}

worker!(old, base);
worker!(next, both);
#[cfg(development)]
worker!(plan_only, plan);
#[cfg(development)]
worker!(finish_only, finish);
#[cfg(development)]
worker!(binary, array);

struct Arm {
    name: &'static str,
    audit: fn(&Input, usize) -> Vec<Snapshot>,
    run: fn(&Input, usize, [u64; 4]) -> Stage,
}

// Case, slots, draws and operations per block.
const CASES: [(&str, usize, usize, usize); 12] = [
    ("short", 32, 16384, 12),
    ("menu", 256, 16384, 12),
    ("large", 4096, 16384, 8),
    ("peak", 4096, 16384, 16),
    ("wide", 255, 16384, 8),
    ("buffer", 65536, 16384, 2),
    ("few", 256, 4, 4096),
    ("few_large", 4096, 4, 4096),
    ("equal", 256, 256, 128),
    ("equal_large", 4096, 4096, 8),
    ("floor", 4096, 16384, 12),
    ("sharp", 256, 4, 128),
];

fn task(seed: u64, case: &str, n: usize, draws: usize) -> Input {
    let mut rng = base::rng::Rng::new(seed);
    let mut counts = (0..n).map(|_| rng.next_u64() % 31).collect::<Vec<_>>();
    if case == "peak" {
        counts[n / 2] = 1 << 46;
    } else if case == "wide" {
        counts
            .iter_mut()
            .for_each(|x| *x = rng.next_u64() | (1 << 63));
    }
    let high = if case == "sharp" { 65536 } else { 8 };
    let scores = (0..n)
        .map(|_| {
            if case == "floor" {
                1
            } else {
                1 + rng.next_u64() % high
            }
        })
        .collect();
    Input {
        counts,
        scores,
        draws,
        high,
        seed: rng.next_u64(),
    }
}

fn matches(input: &Input, arms: &[Arm], calls: usize) -> (usize, u64, [u64; 4]) {
    let steps = (arms[0].audit)(input, calls);
    for arm in &arms[1..] {
        let alternative = (arm.audit)(input, calls);
        assert_eq!(alternative.len(), steps.len());
        for (j, (x, y)) in steps.iter().zip(alternative.iter()).enumerate() {
            assert_eq!(x, y, "{} call {j}", arm.name);
        }
    }
    let d = steps.iter().map(|x| x.slots.len()).sum();
    let mut hash = 0u64;
    for s in &steps {
        let values = s.slots.iter().chain(&s.winners).map(|&v| v as u64);
        for v in values.chain(s.requested).chain(s.resolved) {
            hash = hash.rotate_left(9).wrapping_add(v);
        }
    }
    (d, hash, steps.last().unwrap().resolved)
}

fn main() {
    let arms = [
        Arm {
            name: "base",
            audit: old::audit,
            run: old::run,
        },
        Arm {
            name: "both",
            audit: next::audit,
            run: next::run,
        },
        #[cfg(development)]
        Arm {
            name: "plan",
            audit: plan_only::audit,
            run: plan_only::run,
        },
        #[cfg(development)]
        Arm {
            name: "finish",
            audit: finish_only::audit,
            run: finish_only::run,
        },
        #[cfg(development)]
        Arm {
            name: "array",
            audit: binary::audit,
            run: binary::run,
        },
    ];
    if std::env::args().nth(1).as_deref() == Some("boundary") {
        return boundary::run(&arms);
    }
    let rounds = if cfg!(development) { 2 } else { 4 };
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let seed = line.unwrap().parse::<u64>().unwrap();
        for (j, (case, n, k, calls)) in CASES.into_iter().enumerate() {
            let input = task(seed, case, n, k);
            let (d, hash, final_state) = matches(&input, &arms, calls);
            let mut order = (0..arms.len()).collect::<Vec<_>>();
            let offset = (i + j) % arms.len();
            order.rotate_left(offset);
            for b in 0..=rounds {
                if b != 0 {
                    order.reverse();
                }
                for &position in &order {
                    let arm = &arms[position];
                    let Stage {
                        setup,
                        plan,
                        score,
                        finish,
                        block,
                    } = (arm.run)(black_box(&input), calls, final_state);
                    println!(
                        "{i} {case} {n} {k} {calls} {d} {hash} {b} {} {setup} {plan} {score} {finish} {block}",
                        arm.name
                    );
                }
            }
        }
    }
}
