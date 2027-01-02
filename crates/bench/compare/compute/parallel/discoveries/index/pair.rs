//! The two implementations run in one process. Preserve every draw and every replay field.

use arbolearn::rng::Rng;
use std::{env, hint::black_box, num::NonZeroU64, time::Instant};

const DRAWS: usize = 16384;
const UPDATES: usize = 256;
const BATCH: usize = 32;

#[derive(Debug, PartialEq)]
struct Draws {
    actions: Vec<usize>,
    state: [u64; 4],
}

#[derive(Debug, PartialEq)]
struct Replay {
    samples: Vec<[u64; 4]>,
    entries: Vec<(u64, u64)>,
    completed: u64,
}

macro_rules! run {
    ($module:ident, $library:ident) => {
        mod $module {
            use super::{BATCH, DRAWS, Draws, Instant, NonZeroU64, Replay, UPDATES, black_box};
            use $library::{
                rl::training::{PrioritizedTrainer, ReplayConfig},
                rng::Rng,
                root::VisitSampler,
            };

            pub fn draws(p: &[u64], seed: u64) -> (u128, Draws) {
                let prior: VisitSampler = p.iter().copied().collect();
                let mut rng = Rng::new(seed);
                let mut actions = Vec::with_capacity(DRAWS);
                let begin = Instant::now();
                for _ in 0..DRAWS {
                    actions.push(black_box(&prior).draw(&mut rng).unwrap());
                }
                let time = begin.elapsed().as_nanos();
                (
                    time,
                    Draws {
                        actions,
                        state: rng.state(),
                    },
                )
            }

            pub fn replay(p: &[u64], seed: u64) -> (u128, Replay) {
                let capacity = 4096;
                let config = ReplayConfig {
                    capacity,
                    warmup: capacity,
                    every: capacity,
                    updates: UPDATES,
                    batch_size: BATCH,
                };
                let mut trainer = PrioritizedTrainer::new(config, seed).unwrap();
                for (i, &n) in p.iter().enumerate() {
                    trainer.push(i as u64, NonZeroU64::new(n).unwrap());
                }
                assert_eq!(trainer.pending(), UPDATES as u64);
                let mut samples = Vec::with_capacity(UPDATES * BATCH);
                let begin = Instant::now();
                for step in 0..UPDATES {
                    trainer
                        .update(|items, next| {
                            for (item, mass) in items.iter().zip(next) {
                                samples.push([
                                    *item.row,
                                    item.index as u64,
                                    item.probability.to_bits(),
                                    item.uniform_weight.to_bits(),
                                ]);
                                let x = (*item.row ^ step as u64) % 251 + 1;
                                *mass = NonZeroU64::new(x).unwrap();
                            }
                            Ok::<_, ()>(())
                        })
                        .unwrap()
                        .unwrap();
                }
                let time = begin.elapsed().as_nanos();
                assert_eq!(trainer.pending(), 0);
                assert_eq!(samples.len(), UPDATES * BATCH);
                let entries = trainer.entries().map(|(&i, n)| (i, n.get())).collect();
                (
                    time,
                    Replay {
                        samples,
                        entries,
                        completed: trainer.completed(),
                    },
                )
            }
        }
    };
}

run!(base, original);
run!(next, arbolearn);

fn signature(values: impl Iterator<Item = u64>) -> u64 {
    values.fold(0_u64, |h, x| h.rotate_left(11).wrapping_add(x))
}

fn compare<T: PartialEq + std::fmt::Debug>(
    old: impl Fn() -> (u128, T),
    new: impl Fn() -> (u128, T),
    coin: u64,
) -> (T, Vec<u128>) {
    let (_, reference) = old();
    let (_, first) = new();
    assert_eq!(reference, first);
    let mut times = Vec::new();
    for round in 0..2 {
        for direction in 0..2 {
            let reverse = ((coin >> round) & 1) ^ direction != 0;
            let (a, b) = if reverse {
                let later = new();
                (old(), later)
            } else {
                (old(), new())
            };
            assert_eq!(reference, a.1);
            assert_eq!(reference, b.1);
            times.extend([a.0, b.0]);
        }
    }
    (reference, times)
}

fn job(seed: u64) {
    let mut random = Rng::new(seed);
    let mut cases = [
        ("Short", 32),
        ("Menu", 256),
        ("Replay", 5119),
        ("Wide", 255),
        ("Large", 4096),
        ("Buffer", 65536),
        ("Peak", 4096),
    ];
    random.shuffle(&mut cases);
    for (name, n) in cases {
        let stream = random.next_u64();
        let coin = random.next_u64() & 3;
        let mut counts: Vec<u64> = (0..n)
            .map(|_| {
                let x = random.next_u64();
                match name {
                    "Wide" => x | (1 << 63),
                    "Replay" => 1 + x % 251,
                    _ => x % 31,
                }
            })
            .collect();
        if name == "Peak" {
            counts[n / 3] = 1 << 46;
        }
        let (receipt, times, length) = if name == "Replay" {
            let (out, times) = compare(
                || base::replay(&counts, stream),
                || next::replay(&counts, stream),
                coin,
            );
            let receipt = signature(
                out.samples
                    .iter()
                    .flatten()
                    .copied()
                    .chain(out.entries.iter().flat_map(|&(i, p)| [i, p]))
                    .chain([out.completed]),
            );
            (receipt, times, UPDATES * BATCH)
        } else {
            let (out, times) = compare(
                || base::draws(&counts, stream),
                || next::draws(&counts, stream),
                coin,
            );
            let receipt = signature(out.actions.iter().map(|&v| v as u64).chain(out.state));
            (receipt, times, DRAWS)
        };
        print!("{seed} {name} {n} {length} {stream} {coin} {receipt:016x}");
        for ns in times {
            print!(" {ns}");
        }
        println!();
    }
}

mod portable;

fn main() {
    if env::args().nth(1).as_deref() == Some("--portable") {
        portable::probes();
        return;
    }
    for text in env::args().skip(1) {
        job(text.parse().unwrap());
    }
}
