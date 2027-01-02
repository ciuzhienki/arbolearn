//! Isolate setup and same-rank inversion before timing complete requests.

mod guide;
use arbolearn::{rng::Rng, root::VisitSampler};
use guide::{Bands, Guide};
use std::{hint::black_box, time::Instant};

const CASES: [(&str, usize); 9] = [
    ("short", 32),
    ("menu", 256),
    ("large", 4096),
    ("buffer", 65536),
    ("peak", 4096),
    ("wide", 255),
    ("sparse", 4096),
    ("long", 4096),
    ("prefix", 4096),
];

fn counts(case: &str, n: usize, rng: &mut Rng) -> Vec<u64> {
    let mut p: Vec<_> = (0..n).map(|_| rng.next_u64() % 31).collect();
    match case {
        "peak" => p[n / 2] = 1 << 46,
        "wide" => p
            .iter_mut()
            .for_each(|v| *v = rng.next_u64() | (1u64 << 63)),
        "sparse" => p
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| i % 64 != 7)
            .for_each(|(_, v)| *v = 0),
        "long" => p
            .iter_mut()
            .for_each(|v| *v = (1u64 << (rng.next_u64() % 59)) | *v),
        "prefix" => {
            p.fill(1);
            p[n - 1] = u64::MAX;
        }
        _ => {}
    }
    p
}

fn queries(rng: &mut Rng, limit: u128) -> Vec<u128> {
    let mask = u128::MAX >> (limit - 1).leading_zeros();
    (0..16384)
        .map(|_| {
            loop {
                let rank = ((u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64())) & mask;
                if rank < limit {
                    break rank;
                }
            }
        })
        .collect()
}

fn measure<T>(
    method: &str,
    n: usize,
    make: impl Fn() -> T,
    bytes: impl Fn(&T) -> usize,
    select: impl Fn(&T, u128) -> usize,
    ranks: &[u128],
    expected: &[usize],
) {
    let mut out = vec![0; ranks.len()];
    let start = Instant::now();
    let table = make();
    let cold_setup = start.elapsed().as_nanos();
    let mut sample = |data: &T| {
        let begin = Instant::now();
        let data = black_box(data);
        for (&r, y) in ranks.iter().zip(out.iter_mut()) {
            *y = select(data, r);
        }
        let elapsed = begin.elapsed().as_nanos();
        assert_eq!(out, expected);
        elapsed
    };
    let cold = sample(&table);
    let loops = (65536 / n).max(2);
    let begin = Instant::now();
    for _ in 0..loops {
        drop(black_box(make()));
    }
    let warm_setup = begin.elapsed().as_nanos() / loops as u128;
    let warm = std::array::from_fn::<_, 4, _>(|_| sample(&table));
    println!(
        "{method} {} {cold_setup} {warm_setup} {cold} {} {} {} {}",
        bytes(&table),
        warm[0],
        warm[1],
        warm[2],
        warm[3]
    );
}

fn menu(p: &[u64]) -> Vec<u128> {
    let mut s = 0u128;
    p.iter()
        .map(|&v| {
            s += u128::from(v);
            s
        })
        .collect()
}

fn main() {
    for seed in 41..49 {
        for (case, n) in CASES {
            let mut rng = Rng::new(seed);
            let p = counts(case, n, &mut rng);
            let ends = menu(&p);
            let limit = if case == "prefix" {
                n as u128 - 1
            } else {
                ends[n - 1]
            };
            let ranks = queries(&mut rng, limit);
            let exact: Vec<_> = ranks
                .iter()
                .map(|&r| ends.partition_point(|&e| e <= r))
                .collect();
            let hash = exact
                .iter()
                .fold(0u64, |v, &x| v.rotate_left(9).wrapping_add(x as u64));
            let counts = black_box(p.as_slice());
            let mut arms = [0, 1, 2, 3, 4];
            for a in (1..arms.len()).rev() {
                arms.swap(a, (rng.next_u64() % (a + 1) as u64) as usize);
            }
            for arm in arms {
                if arm == 4 && ends[n - 1] > u128::from(u64::MAX) {
                    continue;
                }
                print!("{case} {seed} {hash} ");
                match arm {
                    0 => measure(
                        "prior",
                        n,
                        || counts.iter().copied().collect::<VisitSampler>(),
                        |table| size_of_val(table) + 16 * n,
                        |table, r| table.select(r).unwrap(),
                        &ranks,
                        &exact,
                    ),
                    1 => measure(
                        "array",
                        n,
                        || menu(counts),
                        |v| size_of_val(v) + v.capacity() * 16,
                        |v, r| v.partition_point(|&e| e <= r),
                        &ranks,
                        &exact,
                    ),
                    2 => measure(
                        "flat",
                        n,
                        || {
                            let v = menu(counts);
                            let g = Guide::new(&v);
                            (v, g)
                        },
                        |(v, g)| size_of_val(v) + v.capacity() * 16 + g.bytes(),
                        |(v, g), r| g.select(v, r),
                        &ranks,
                        &exact,
                    ),
                    3 => measure(
                        "bands",
                        n,
                        || {
                            let v = menu(counts);
                            let g = Bands::new(&v);
                            (v, g)
                        },
                        |(v, g)| size_of_val(v) + v.capacity() * 16 + g.bytes(),
                        |(v, g), r| g.select(v, r),
                        &ranks,
                        &exact,
                    ),
                    4 => measure(
                        "narrow",
                        n,
                        || {
                            let mut total = 0u64;
                            counts
                                .iter()
                                .map(|&v| {
                                    total += v;
                                    total
                                })
                                .collect::<Vec<_>>()
                        },
                        |v| size_of_val(v) + v.capacity() * 8,
                        |v, r| v.partition_point(|&e| e <= r as u64),
                        &ranks,
                        &exact,
                    ),
                    _ => unreachable!(),
                }
            }
        }
    }
}
