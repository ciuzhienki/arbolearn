//! Replay identical episodes for each table with compilation inside deployment time.

use std::hint::black_box;
use std::io::{self, BufRead};
use std::time::Instant;

type Table = [u8; 18];
const ORIGINAL: u8 = 0;
const REPEAT: u8 = 1;
const RUN: u8 = 2;
const EMPTY: u8 = 255;

#[inline(never)]
fn compile(actions: &Table) -> Table {
    let mut plan = *actions;
    for i in (0..17).rev() {
        if plan[i] == 1 && matches!(plan[i + 1] % 4, 1 | 3) {
            plan[i] = plan[i + 1] + 4;
        }
    }
    plan
}

fn carry<const MODE: u8>(code: u8, here: u8, dest: u8) -> u8 {
    if code == 3 {
        3
    } else if MODE != ORIGINAL && matches!(code, 0 | 2) && dest == here {
        code
    } else if MODE == RUN && code >= 4 && dest == here + 1 {
        code - 4
    } else {
        EMPTY
    }
}

struct Environment {
    cutoff: u64,
    random: u64,
}

impl Environment {
    #[inline(never)]
    fn step(&mut self, s: u8, command: u8) -> (u8, bool) {
        self.random = self.random.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut v = self.random;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = v ^ (v >> 31);
        let event = match command {
            0 => (s + u8::from(u >= 12_297_829_382_473_034_410), false),
            2 => (s, false),
            1 | 3 if s >= 15 && u < self.cutoff => (0, true),
            1 | 3 => (s + 1, false),
            _ => unreachable!(),
        };
        // Keep successor checks necessary even when this simulator always advances.
        black_box(event)
    }
}

fn mark(digest: u64, action: u8, dest: u8, fall: bool) -> u64 {
    digest.rotate_left(11) ^ ((u64::from(action) << 7) | (u64::from(dest) << 1) | u64::from(fall))
}

#[inline(never)]
fn deploy<const MODE: u8>(raw: &Table, cutoff: u64, seed: u64, n: u64, mut digest: u64) -> u64 {
    let table = black_box(raw);
    let plan;
    let commands = if MODE == RUN {
        plan = black_box(compile(table));
        &plan
    } else {
        table
    };
    for i in 0..n {
        let mut world = Environment {
            cutoff,
            random: seed + i,
        };
        let (mut state, mut cached) = (0, EMPTY);
        let mut reward = 0i32;
        for step in 0..64 {
            let code = if cached == EMPTY {
                commands[state as usize]
            } else {
                cached
            };
            let a = if MODE == RUN && code >= 4 { 1 } else { code };
            let (dest, fall) = world.step(state, a);
            digest = mark(digest, a, dest, fall);
            reward -= 1 + 99 * i32::from(fall);
            if dest == 18 || step == 63 {
                break;
            }
            cached = if fall {
                EMPTY
            } else {
                carry::<MODE>(code, state, dest)
            };
            state = dest;
        }
        digest = digest.wrapping_add_signed(i64::from(reward));
    }
    black_box(digest)
}

struct Input {
    table: Table,
    cutoff: u64,
}

fn batch<const MODE: u8>(cases: &[Input], seed: u64, n: u64) -> u64 {
    let mut digest = 0;
    for (i, x) in cases.iter().enumerate() {
        let first = seed + 64 * i as u64;
        for group in 0..64 / n {
            digest = deploy::<MODE>(&x.table, x.cutoff, first + n * group, n, digest);
        }
    }
    digest
}

// Reconstruct the trajectory with an explicit skill flag and no continuation cache.
fn reference(cases: &[Input], seed: u64) -> (u64, [u64; 6]) {
    let mut digest = 0;
    let (mut reads, mut internal, mut slow, mut hits, mut fast) = (0, 0, 0, 0, 0);
    for (j, x) in cases.iter().enumerate() {
        for i in 0..64 {
            let mut world = Environment {
                cutoff: x.cutoff,
                random: seed + 64 * j as u64 + i,
            };
            let (mut s, mut active) = (0, false);
            let mut cost = 0;
            for turn in 0..64 {
                let a = if active { 3 } else { x.table[s as usize] };
                let (to, fall) = world.step(s, a);
                digest = mark(digest, a, to, fall);
                if active {
                    internal += 1;
                } else {
                    reads += 1;
                }
                cost += if fall { 100 } else { 1 };
                if to == 18 || turn == 63 {
                    break;
                }
                if !fall {
                    if matches!(a, 0 | 2) {
                        slow += 1;
                        hits += u64::from(s == to);
                    } else if a == 1 && matches!(x.table[to as usize], 1 | 3) {
                        assert_eq!(s + 1, to);
                        fast += 1;
                    }
                }
                active = a == 3 && !fall;
                s = to;
            }
            digest = digest.wrapping_sub(cost);
        }
    }
    (
        digest,
        [
            reads,
            reads - hits,
            reads - hits - fast,
            slow,
            slow + fast,
            internal,
        ],
    )
}

fn resolution() -> u128 {
    (0..256)
        .map(|_| {
            let now = Instant::now();
            loop {
                let elapsed = now.elapsed().as_nanos();
                if elapsed > 0 {
                    break elapsed;
                }
            }
        })
        .min()
        .unwrap()
}

fn main() {
    let verify = std::env::args().nth(1).as_deref() == Some("reference");
    let tick = resolution();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (header, data) = line.split_once(' ').unwrap();
        let tags: Vec<_> = header.split('\t').collect();
        assert_eq!(tags.len(), 8);
        let n: u64 = tags[5].parse().unwrap();
        assert!(matches!(n, 1 | 64));
        let seed: u64 = tags[7].parse().unwrap();
        let mut cases = Vec::with_capacity(64);
        for row in data.split_whitespace() {
            let (p, actions) = row.split_once(':').unwrap();
            let table = <&Table>::try_from(actions.as_bytes())
                .unwrap()
                .map(|x| x - b'0');
            assert!(table.iter().all(|&a| a < 4));
            cases.push(Input {
                table,
                cutoff: p.parse().unwrap(),
            });
        }
        assert_eq!(cases.len(), 64);
        if verify {
            let (checksum, counts) = reference(&cases, seed);
            println!(
                "{header}\t{checksum}\t{}",
                counts.map(|n| n.to_string()).join("\t")
            );
            continue;
        }
        let mut elapsed = [0; 3];
        let mut expected = None;
        let methods = [batch::<ORIGINAL>, batch::<REPEAT>, batch::<RUN>];
        for digit in tags[6].bytes() {
            let j = (digit - b'0') as usize;
            assert_eq!(elapsed[j], 0);
            let method = methods[j];
            black_box(method(&cases[..1], seed ^ 0x2000_0000_0000_0000, n));
            let start = Instant::now();
            let result = black_box(method(black_box(&cases), black_box(seed), black_box(n)));
            elapsed[j] = start.elapsed().as_nanos();
            assert_eq!(*expected.get_or_insert(result), result);
        }
        assert!(elapsed.iter().all(|&x| x > 100 * tick));
        let [o, r, u] = elapsed;
        println!("{header}\t{}\t{tick}\t{o}\t{r}\t{u}", expected.unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_end_at_an_unexpected_position() {
        let mut table = [1; 18];
        table[4] = 3;
        let plan = compile(&table);
        assert_eq!(&plan[..5], &[19, 15, 11, 7, 3]);
        assert_eq!(carry::<RUN>(19, 0, 1), 15);
        assert_eq!(carry::<RUN>(19, 0, 2), EMPTY);
        assert_eq!(carry::<RUN>(0, 5, 6), EMPTY);
        assert_eq!(carry::<REPEAT>(0, 5, 5), 0);
        assert_eq!(carry::<RUN>(3, 3, 9), 3);
    }

    #[test]
    fn observed_paths_and_forced_falls_match() {
        for cutoff in [0, u64::MAX, u64::MAX / 3] {
            let cases: Vec<_> = [
                [1; 18],
                [3; 18],
                [2; 18],
                [0; 18],
                std::array::from_fn(|s| (s % 4) as u8),
            ]
            .map(|table| Input { table, cutoff })
            .into_iter()
            .collect();
            for n in [1, 64] {
                let expected = reference(&cases, 17).0;
                assert_eq!(expected, batch::<ORIGINAL>(&cases, 17, n));
                assert_eq!(expected, batch::<REPEAT>(&cases, 17, n));
                assert_eq!(expected, batch::<RUN>(&cases, 17, n));
            }
        }
    }
}
