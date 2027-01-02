//! Small deterministic portability check. Inputs are generated locally on each host.

#[path = "../model.rs"]
mod model;
#[path = "../world.rs"]
mod world;

use model::*;
use std::io::Write;
use world::*;

const STOP: [usize; 2] = [3072, 12288];

// This stream exercises the code on fixed inputs. It supplies no experimental seeds or policy estimates.
fn word(seed: &mut u64) -> usize {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as usize
}

fn fixture(task: usize, mut seed: u64) -> (World, Vec<[u8; 2]>) {
    let (n, actions) = [(16, 4), (13, 5)][task];
    let mut menu = Vec::new();
    let mut x = Vec::new();
    for s in 0..n {
        let size = if task == 0 {
            if [5, 7, 11, 12, 15].contains(&s) {
                0
            } else {
                4
            }
        } else {
            5.min(13 - s)
        };
        menu.push((0..size).rev().collect());
        x.push(
            (0..n)
                .map(|j| {
                    if s == j {
                        1.
                    } else {
                        ((word(&mut seed) % 256) as f32 - 128.) / 1024.
                    }
                })
                .collect(),
        );
    }
    let initial = (0..((n + 1 + actions) * WIDTH + actions))
        .map(|_| ((word(&mut seed) % 256) as f32 - 128.) / 512.)
        .collect();
    let events = (0..STOP[1])
        .map(|_| {
            let a = word(&mut seed) % 300;
            [
                if a < 60 { a as u8 } else { 255 },
                (word(&mut seed) % [3, 20][task]) as u8,
            ]
        })
        .collect();
    (
        World {
            actions,
            menu,
            x,
            initial,
        },
        events,
    )
}

fn components(m: &Model) -> [&[f32]; 4] {
    [&m.w, &m.first, &m.second, &m.target]
}

fn bytes(rows: &[&[f32]]) -> Vec<u8> {
    rows.iter()
        .flat_map(|row| row.iter().flat_map(|v| v.to_le_bytes()))
        .collect()
}

fn next<const N: usize>(raw: &mut &[u8]) -> [u8; N] {
    let (x, y) = raw.split_at(N);
    *raw = y;
    x.try_into().unwrap()
}
fn resume(world: &World, fit: Fit, rate: f32) -> Fit {
    let mut saved = bytes(&components(&fit.model));
    saved.extend(fit.sum.iter().flat_map(|v| v.to_le_bytes()));
    saved.extend(
        [fit.step, fit.state, fit.reads as usize]
            .into_iter()
            .flat_map(usize::to_le_bytes),
    );
    let mut raw = saved.as_slice();
    let mut fresh = Fit::new(world, fit.model.arm, rate);
    let m = &mut fresh.model;
    for row in [&mut m.w, &mut m.first, &mut m.second, &mut m.target] {
        for v in row {
            *v = f32::from_le_bytes(next(&mut raw));
        }
    }
    for v in &mut fresh.sum {
        *v = f64::from_le_bytes(next(&mut raw));
    }
    fresh.step = usize::from_le_bytes(next(&mut raw));
    fresh.state = usize::from_le_bytes(next(&mut raw));
    fresh.reads = usize::from_le_bytes(next(&mut raw)) as u8;
    assert!(raw.is_empty());
    fresh
}

fn run(world: &World, events: &[[u8; 2]], arm: Arm, rate: f32, split: bool) -> Vec<u8> {
    let mut f = Fit::new(world, arm, rate);
    let mut g = vec![0.; f.model.w.len()];
    let mut book = Book::default();
    let mut data = vec![];
    for stop in STOP {
        while f.step < stop {
            if split && [99, 100, 101, 1024, 3071, 3072, 4096, 4099, 4100, 4101].contains(&f.step) {
                f = resume(world, f, rate);
                g.fill(f32::NAN);
            }
            f.advance(world, &events[f.step], &mut g, &mut book)
                .unwrap();
            if f.step >= stop / 3 && f.step.is_multiple_of(stop / 12) {
                f.sample();
            }
        }
        let u = f.export();
        data.extend(bytes(&components(&f.model)));
        data.extend(bytes(&[&u]));
        for w in [&f.model.w, &u] {
            for (s, row) in world.menu.iter().enumerate() {
                if row.is_empty() {
                    continue;
                }
                let mut out = [0.; 5];
                world.scores(w, s, arm == Arm::Table, &mut out).unwrap();
                for &a in row {
                    data.extend(out[a].to_le_bytes());
                }
            }
        }
    }
    data.extend(book.path);
    data
}

fn main() {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for task in 0..2 {
        for seed in 1..=4 {
            let (world, events) = fixture(task, seed);
            for (arm, eta) in ARMS
                .into_iter()
                .zip([0.001, 0.001, 0.00046, 0.00046, 0.0001, 0.005, 0.01, 0.3])
            {
                let whole = run(&world, &events, arm, eta, false);
                assert_eq!(whole, run(&world, &events, arm, eta, true));
                out.write_all(&whole).unwrap();
            }
        }
    }
    out.flush().unwrap();
}
