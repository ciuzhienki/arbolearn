//! Online fits driven by independent exploration and outcome tickets. Emit a byte per transition plus two policy readouts at each stop.

mod model;
mod world;
use model::*;
use std::io::{self, Read, Write};
use std::time::Instant;
use world::*;

#[cfg(test)]
mod checks;

const STOPS: [usize; 2] = [3072, 12288];

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn predict(world: &World, weights: &[f32], table: bool) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(world.menu.len() * world.actions);
    let mut q = [0.; 5];
    for (s, row) in world.menu.iter().enumerate() {
        if !row.is_empty() {
            world.scores(weights, s, table, &mut q)?;
            out.extend(row.iter().map(|&a| q[a]));
        }
    }
    Some(out)
}

fn segment(
    world: &World,
    fit: &mut Fit,
    stop: usize,
    events: &[u8],
    g: &mut [f32],
    out: &mut Vec<u8>,
) -> bool {
    let mut book = Book {
        path: Vec::with_capacity(stop - fit.step),
        ..Book::default()
    };
    let mut times = [0; 5];
    let mut status = 0;
    let start = Instant::now();
    while fit.step < stop {
        if let Err(code) = fit.advance(world, &events[2 * fit.step..], g, &mut book) {
            status = code;
            break;
        }
        if fit.step >= stop / 3 && fit.step.is_multiple_of(stop / 12) {
            let now = Instant::now();
            fit.sample();
            times[1] += elapsed(now);
        }
    }
    times[0] = elapsed(start);
    let mut scores = Vec::new();
    if status == 0 {
        let table = fit.model.arm == Arm::Table;
        let now = Instant::now();
        let last = predict(world, &fit.model.w, table);
        times[2] = elapsed(now);
        let now = Instant::now();
        let average = fit.export();
        times[3] = elapsed(now);
        let now = Instant::now();
        let uniform = predict(world, &average, table);
        times[4] = elapsed(now);
        if let (Some(x), Some(y)) = (last, uniform) {
            scores.extend(x.into_iter().chain(y));
        } else {
            status = 5;
        }
    }
    out.extend([status, fit.state as u8]);
    out.extend((book.path.len() as u16).to_le_bytes());
    out.extend(book.reward.to_le_bytes());
    for time in times {
        out.extend(time.to_le_bytes());
    }
    out.extend(book.path);
    for score in scores {
        out.extend(score.to_le_bytes());
    }
    status == 0
}

fn take<'a>(input: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (head, rest) = input.split_at(n);
    *input = rest;
    head
}

fn floats(input: &mut &[u8], n: usize) -> Vec<f32> {
    take(input, n * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}

fn main() {
    let mut request = Vec::new();
    io::stdin().read_to_end(&mut request).unwrap();
    let mut input = request.as_slice();
    let mut output = io::BufWriter::new(io::stdout().lock());
    while !input.is_empty() {
        let [task, id, count] = *take(&mut input, 3).first_chunk::<3>().unwrap();
        let (n, actions) = match task {
            0 => (16, 4),
            1 => (13, 5),
            _ => panic!("unknown task"),
        };
        let mut menu = Vec::new();
        for s in 0..n {
            let size = usize::from(take(&mut input, 1)[0]);
            let row: Vec<_> = take(&mut input, size)
                .iter()
                .copied()
                .map(usize::from)
                .collect();
            let mut sorted = row.clone();
            sorted.sort_unstable();
            let expected = if task == 0 {
                if [5, 7, 11, 12, 15].contains(&s) {
                    0
                } else {
                    4
                }
            } else {
                5.min(13 - s)
            };
            assert!(sorted.iter().copied().eq(0..expected));
            menu.push(row);
        }
        let x = (0..n).map(|_| floats(&mut input, n)).collect();
        let initial = floats(&mut input, WIDTH * (n + 1 + actions) + actions);
        let world = World {
            actions,
            menu,
            x,
            initial,
        };
        let events = take(&mut input, 2 * STOPS[1]);
        for _ in 0..count {
            let [arm, index] = *take(&mut input, 2).first_chunk::<2>().unwrap();
            let rate = floats(&mut input, 1)[0];
            let kind = ARMS[arm as usize];
            let mut out = vec![task, id, arm, index];
            let now = Instant::now();
            let mut fit = Fit::new(&world, kind, rate);
            let mut g = vec![
                0.;
                if kind == Arm::Table {
                    0
                } else {
                    fit.model.w.len()
                }
            ];
            out.extend(elapsed(now).to_le_bytes());
            for stop in STOPS {
                if !segment(&world, &mut fit, stop, events, &mut g, &mut out) {
                    break;
                }
            }
            output.write_all(&out).unwrap();
        }
    }
    output.flush().unwrap();
}
