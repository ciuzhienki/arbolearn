//! Each pass consumes a fresh observation in every cell. Sorting and replay never resample.
use crate::optimizer::{Batch, CELLS};
use crate::task::{GAMMA, Row, TRAIN, Task, draw};
use std::{array, hint::black_box, time::Instant};

pub const END: usize = 768;
pub const PERIOD: usize = 2;
pub const BLOCKS: usize = END / PERIOD;
pub const STARTS: usize = 54;
pub type Predictions = [Row; STARTS];
pub type Order = [usize; CELLS];

#[derive(Clone)]
pub struct Frame {
    pub batch: Batch,
    pub order: Order,
}

pub fn permutation(key: u64, t: usize) -> Order {
    let mut order = array::from_fn(|i| i);
    for (j, i) in (1..CELLS).rev().enumerate() {
        let pos = (draw(key, t * (CELLS - 1) + j) * (i + 1) as f64) as usize;
        order.swap(pos, i);
    }
    order
}

pub struct Tape {
    pub frames: Vec<Frame>,
    pub hash: u64,
    pub draw: Vec<u128>,
    pub shuffle: Vec<u128>,
}

impl Tape {
    pub fn build(task: Task, replay: u64, layout: u64) -> Self {
        let mut frames = Vec::with_capacity(END);
        let mut sampling = Vec::new();
        let mut shuffle = Vec::new();
        for block in 0..BLOCKS {
            let start = Instant::now();
            for t in block * PERIOD..(block + 1) * PERIOD {
                frames.push(Frame {
                    batch: task.batch(replay, t),
                    order: [0; CELLS],
                });
            }
            sampling.push(start.elapsed().as_nanos());
            let now = Instant::now();
            for (t, frame) in frames.iter_mut().enumerate().skip(block * PERIOD) {
                frame.order = permutation(layout, t);
            }
            shuffle.push(now.elapsed().as_nanos());
        }
        let mut hash = 0_u64;
        for frame in &frames {
            for r in frame.batch.iter().flatten() {
                for word in [r.reward.to_bits(), r.next.unwrap_or(31) as u64] {
                    hash = hash.wrapping_mul(0x100000001b3).wrapping_add(word);
                }
            }
            for &k in &frame.order {
                hash = hash.wrapping_mul(0x100000001b3).wrapping_add(k as u64);
            }
        }
        Self {
            frames,
            hash,
            draw: sampling,
            shuffle,
        }
    }
}

pub fn plan(tape: &Tape) -> Vec<(usize, u128, u128, u128, Predictions)> {
    let start = Instant::now();
    let mut pay = [[0.; 3]; TRAIN];
    let mut counts = [[0_u32; 3]; TRAIN];
    let mut result = Vec::new();
    let mut seen = 0;
    let mut count = start.elapsed().as_nanos();
    for n in [16, 96, 128, 768] {
        let begin = Instant::now();
        for frame in &tape.frames[seen..n] {
            for (i, samples) in frame.batch.iter().enumerate() {
                for (a, s) in samples.iter().enumerate() {
                    pay[i][a] += s.reward;
                    counts[i][a] += s.next.is_some_and(|j| j % 2 == 1) as u32;
                }
            }
        }
        count += begin.elapsed().as_nanos();
        seen = n;
        let solve = Instant::now();
        let mut values = [0.; STARTS + 2];
        let mut q = [[0.; 3]; STARTS];
        for i in (0..STARTS).rev() {
            let (lo, hi) = if i < TRAIN {
                (i, i)
            } else {
                (i - TRAIN, i - TRAIN + 6)
            };
            let j = i / 2 * 2 + 2;
            for a in 0..3 {
                let reward = (pay[lo][a] + pay[hi][a]) / (2 * n) as f64;
                let good = f64::from(counts[lo][a] + counts[hi][a]) / (2 * n) as f64;
                let v = if i % 6 < 4 {
                    GAMMA * ((1. - good) * values[j] + good * values[j + 1])
                } else {
                    0.
                };
                q[i][a] = reward + v;
            }
            values[i] = q[i][0].max(q[i][1]).max(q[i][2]);
        }
        black_box(&q);
        let cost = solve.elapsed().as_nanos();
        let query = Instant::now();
        let result_q: Predictions = array::from_fn(|i| black_box(&q)[i]);
        black_box(&result_q);
        result.push((n, count, cost, query.elapsed().as_nanos(), result_q));
    }
    result
}
