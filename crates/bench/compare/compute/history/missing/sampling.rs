//! Only the simulator receives the mapping back to physical contexts.
use super::{TRAIN, Table};
use crate::task::{Sample, draw};

fn permute<const N: usize>(seed: u64, start: usize) -> [usize; N] {
    let mut order = std::array::from_fn(|i| i);
    for (k, i) in (1..N).rev().enumerate() {
        let j = (draw(seed, start + k) * (i + 1) as f64) as usize;
        order.swap(i, j);
    }
    order
}

fn order(seed: u64) -> [[usize; 3]; TRAIN] {
    let mut result = [[0; 3]; TRAIN];
    for j in 0..6 {
        let actions = permute::<3>(seed, 6 * j + 4);
        for (rank, x) in permute::<5>(seed, 6 * j).into_iter().enumerate() {
            result[x * 6 + j] = std::array::from_fn(|k| actions[(rank + k) % 3]);
        }
    }
    result
}

pub struct Generator {
    physical: [usize; 5],
    orders: [[usize; 3]; TRAIN],
    target: bool,
    seed: u64,
    visible: usize,
    xs: [f64; 5],
}

impl Generator {
    pub fn new(
        xs: [f64; 5],
        seeds: [u64; 5],
        visible: usize,
        target: bool,
        shuffled: bool,
    ) -> Self {
        let physical = if shuffled {
            permute(seeds[4], 0)
        } else {
            [0, 1, 2, 3, 4]
        };
        let layout = order(seeds[3]);
        let orders = std::array::from_fn(|i| layout[physical[i / 6] * 6 + i % 6]);
        Self {
            physical,
            orders,
            target,
            seed: seeds[0],
            visible,
            xs,
        }
    }

    pub fn describe(&self, out: &mut Vec<u8>) {
        out.extend(self.physical.map(|i| i as u8));
        out.extend(self.orders.iter().flatten().map(|&a| a as u8));
    }

    pub fn sample(&self, step: usize) -> [[Sample; 3]; TRAIN] {
        std::array::from_fn(|i| {
            let physical = self.physical[i / 6];
            let x = self.xs[physical];
            let s = (i % 2) as f64;
            let t = i / 2 % 3;
            let action = self.orders[i][step % self.visible];
            let a = action as f64;
            let p = if self.target {
                (0.60 + 0.30 * s) / (1. + x).powi(action as i32)
            } else {
                let base = (0.50 + 0.35 * s) / (1. + 2. * x * x);
                1. - (1. - base) * 0.6_f64.powi(action as i32)
            };
            assert!((0.15 - 1e-12..=0.946 + 1e-12).contains(&p));
            let counter = (step / self.visible * TRAIN + physical * 6 + i % 6) * 3 + action;
            let y = f64::from(draw(self.seed, counter) < p);
            let reward = if self.target {
                0.16 * a - 0.06 * f64::from(action == 2) + 0.20 * s
                    - (1. - y) * (0.25 + 0.25 * t as f64)
            } else {
                y - 0.18 * a
            };
            let mut samples = [Sample {
                reward: f64::NEG_INFINITY,
                next: None,
            }; 3];
            samples[action] = Sample {
                reward,
                next: (t < 2).then_some(i / 2 * 2 + 2 + y as usize),
            };
            samples
        })
    }
}

pub fn accumulate(data: &mut Table, samples: &[[Sample; 3]; TRAIN]) {
    for ((r, k, n), sample) in data.iter_mut().zip(samples.iter().flatten()) {
        if sample.reward.is_finite() {
            *r += sample.reward;
            *k += sample.next.map_or(0, |j| (j % 2) as u16);
            *n += 1;
        }
    }
}

#[test]
fn balanced_nested_masks_and_repeated_draws() {
    let xs = crate::task::support(23);
    let mut previous = [false; 90];
    let full = Generator::new(xs, [1, 2, 3, 4, 5], 3, true, true);
    for m in 1..=3 {
        let genr = Generator::new(xs, [1, 2, 3, 4, 5], m, true, true);
        let mut data = [(0., 0, 0); 90];
        for step in 0..6 {
            let batch = genr.sample(step);
            let reference = full.sample((step / m) * 3 + step % m);
            for (got, want) in batch.iter().flatten().zip(reference.iter().flatten()) {
                assert_eq!(got.reward, want.reward);
                assert_eq!(got.next, want.next);
            }
            accumulate(&mut data, &batch);
        }
        for (cell, (_, _, count)) in previous.iter_mut().zip(data) {
            assert!(!*cell || count > 0);
            assert!(count == 0 || usize::from(count) == 6 / m);
            *cell = count > 0;
        }
        for j in 0..18 {
            assert!(previous[j..].iter().step_by(18).any(|&b| b));
        }
        assert_eq!(previous.iter().filter(|&&b| b).count(), m * 30);
    }
}
