//! A demand stream is external to the learner. Every action executes the simulator.
use crate::optimizer::Batch;
pub use crate::source::{GAMMA, Row, Sample, draw};
use std::array;

pub const TRAIN: usize = 32;
pub const ROWS: usize = TRAIN * 3;
pub const STEPS: usize = 256;
pub const DATES: [usize; 2] = [32, STEPS];
pub const BLOCK: usize = 16;
pub type Tickets = [[u8; 3]; TRAIN];

pub fn features(row: usize) -> Row {
    [
        2. * (row / 8) as f64 / 3. - 1.,
        2. * (row / 2 % 4) as f64 / 3. - 1.,
        2. * (row % 2) as f64 - 1.,
    ]
}

pub fn simulate(clinic: bool, row: usize, action: usize, ticket: u8) -> Sample {
    let thresholds = if row % 2 == 0 {
        [18, 65, 105]
    } else {
        [7, 35, 78]
    };
    let demand = thresholds.iter().filter(|&&y| ticket >= y).count();
    let available = row / 2 % 4 + action;
    let sold = demand.min(available);
    let excess = available - sold;
    let live = row < 24;
    let mut net = sold as f64 - 0.5 * action as f64;
    if live {
        net -= 0.125 * excess as f64;
    }
    if clinic {
        net -= (demand - sold) as f64;
    }
    let next = live.then_some((row / 8 + 1) * 8 + 2 * excess.min(3) + usize::from(demand >= 2));
    Sample {
        reward: net / 4.,
        next,
    }
}

fn permutation(key: u64, block: usize, s: usize, order: usize) -> [usize; BLOCK] {
    let mut p = array::from_fn(|i| i);
    let start = 32768 + 32 * ((TRAIN * block + s) * 3 + order);
    let mut i = start;
    for n in (2..=BLOCK).rev() {
        let limit = (1_u64 << 32) / n as u64 * n as u64;
        loop {
            assert!(i < start + 32);
            let word = (draw(key, i) * 4294967296.) as u64;
            i += 1;
            if word < limit {
                p.swap(n - 1, (word % n as u64) as usize);
                break;
            }
        }
    }
    p
}

pub fn tickets(key: u64, anchor: usize, schedule: u8, b: usize) -> [Tickets; BLOCK] {
    assert!(b"ICSBF".contains(&schedule) && anchor < 3);
    let mut out = [[[0; 3]; TRAIN]; BLOCK];
    let iid = |t, s, a| (128. * draw(key, (t * TRAIN + s) * 3 + a)) as u8;
    let balanced = matches!(schedule, b'B' | b'F');
    {
        let start = b * BLOCK;
        for s in 0..TRAIN {
            if schedule == b'I' {
                for j in 0..BLOCK {
                    out[j][s] = array::from_fn(|a| iid(start + j, s, a));
                }
                continue;
            }
            let deck: [u8; BLOCK] = if balanced {
                let p = permutation(key, b, s, 0);
                p.map(|j| 8 * j as u8 + (8. * draw(key, 24576 + (start + j) * TRAIN + s)) as u8)
            } else {
                array::from_fn(|j| iid(start + j, s, anchor))
            };
            for a in 0..3 {
                let mut order = array::from_fn(|j| j);
                if a != anchor && matches!(schedule, b'S' | b'F') {
                    order = permutation(key, b, s, (a + 3 - anchor) % 3);
                }
                for j in 0..BLOCK {
                    out[j][s][a] = deck[order[j]];
                }
            }
        }
    }
    out
}

pub fn sample(clinic: bool, x: &Tickets) -> Batch {
    array::from_fn(|i| array::from_fn(|a| simulate(clinic, i, a, x[i][a])))
}
