//! The simulator draws payments once. All learners receive the same immutable rows.
use super::{GAMMA, Input, Item, Observation};
use crate::common::draw;
use arbolearn::rl::{Discrete, Step, Transition};

pub struct Tape {
    pub batches: Vec<Vec<Item>>,
    pub starts: Vec<Observation>,
    pub mask: u16,
    pub payments: Vec<u32>,
}

fn decision(i: usize, t: usize) -> Observation {
    let features = [(2 * i + 1) as f32 / 16. - 1., t as f32 - 1.];
    if t == 2 {
        Discrete::new(features, [0])
    } else {
        Discrete::new(features, [0, 1])
    }
}

fn row(i: usize, t: usize, action: usize, reward: f64) -> Item {
    let next = if action == 1 {
        Step::new(decision(i, t + 1), reward)
    } else {
        Step::terminal(Discrete::new([0.; 2], []), reward)
    };
    Transition {
        observation: decision(i, t),
        action,
        next,
        info: (),
    }
}

pub fn generate(job: &Input) -> Tape {
    let [replay, _, mask_seed] = job.seeds;
    let mut mask = 0u16;
    for pair in 0..8 {
        mask |= 1 << (2 * pair + usize::from(draw(mask_seed, pair) >= 0.5));
    }
    assert_eq!(mask.count_ones(), 8);
    let mut batches = Vec::new();
    let mut payments = Vec::new();
    for k in 0..192 {
        let mut paid = 0u32;
        let mut batch = Vec::with_capacity(72);
        for i in 0..16 {
            let x = (2 * i + 1) as f64 / 32.;
            let mut payment = |slot| {
                let success = draw(replay, 32 * k + slot) < x;
                if success {
                    paid |= 1u32 << slot;
                }
                0.20 * f64::from(success)
            };
            batch.push(row(i, 0, 0, 0.18));
            batch.push(row(i, 0, 1, -0.04));
            batch.push(row(i, 1, 0, 0.08));
            if mask & (1 << i) != 0 {
                batch.push(row(i, 1, 1, payment(2 * i)));
            }
            batch.push(row(i, 2, 0, payment(2 * i + 1)));
        }
        assert_eq!(batch.len(), 72);
        assert_eq!(
            batch
                .iter()
                .filter(|r| r.next.backup(GAMMA).discount > 0.)
                .count(),
            24
        );
        payments.push(paid);
        batches.push(batch);
    }
    let starts = (0..2)
        .flat_map(|t| (0..16).map(move |i| decision(i, t)))
        .collect();
    Tape {
        batches,
        starts,
        mask,
        payments,
    }
}
