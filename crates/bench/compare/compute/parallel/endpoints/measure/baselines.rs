//! Same scored-action law, different work schedules. Each list sampler also runs with the other sampler's scalar estimator.

use crate::input::Row;
#[path = "../../conditioning/project.rs"]
pub mod project;
use crate::service::sampler::value::bounded;
use crate::service::sampler::{Plan, below, value::rotations};
use crate::service::{Label, Sample};
use arbolearn::rng::Rng;
use project::{Method, Packet};

fn product(a: u64, b: u64) -> u128 {
    u128::from(a) * u128::from(b)
}

fn cumulative(weights: impl Iterator<Item = u128>) -> Vec<u128> {
    let mut total = 0;
    weights
        .map(|w| {
            total += w;
            total
        })
        .collect()
}

fn ticket(ends: &[u128], rng: &mut Rng) -> (usize, u128) {
    let digit = below(&mut || rng.next_u64(), *ends.last().unwrap());
    let i = ends.partition_point(|&end| end <= digit);
    (i, digit - if i > 0 { ends[i - 1] } else { 0 })
}

pub struct Dense {
    ends: Vec<u128>,
    scores: Vec<Sample<usize>>,
    value: f64,
}

impl Dense {
    pub fn build(row: &Row, scores: Vec<Sample<usize>>) -> Self {
        let mut moment = 0.;
        let ends = cumulative(scores.iter().enumerate().map(|(i, s)| {
            let mass = product(row.prior[i], s.multiplier);
            moment += mass as f64 * s.score;
            mass
        }));
        let value = moment / *ends.last().unwrap() as f64;
        Self {
            ends,
            scores,
            value,
        }
    }

    pub fn draw(&self, rng: &mut Rng) -> Label<usize> {
        Label {
            draws: std::array::from_fn(|_| self.scores[ticket(&self.ends, rng).0]),
            value: self.value,
        }
    }
}

pub fn sequential(
    row: &Row,
    high: u64,
    rng: &mut Rng,
    mut score: impl FnMut(usize) -> Sample<usize>,
) -> Label<usize> {
    let ends = cumulative(row.prior.iter().map(|&p| product(p, high)));
    let mut cache = vec![None; row.prior.len()];
    let draws: [Sample<usize>; 4] = std::array::from_fn(|_| {
        loop {
            let (a, height) = ticket(&ends, rng);
            let sample = *cache[a].get_or_insert_with(|| score(a));
            if height < product(row.prior[a], sample.multiplier) {
                break sample;
            }
        }
    });
    Label {
        value: draws.iter().map(|s| s.score).sum::<f64>() / 4.,
        draws,
    }
}

/// Retain literal tickets, with the optimized integer reduction used by the new sampler. Skip the old adapter's additional anchor calculation.
pub fn literal(
    row: &Row,
    (low, high): (u64, u64),
    rng: &mut Rng,
    linear: bool,
    evaluate: impl FnOnce(&[usize]) -> Vec<Sample<usize>>,
) -> (Label<usize>, usize) {
    let ends = cumulative(row.prior.iter().map(|&p| product(p, high)));
    let mut slots = vec![usize::MAX; ends.len()];
    let mut lists: [Vec<usize>; 4] = std::array::from_fn(|_| {
        let mut list = Vec::new();
        loop {
            let (i, height) = ticket(&ends, rng);
            list.push(i);
            slots[i] = 0;
            if height < product(row.prior[i], low) {
                break;
            }
        }
        list
    });
    let mut paid = Vec::new();
    for (i, s) in slots.iter_mut().enumerate() {
        if *s == 0 {
            *s = paid.len();
            paid.push(i);
        }
    }
    for a in lists.iter_mut().flatten() {
        *a = slots[*a];
    }
    let tickets = lists.iter().map(Vec::len).sum();
    let samples = evaluate(&paid);
    assert_eq!(samples.len(), paid.len());
    assert!(samples.iter().zip(&paid).all(|(s, &i)| s.action == i));
    let packet = Packet {
        total: row.prior.iter().sum(),
        low,
        high,
        prior: paid.iter().map(|&i| row.prior[i]).collect(),
        multiplier: samples.iter().map(|s| s.multiplier).collect(),
        score: samples.iter().map(|s| s.score).collect(),
        lists,
    };
    packet.check().unwrap();
    let draws = std::array::from_fn(|j| {
        let (&last, rest) = packet.lists[j].split_last().unwrap();
        let winner = rest.iter().copied().find(|&i| {
            below(&mut || rng.next_u64(), u128::from(high - low))
                < u128::from(packet.multiplier[i] - low)
        });
        samples[winner.unwrap_or(last)]
    });
    let value = if linear {
        rotations(
            packet.total,
            low,
            high,
            &packet.prior,
            &packet.multiplier,
            &packet.score,
            &packet.lists,
        )
        .unwrap()
    } else {
        bounded(packet.estimate(Method::Rotations), &packet.score).unwrap()
    };
    (Label { draws, value }, tickets)
}

/// Endpoint sampling with the earlier fixed-pilot backup.
pub fn previous(
    row: &Row,
    (low, high): (u64, u64),
    rng: &mut Rng,
    evaluate: impl FnOnce(&[usize]) -> Vec<Sample<usize>>,
) -> Label<usize> {
    let mut next = || rng.next_u64();
    let plan = Plan::draw(&row.prior, low, high, 4, &mut next).unwrap();
    let paid = plan.needs();
    let samples = evaluate(paid);
    let p = Packet {
        total: row.prior.iter().sum(),
        low,
        high,
        prior: paid.iter().map(|&i| row.prior[i]).collect(),
        multiplier: samples.iter().map(|s| s.multiplier).collect(),
        score: samples.iter().map(|s| s.score).collect(),
        lists: std::array::from_fn(|j| plan.lists()[j].clone()),
    };
    p.check().unwrap();
    let won = plan.finish(&p.multiplier, &mut next).unwrap();
    let draws = std::array::from_fn(|j| samples[won[j]]);
    let value = bounded(p.estimate(Method::Rotations), &p.score).unwrap();
    Label { draws, value }
}
