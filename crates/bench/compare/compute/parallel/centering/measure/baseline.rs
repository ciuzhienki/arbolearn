//! Pair the previous signed target and the biased imputation with the same queried actions.

use crate::input::{HIGH, LOW, Row};
use crate::sampler::value::rotations;
use crate::sampler::{Plan, below};
use crate::service::{Label, Sample};
use arbolearn::rng::Rng;

include!(env!("ARBOLEARN_COEFFICIENTS"));

/// Draw the missing ticket multiplicities conditional on the retained endpoints. This is a control for the training target. It never supplies the played action.
fn expand(row: &[usize], p: &[u64], total: u64, rng: &mut Rng) -> Vec<usize> {
    let mut left = vec![0; p.len()];
    for &i in row {
        left[i] += 1;
    }
    let mut active = Vec::<usize>::new();
    let mut word = Vec::new();
    for &i in row {
        while !active.is_empty() {
            let mut rank = below(&mut || rng.next_u64(), u128::from(total) * u128::from(HIGH))
                / u128::from(HIGH - LOW);
            let label = active.iter().copied().find(|&j| {
                let mass = u128::from(p[j]);
                if rank < mass {
                    true
                } else {
                    rank -= mass;
                    false
                }
            });
            let Some(j) = label else {
                break;
            };
            word.push(j);
        }
        word.push(i);
        left[i] -= 1;
        if left[i] == 1 {
            active.push(i);
        } else {
            active.retain(|&j| j != i);
        }
    }
    assert!(active.is_empty());
    word
}

pub struct Literal {
    pub lists: [Vec<usize>; 4],
    masks: Vec<u8>,
    count: Vec<u64>,
    total: u64,
    x: Vec<f64>,
    f: Vec<f64>,
}

pub struct Sparse {
    factor: f64,
    correction: Vec<f64>,
}

impl Sparse {
    fn new(d: usize) -> Self {
        Self {
            factor: 0.,
            correction: vec![0.; d],
        }
    }
    pub fn expand(&self, p: &[u64], paid: &[usize]) -> Vec<f64> {
        let mut row = p
            .iter()
            .map(|&b| b as f64 * self.factor)
            .collect::<Vec<_>>();
        for (&i, x) in paid.iter().zip(&self.correction) {
            row[i] += x;
        }
        row
    }
}

impl Literal {
    pub fn new(plan: &Plan, p: &[u64], m: &[u64], rng: &mut Rng) -> Self {
        let count = plan.needs().iter().map(|&i| p[i]).collect::<Vec<_>>();
        let total = p.iter().sum();
        let lists = std::array::from_fn(|k| expand(&plan.lists()[k], &count, total, rng));
        Self::from_lists(count, total, lists, m)
    }

    fn from_lists(count: Vec<u64>, total: u64, lists: [Vec<usize>; 4], m: &[u64]) -> Self {
        let mut masks = vec![0; m.len()];
        for (k, list) in lists.iter().enumerate() {
            for &i in list {
                masks[i] |= 1 << k;
            }
        }
        let x = m.iter().map(|&z| z as f64 / HIGH as f64).collect();
        let f = m
            .iter()
            .map(|&z| (HIGH - z) as f64 / (HIGH - LOW) as f64)
            .collect();
        Self {
            lists,
            masks,
            count,
            total,
            x,
            f,
        }
    }

    // A zero mask makes the whole union known. A single bit marks the held list.
    fn add(&self, out: &mut Sparse, mask: u8, scale: f64) {
        let mut missing = self.total;
        let (mut n, mut x, mut weight) = (0., 0., 0.);
        for i in 0..self.x.len() {
            if self.masks[i] != mask {
                n += 1.;
                x += self.x[i];
                weight += self.count[i] as f64 * self.x[i];
                missing -= self.count[i];
            }
        }
        let center = x / n;
        let mut remaining = scale;
        if mask != 0 {
            let row = &self.lists[mask.trailing_zeros() as usize];
            let f = row.iter().map(|&i| self.f[i]).collect::<Vec<_>>();
            for (&i, conditional) in row.iter().zip(coefficients(&f)) {
                if self.masks[i] == mask {
                    let amount = scale * conditional * (self.x[i] - center);
                    remaining -= amount;
                    out.correction[i] += amount;
                }
            }
        }
        let w = remaining / (weight + missing as f64 * center);
        out.factor += w * center;
        for i in 0..self.x.len() {
            if self.masks[i] != mask {
                out.correction[i] += w * self.count[i] as f64 * (self.x[i] - center);
            }
        }
    }

    pub fn fill(&self) -> Sparse {
        let mut out = Sparse::new(self.x.len());
        self.add(&mut out, 0, 1.);
        out
    }

    pub fn signed(&self) -> Sparse {
        let mut out = Sparse::new(self.x.len());
        for mask in [1, 2, 4, 8] {
            self.add(&mut out, mask, 0.25);
        }
        out
    }
}

/// Use literal tickets directly in the live comparison. No endpoint decoding, imputation of gaps, or construction of a behavior record. Charge the same fast scalar estimate to both methods.
pub fn original(
    row: &Row,
    rng: &mut Rng,
    query: impl FnOnce(&[usize]) -> Vec<Sample<usize>>,
) -> (Label<usize>, Sparse, usize) {
    let mut total = 0;
    let ends = row
        .prior
        .iter()
        .map(|&p| {
            total += p;
            u128::from(total) * u128::from(HIGH)
        })
        .collect::<Vec<_>>();
    let mut positions = vec![usize::MAX; ends.len()];
    let mut lists: [Vec<usize>; 4] = std::array::from_fn(|_| {
        let mut list = Vec::new();
        loop {
            let digit = below(&mut || rng.next_u64(), *ends.last().unwrap());
            let i = ends.partition_point(|&end| end <= digit);
            positions[i] = 0;
            list.push(i);
            let start = if i == 0 { 0 } else { ends[i - 1] };
            if digit - start < u128::from(row.prior[i]) * u128::from(LOW) {
                return list;
            }
        }
    });
    let mut ids = Vec::new();
    for (i, slot) in positions.iter_mut().enumerate() {
        if *slot == 0 {
            *slot = ids.len();
            ids.push(i);
        }
    }
    for i in lists.iter_mut().flatten() {
        *i = positions[*i];
    }
    let samples = query(&ids);
    let count = ids.iter().map(|&i| row.prior[i]).collect::<Vec<_>>();
    let m = samples.iter().map(|s| s.multiplier).collect::<Vec<_>>();
    let q = samples.iter().map(|s| s.score).collect::<Vec<_>>();
    let draws = std::array::from_fn(|j| {
        let (&last, rest) = lists[j].split_last().unwrap();
        let selected = rest.iter().copied().find(|&i| {
            below(&mut || rng.next_u64(), u128::from(HIGH - LOW)) < u128::from(m[i] - LOW)
        });
        samples[selected.unwrap_or(last)]
    });
    let value = rotations(total, LOW, HIGH, &count, &m, &q, &lists).unwrap();
    let tickets = lists.iter().map(Vec::len).sum();
    let target = Literal::from_lists(count, total, lists, &m).signed();
    (Label { draws, value }, target, tickets)
}
