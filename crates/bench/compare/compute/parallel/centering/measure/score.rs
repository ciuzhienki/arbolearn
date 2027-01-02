//! Charge each scored packet once. Repetitions also estimate the conditional bias of each method.

use super::REPEATS;
use crate::input::Row;

pub const NAMES: [&str; 6] = ["Winner", "Fill", "Signed", "Budget", "Dense", "Prior"];
pub const RATES: [f64; 8] = [0., 0.0625, 0.25, 1., 2., 4., 8., 16.];

pub struct Truth {
    pub prior: Vec<f64>,
    pub target: Vec<f64>,
}

impl Truth {
    pub fn new(row: &Row) -> Self {
        let total = row.prior.iter().sum::<u64>();
        let prior = row
            .prior
            .iter()
            .map(|&p| p as f64 / total as f64)
            .collect::<Vec<_>>();
        let weights = row
            .prior
            .iter()
            .zip(&row.multipliers)
            .map(|(&p, &m)| u128::from(p) * u128::from(m));
        let z = weights.clone().sum::<u128>() as f64;
        let target = weights.map(|w| w as f64 / z).collect();
        Self { prior, target }
    }
}

#[derive(Default)]
pub struct Stats {
    n: usize,
    sum: f64,
    worst: f64,
    index: usize,
    negative: usize,
    mass: f64,
    smallest: f64,
    largest: f64,
    gain: [f64; RATES.len()],
    failures: [usize; RATES.len()],
    worst_gain: [f64; RATES.len()],
    aggregate: Vec<f64>,
    averaged: f64,
    cross: f64,
    digest: u64,
}

pub fn fold(s: &mut u64, x: u64) {
    *s = s
        .rotate_left(21)
        .wrapping_add(x)
        .wrapping_mul(0x517cc1b727220a95);
}

impl Stats {
    pub fn observe(&mut self, truth: &Truth, y: &[f64]) -> f64 {
        let d = y.len();
        assert_eq!(d, truth.target.len());
        if self.n.is_multiple_of(REPEATS) {
            self.aggregate.clear();
            self.aggregate.resize(d, 0.);
        }
        let (mut mass, mut negative, mut loss, mut slope) = (0., 0., 0., 0.);
        let mut normalizers = [0.; RATES.len()];
        for (i, &value) in y.iter().enumerate() {
            let (p, t) = (truth.prior[i], truth.target[i]);
            mass += value;
            negative += (-value).max(0.);
            if self.n == 0 && i == 0 {
                self.smallest = value;
            }
            self.smallest = self.smallest.min(value);
            self.largest = self.largest.max(value);
            let gap = value - t;
            self.aggregate[i] += gap;
            loss += gap * gap;
            let delta = value - p;
            slope += t * delta;
            for (w, rate) in normalizers.iter_mut().zip(RATES).skip(1) {
                *w += p * (delta * rate).exp_m1();
            }
            fold(&mut self.digest, value.to_bits());
        }
        assert!((mass - 1.).abs() < 1e-11 && loss.is_finite());
        for (j, (w, rate)) in normalizers.into_iter().zip(RATES).enumerate() {
            // Extremely long literal lists need a shifted log normalizer.
            let log_z = if w.is_finite() && w > -0.99 {
                w.ln_1p()
            } else {
                let terms = y
                    .iter()
                    .zip(&truth.prior)
                    .map(|(&value, &p)| p.ln() + rate * (value - p));
                let top = terms.clone().fold(f64::NEG_INFINITY, f64::max);
                top + terms.map(|x| (x - top).exp()).sum::<f64>().ln()
            };
            let gain = slope * rate - log_z;
            assert!(gain.is_finite());
            self.gain[j] += gain;
            self.failures[j] += usize::from(gain < -1e-12);
            self.worst_gain[j] = if self.n == 0 {
                gain
            } else {
                self.worst_gain[j].min(gain)
            };
        }
        if negative > 1e-12 {
            self.negative += 1;
        }
        self.mass = self.mass.max(negative);
        self.sum += loss;
        if loss > self.worst {
            self.worst = loss;
            self.index = self.n;
        }
        self.n += 1;
        if self.n.is_multiple_of(REPEATS) {
            let total: f64 = self.aggregate.iter().map(|q| q * q).sum();
            self.cross += total;
            self.averaged += total / (REPEATS as f64).powi(2);
        }
        negative
    }

    pub fn print(&self, label: &str) {
        let count = self.n as f64;
        let k = REPEATS as f64;
        let single = self.sum / count;
        let merged = self.averaged * k / count;
        // Distinct independent query sets on one fixed root identify the squared bias by cross products.
        let bias = (self.cross - self.sum) / (count * (k - 1.));
        print!(
            "METHOD {label} {} {single} {merged} {bias} {} {} {} {} {} {} {:016x}",
            self.n,
            self.worst,
            self.index,
            self.negative,
            self.mass,
            self.smallest,
            self.largest,
            self.digest
        );
        for k in 0..RATES.len() {
            print!(
                " {} {} {}",
                self.gain[k] / count,
                self.failures[k],
                self.worst_gain[k]
            );
        }
        println!();
    }
}
