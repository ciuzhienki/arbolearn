//! Ordered sites, paired observation draws, and an exact evaluator.

use crate::task::{GAMMA, draw};

pub const SITES: usize = 21;
pub const TEST: usize = 2 * SITES;
pub const ROWS: usize = 18;
pub type Counts = [usize; SITES];
pub type Policy = [[usize; 6]; TEST];
pub type Table = [Cell; ROWS];
pub type Observations = [Table; SITES];

pub fn position(j: usize) -> f64 {
    assert!(j < SITES);
    (2 * j + 1) as f64 / (2 * SITES) as f64
}

pub fn target(j: usize) -> f64 {
    assert!(j < TEST);
    (2 * j + 1) as f64 / (2 * TEST) as f64
}

#[derive(Default, Clone, Copy)]
pub struct Cell {
    pub r: f64,
    pub p: f64,
}

impl Cell {
    pub fn add(&mut self, row: Self, weight: f64) {
        self.r += weight * row.r;
        self.p += weight * row.p;
    }

    pub fn scaled(mut self, weight: f64) -> Self {
        self.r *= weight;
        self.p *= weight;
        self
    }

    pub fn value(self, next: [f64; 2]) -> f64 {
        self.r + GAMMA * (next[0] + self.p * (next[1] - next[0]))
    }
}

pub fn act(table: &Table) -> [usize; 6] {
    let mut best = [0; 6];
    let mut v = [0.; 8];
    for i in (0..6).rev() {
        let k = i / 2 * 2 + 2;
        for a in 0..3 {
            let score = table[i * 3 + a].value([v[k], v[k + 1]]);
            assert!(score.is_finite());
            if a == 0 || score > v[i] {
                best[i] = a;
                v[i] = score;
            }
        }
    }
    best
}

pub fn evaluate(table: &Table, actions: [usize; 6]) -> f64 {
    let mut v = [0.; 8];
    for i in (0..6).rev() {
        let k = i / 2 * 2 + 2;
        v[i] = table[3 * i + actions[i]].value([v[k], v[k + 1]]);
    }
    let mut mass = [1.; 8];
    let mut result = 0.;
    for i in 0..6 {
        let k = i / 2 * 2 + 2;
        let cell = table[3 * i + actions[i]];
        result += mass[i] * cell.r;
        mass[k] += GAMMA * mass[i] * (1. - cell.p);
        mass[k + 1] += GAMMA * mass[i] * cell.p;
    }
    assert!((v[..6].iter().sum::<f64>() - result).abs() < 1e-12);
    result / 6.
}

#[derive(Clone, Copy)]
pub struct Law {
    pub ramp: bool,
    pub center: f64,
    pub radius: f64,
    pub sign: f64,
    params: [f64; 4],
}

impl Law {
    pub fn new(ramp: bool, seed: u64) -> Self {
        Self {
            ramp,
            center: draw(seed, 4),
            radius: if draw(seed, 5) < 0.5 { 0.045 } else { 0.18 },
            sign: if draw(seed, 6) < 0.5 { -1. } else { 1. },
            params: std::array::from_fn(|i| draw(seed, i)),
        }
    }

    pub fn rows(&self, x: f64) -> [Outcome; ROWS] {
        let [u, v, w, z] = self.params;
        let shift = self.sign
            * 0.12
            * (1. - ((x - self.center) / self.radius).powi(2))
                .max(0.)
                .powi(2);
        let h = if self.ramp {
            (0.5 + (x - 0.25 - 0.5 * u) / (0.35 + 0.3 * v)).clamp(0., 1.)
        } else {
            x / (x + 0.20 + 0.45 * u)
        };
        std::array::from_fn(|i| {
            let a = i % 3;
            let s = (i / 3 % 2) as f64;
            let t = (i / 6) as f64;
            let (baseline, low, bonus) = if self.ramp {
                (
                    0.36 + 0.15 * s - 0.12 * h
                        + (0.12 + 0.10 * h + 0.04 * w) * (1. - 0.18 * s) * [0., 1., 1.55][a],
                    0.12 * s - [0., 0.105, 0.205][a] * (0.8 + 0.4 * z),
                    0.7 + 0.1 * t,
                )
            } else {
                let b = 0.24 + 0.24 * t + 0.10 * (1. - s);
                (
                    0.72 + 0.10 * s + 0.04 * v
                        - 0.11 * h
                        - (0.07 + 0.10 * h + 0.045 * (1. - s) + 0.03 * w) * a as f64,
                    (0.11 + 0.09 * z) * a as f64 - (0.04 + 0.02 * v) * f64::from(a == 2) + 0.18 * s
                        - b,
                    b,
                )
            };
            let p = baseline + shift * (a as f64 - 1.);
            assert!(0. < p && p < 1.);
            Outcome { p, low, bonus }
        })
    }
}

#[derive(Clone, Copy)]
pub struct Outcome {
    p: f64,
    low: f64,
    bonus: f64,
}

impl Outcome {
    fn cell(self, p: f64) -> Cell {
        Cell {
            r: self.low + self.bonus * p,
            p,
        }
    }

    pub fn expected(self) -> Cell {
        self.cell(self.p)
    }
}

// The tape reveals only the requested prefixes. Sharing them across arms
// does not grant any one arm extra samples.
pub struct Tape {
    laws: [[Outcome; ROWS]; SITES],
    hits: Vec<[[u16; ROWS]; SITES]>,
}

impl Tape {
    pub fn new(law: Law, seed: u64, limit: usize) -> Self {
        let laws = std::array::from_fn(|j| law.rows(position(j)));
        let mut hits = vec![[[0; ROWS]; SITES]];
        for i in 0..limit {
            let mut next = hits[i];
            for (j, site) in next.iter_mut().enumerate() {
                for (k, n) in site.iter_mut().enumerate() {
                    let u = draw(seed, (i * SITES + j) * ROWS + k);
                    *n += u16::from(u < laws[j][k].p);
                }
            }
            hits.push(next);
        }
        Self { laws, hits }
    }

    pub fn observe(&self, counts: &Counts) -> Observations {
        std::array::from_fn(|j| {
            let n = counts[j];
            if n == 0 {
                return [Cell::default(); ROWS];
            }
            std::array::from_fn(|k| {
                let p = f64::from(self.hits[n][j][k]) / n as f64;
                let mut cell = self.laws[j][k].cell(p);
                if k >= 12 {
                    cell.p = 0.;
                }
                cell
            })
        })
    }
}
