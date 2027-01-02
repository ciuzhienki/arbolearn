//! The learner supplies its current online selections and target values. Count observations once and keep them across target copies.

use crate::learn::PERIOD;
use crate::loss::{Metrics, Moment, PAIRS, huber};
use crate::task::{Row, Sample, TRAIN};

pub const HUBER: u8 = 0;
pub const CENTER: u8 = 1;
pub const PAIR: u8 = 2;
pub const RELIABLE: u8 = 8;
pub const MARGIN: u8 = 9;
pub const EMPIRICAL: u8 = 10;
pub const BOTH: u8 = 11;

#[derive(Clone, Copy, Default)]
struct Cell {
    reward: f64,
    count: [u32; 2],
}

impl Cell {
    fn update(&mut self, sample: Sample, future: [f64; 2], n: usize) -> f64 {
        self.reward += sample.reward;
        if let Some(next) = sample.next {
            self.count[next % 2] += 1;
        }
        (self.reward + f64::from(self.count[0]) * future[0] + f64::from(self.count[1]) * future[1])
            / n as f64
    }
}

pub struct Method {
    pub visible: usize,
    id: u8,
    cells: Vec<[Cell; 3]>,
    evidence: Vec<[Moment; 3]>,
}

impl Method {
    pub fn new(visible: usize, id: u8) -> Self {
        assert!((1..=3).contains(&visible) && id <= BOTH);
        Self {
            visible,
            id,
            cells: vec![[Cell::default(); 3]; if id >= MARGIN { TRAIN } else { 0 }],
            evidence: vec![[Moment::default(); 3]; if id == RELIABLE { TRAIN } else { 0 }],
        }
    }
    pub fn step(
        &mut self,
        i: usize,
        step: usize,
        q: Row,
        obs: [Sample; 3],
        future: [f64; 2],
    ) -> (Metrics, Row) {
        let mut sampled = [0.; 3];
        let mut mean = [0.; 3];
        let visible = obs.map(|s| s.reward.is_finite());
        assert_eq!(visible.iter().filter(|v| **v).count(), self.visible);
        for a in 0..3 {
            if visible[a] {
                sampled[a] = obs[a].reward + obs[a].next.map_or(0., |j| future[j % 2]);
                if self.id >= MARGIN {
                    mean[a] = self.cells[i][a].update(obs[a], future, step + 1);
                }
            }
        }
        let labels = if self.id >= EMPIRICAL { mean } else { sampled };
        let rank = if self.id >= MARGIN { mean } else { sampled };
        let mut coeff = [0.; 3];
        if self.id == RELIABLE {
            let age = step % PERIOD;
            if age == 0 {
                self.evidence[i].fill(Moment::default());
            }
            for (k, (a, b)) in PAIRS.into_iter().enumerate() {
                if visible[a] && visible[b] {
                    let pair = &mut self.evidence[i][k];
                    coeff[k] = pair.weight(age);
                    pair.add(rank[a] - rank[b], age);
                }
            }
        } else if (3..RELIABLE).contains(&self.id) {
            coeff.fill([0.125, 0.25, 0.5, 1., 2.][usize::from(self.id - 3)]);
        } else if matches!(self.id, MARGIN | BOTH) {
            coeff.fill(1.);
        }
        gradient(self.id, visible, q, labels, rank, coeff)
    }
}

pub fn gradient(
    id: u8,
    visible: [bool; 3],
    q: Row,
    labels: Row,
    rank: Row,
    coeff: Row,
) -> (Metrics, Row) {
    let n = visible.iter().filter(|v| **v).count() as f64;
    let mut stats = Metrics::default();
    let mut error = [0.; 3];
    let mut slope = [0.; 3];
    for a in 0..3 {
        if visible[a] {
            error[a] = q[a] - labels[a];
            let (v, g) = huber(error[a]);
            stats.common += v;
            slope[a] = g;
        }
    }
    stats.objective = stats.common;
    if matches!(id, CENTER | PAIR) {
        stats.objective *= 0.25;
        slope = slope.map(|g| 0.25 * g);
    }
    if id == CENTER {
        let mean = error.iter().sum::<f64>() / n;
        let mut centered = [0.; 3];
        for a in 0..3 {
            if visible[a] {
                let (v, g) = huber(error[a] - mean);
                stats.objective += 0.75 * v;
                centered[a] = g;
            }
        }
        let offset = centered.iter().sum::<f64>() / n;
        for a in 0..3 {
            if visible[a] {
                slope[a] += 0.75 * (centered[a] - offset);
            }
        }
    } else if !matches!(id, HUBER | EMPIRICAL) {
        for (k, (a, b)) in PAIRS.into_iter().enumerate() {
            if !visible[a] || !visible[b] {
                continue;
            }
            let delta = if id == PAIR {
                let (v, g) = huber(error[a] - error[b]);
                stats.objective += 0.75 / n * v;
                0.75 / n * g
            } else {
                let d = rank[a] - rank[b];
                let v = d.abs().min(1.) - d.signum() * (q[a] - q[b]);
                stats.rank_scale += coeff[k];
                if d == 0. || v <= 0. {
                    continue;
                }
                let (cost, g) = huber(v);
                let weight = coeff[k] / (n - 1.);
                stats.objective += weight * cost;
                -d.signum() * weight * g
            };
            slope[a] += delta;
            slope[b] -= delta;
        }
    }
    (stats, slope)
}
