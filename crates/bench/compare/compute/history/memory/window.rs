//! Mix forecasts using observed successors only. Never give an observation a vote on its own mixture weight.

use crate::loss::Metrics;
use crate::margin::{EMPIRICAL, gradient};
use crate::task::{Row, Sample, TRAIN};

pub const FIXED: usize = 8;
pub const ADAPTIVE: usize = FIXED + 1;

#[derive(Clone, Copy, Default)]
struct Cell {
    reward: f64,
    counts: [f64; 2],
}

struct History {
    decay: f64,
    mass: f64,
    weight: f64,
    evidence: f64,
    cells: [[Cell; 3]; TRAIN],
}

impl History {
    fn observe(
        &mut self,
        i: usize,
        a: usize,
        sample: Sample,
        future: [f64; 2],
        score: bool,
    ) -> f64 {
        let cell = &mut self.cells[i][a];
        cell.reward = self.decay * cell.reward + sample.reward;
        if let Some(next) = sample.next {
            if score {
                let probability = (cell.counts[next % 2] + 0.5) / (self.mass + 1.);
                self.evidence += probability.ln();
            }
            cell.counts = cell.counts.map(|c| c * self.decay);
            cell.counts[next % 2] += 1.;
        }
        (cell.reward + cell.counts[0] * future[0] + cell.counts[1] * future[1])
            / (self.mass * self.decay + 1.)
    }
}

pub struct Method {
    pub visible: usize,
    adaptive: bool,
    bank: Vec<History>,
}

impl Method {
    pub fn new(visible: usize, id: usize) -> Self {
        assert!((2..=3).contains(&visible) && id <= ADAPTIVE);
        let ids = if id < FIXED { id..id + 1 } else { 0..FIXED };
        let weight = 1. / ids.len() as f64;
        let bank = ids
            .map(|i| History {
                decay: if i + 1 == FIXED {
                    1.
                } else {
                    2_f64.powf(-1. / (4 << i) as f64)
                },
                mass: 0.,
                weight,
                evidence: 0.,
                cells: [[Cell::default(); 3]; TRAIN],
            })
            .collect();
        Self {
            visible,
            adaptive: id == ADAPTIVE,
            bank,
        }
    }

    pub fn short(&self) -> f64 {
        assert!(self.adaptive);
        self.bank[..4].iter().map(|h| h.weight).sum()
    }

    fn advance(&mut self, completed: usize) {
        for h in &mut self.bank {
            h.mass = h.mass * h.decay + 1.;
            if self.adaptive {
                h.evidence += h.weight.ln();
            }
        }
        if self.adaptive {
            let peak = self
                .bank
                .iter()
                .map(|h| h.evidence)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.;
            for h in &mut self.bank {
                h.weight = (h.evidence - peak).exp();
                total += h.weight;
                h.evidence = 0.;
            }
            assert!(total.is_finite() && total >= 1.);
            let share = 1. / (completed + 1) as f64;
            for h in &mut self.bank {
                h.weight = (1. - share) * h.weight / total + share / FIXED as f64;
            }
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
        let visible = obs.map(|s| s.reward.is_finite());
        assert_eq!(visible.iter().filter(|v| **v).count(), self.visible);
        let mut labels = [0.; 3];
        for h in &mut self.bank {
            for a in 0..3 {
                if visible[a] {
                    labels[a] += h.weight * h.observe(i, a, obs[a], future, self.adaptive);
                }
            }
        }
        if i + 1 == TRAIN {
            self.advance(step + 1);
        }
        gradient(EMPIRICAL, visible, q, labels, labels, [0.; 3])
    }
}
