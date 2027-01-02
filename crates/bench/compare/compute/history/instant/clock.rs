//! An empty target identifies the single-projection path. No frozen weights survive setup.

use super::{super::CpuRun, DecisionLoss, Value, bits, json};

pub const ORDER: [usize; 10] = [1, 7, 14, 28, 0, 1, 7, 14, 28, 0];

pub fn loss(arm: usize) -> DecisionLoss {
    if arm < 5 {
        DecisionLoss::Huber
    } else {
        DecisionLoss::Squared
    }
}

pub struct History {
    period: usize,
    pub copies: usize,
    pub clipped: Vec<u32>,
    pub objective: f64,
    pub peak_gradient: f64,
}

impl History {
    pub fn new(period: usize) -> Self {
        Self {
            period,
            copies: 0,
            clipped: Vec::new(),
            objective: 0.,
            peak_gradient: 0.,
        }
    }

    pub fn activate(&self, run: &mut CpuRun<'_>) {
        if self.period == 1 {
            run.state.target = Vec::new();
        }
    }

    pub fn after(&mut self, t: usize, online: &[f32], target: &mut [f32]) {
        let copy = match self.period {
            0 => t >= 28 && t.is_multiple_of(14),
            1 => false,
            p => t.is_multiple_of(p),
        };
        if copy {
            target.copy_from_slice(online);
            self.copies += 1;
        }
    }

    pub fn observe(&mut self, run: &CpuRun<'_>, objective: f32) {
        let residuals = run.predictions.iter().zip(&run.work.targets);
        assert_eq!(residuals.len(), 30);
        let mask = residuals.enumerate().fold(0, |m, (i, (x, y))| {
            let slope = match run.state.loss {
                DecisionLoss::Huber => (x - y).clamp(-1., 1.),
                DecisionLoss::Squared => x - y,
                _ => unreachable!(),
            };
            assert_eq!(run.slopes[i], slope * (1. / 30.));
            m | (u32::from((x - y).abs() > 1.) << i)
        });
        self.clipped.push(mask);
        self.objective += f64::from(objective);
        let norm = run
            .grad
            .iter()
            .map(|&g| f64::from(g).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(norm.is_finite());
        self.peak_gradient = self.peak_gradient.max(norm);
    }
}

pub fn trace(t: usize, run: &CpuRun<'_>) -> Value {
    let state = &run.state;
    let online = state.shape.export(&state.online.weights).expect("online");
    let target = if state.target.is_empty() {
        Vec::new()
    } else {
        bits(&state.shape.export(&state.target).expect("target"))
    };
    json!([t, bits(&online), target])
}
