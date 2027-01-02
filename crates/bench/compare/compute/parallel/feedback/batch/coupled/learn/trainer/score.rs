//! Evaluate frozen models on all actions. This code is never used to form an update.
use super::model::{Weights, input};
use super::signal::normalize;
use super::{Feature, Job, Menu, Method, Method::*};
use std::path::Path;

pub enum Model {
    Power(f64),
    Linear(Feature),
    Neural(Box<Weights>, Method),
}

impl Model {
    pub fn save(&self, path: &Path) {
        let data: &[f64] = match self {
            Self::Power(v) => std::slice::from_ref(v),
            Self::Linear(x) => x,
            Self::Neural(w, _) => &w.0,
        };
        let bytes: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(!path.exists());
        std::fs::write(path, bytes).unwrap();
    }

    pub fn read(job: &Job, path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len() % 8, 0);
        let v: Vec<_> = bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert!(v.iter().all(|t| t.is_finite()));
        match job.method {
            Prior | Power => {
                assert_eq!(v.len(), 1);
                Self::Power(v[0])
            }
            m if m.ridge() => Self::Linear(v.try_into().unwrap()),
            method => Self::Neural(Box::new(Weights(v.try_into().unwrap())), method),
        }
    }

    pub fn probabilities(&self, menu: &Menu, beta: usize) -> Vec<f64> {
        match self {
            Self::Power(a) => normalize(
                menu.rows
                    .iter()
                    .map(|r| (r.count as f64).powf(*a))
                    .collect(),
            ),
            Self::Linear(w) => {
                let mut logits: Vec<_> = menu
                    .rows
                    .iter()
                    .map(|r| {
                        r.features.iter().zip(w).map(|(x, b)| x * b).sum::<f64>()
                            + (r.count as f64).ln()
                    })
                    .collect();
                let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for v in &mut logits {
                    *v = (*v - peak).exp();
                }
                normalize(logits)
            }
            Self::Neural(w, method) => normalize(
                menu.rows
                    .iter()
                    .map(|r| {
                        let raw = w.forward(&input(&r.features, *method), beta);
                        r.count as f64 * raw.score as f64
                    })
                    .collect(),
            ),
        }
    }
}

pub struct Result {
    pub kl: f64,
    pub variation: f64,
    pub expected: f64,
    pub regret: f64,
    pub action: usize,
    pub same: bool,
    pub best: bool,
}

pub fn evaluate(model: &Model, menu: &Menu, beta: usize) -> Result {
    let p = model.probabilities(menu, beta);
    let rows = &menu.rows;
    let teacher = normalize(
        rows.iter()
            .map(|v| v.count as f64 * v.target[beta - 1] as f64)
            .collect(),
    );
    let (mut kl, mut variation, mut expected) = (0., 0., 0.);
    let (mut choice, mut prior, mut best) = (0, 0, 0);
    for (j, r) in rows.iter().enumerate() {
        kl += teacher[j] * (teacher[j] / p[j]).ln();
        variation += 0.5 * (teacher[j] - p[j]).abs();
        expected += p[j] * r.q;
        if p[j] > p[choice] {
            choice = j;
        }
        if r.count > rows[prior].count {
            prior = j;
        }
        if r.q > rows[best].q {
            best = j;
        }
    }
    assert!(kl.is_finite() && kl >= -1e-12);
    let regret = rows[best].q - rows[choice].q;
    Result {
        kl,
        variation,
        expected,
        regret,
        action: rows[choice].id,
        same: choice == prior,
        best: choice == best || regret == 0.,
    }
}
