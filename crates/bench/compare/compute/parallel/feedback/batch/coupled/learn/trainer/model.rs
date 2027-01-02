//! An action-dependent bounded multiplier and a shared CPU optimizer.
use super::{D, Feature, Method};
use arbolearn::rng::Rng;

pub const H: usize = 32;
pub const PARAMETERS: usize = (D + 1) * H;
const UNIT: f64 = 16777216.;

#[derive(Clone)]
pub struct Weights(pub [f64; PARAMETERS]);

pub struct Forward {
    hidden: [f64; H],
    value: f64,
    pub score: u64,
}

impl Default for Weights {
    fn default() -> Self {
        Self([0.; PARAMETERS])
    }
}

impl Weights {
    pub fn new(seed: u64) -> Self {
        let mut weights = Self::default();
        let mut rng = Rng::new(seed);
        for w in &mut weights.0[..D * H] {
            *w = (2. * rng.open01() - 1.) / (D as f64).sqrt();
        }
        weights
    }

    pub fn forward(&self, x: &Feature, beta: usize) -> Forward {
        let mut hidden = [0.; H];
        for (row, &input) in self.0.chunks_exact(H).zip(x) {
            for j in 0..H {
                hidden[j] += input * row[j];
            }
        }
        let mut z = 0.;
        for (v, &w) in hidden.iter_mut().zip(&self.0[D * H..]) {
            *v = v.max(0.);
            z += *v * w;
        }
        let value = z.tanh();
        let score = (UNIT * (beta as f64 * value).exp()).round_ties_even() as u64;
        Forward {
            hidden,
            value,
            score,
        }
    }

    pub fn backward(&self, beta: usize, x: &Feature, f: &Forward, grad: f64, out: &mut Self) {
        let scale = grad * beta as f64 * (1. - f.value * f.value);
        let mut local = [0.; H];
        for (j, &active) in f.hidden.iter().enumerate() {
            out.0[D * H + j] += scale * active;
            if active > 0. {
                local[j] = scale * self.0[D * H + j];
            }
        }
        for (row, &input) in out.0.chunks_exact_mut(H).zip(x) {
            for j in 0..H {
                row[j] += input * local[j];
            }
        }
    }
}

#[derive(Default)]
pub struct Adam {
    m: Weights,
    v: Weights,
    pub updates: i32,
}

impl Adam {
    pub fn step(&mut self, weights: &mut Weights, sum: &Weights, rate: f64) {
        self.updates += 1;
        let m_scale = 1. - 0.9f64.powi(self.updates);
        let v_scale = 1. - 0.999f64.powi(self.updates);
        for i in 0..PARAMETERS {
            let g = sum.0[i] / 8.;
            self.m.0[i] = 0.9 * self.m.0[i] + 0.1 * g;
            self.v.0[i] = 0.999 * self.v.0[i] + 0.001 * g * g;
            let step = (self.m.0[i] / m_scale) / ((self.v.0[i] / v_scale).sqrt() + 1e-8);
            weights.0[i] -= rate * step;
        }
        assert!(weights.0.iter().all(|t| t.is_finite()));
    }
}

#[derive(Default)]
pub struct Ridge {
    gram: [[f64; D]; D],
    rhs: Feature,
}

impl Ridge {
    pub fn add(&mut self, features: &[Feature], target: &[f64], weights: &[f64]) {
        let mut center = [0.; D];
        let mut mean = 0.;
        for ((x, &y), &w) in features.iter().zip(target).zip(weights) {
            mean += y * w;
            for j in 0..D - 1 {
                center[j] += w * x[j];
            }
        }
        for ((x, &y), &w) in features.iter().zip(target).zip(weights) {
            let diff: Feature = std::array::from_fn(|i| x[i] - center[i]);
            for j in 0..D - 1 {
                let a = w * diff[j];
                self.rhs[j] += a * (y - mean);
                for (value, &b) in self.gram[j][..=j].iter_mut().zip(&diff) {
                    *value += a * b;
                }
            }
        }
    }

    pub fn solve(self, penalty: f64) -> Feature {
        let mut a = self.gram;
        let mut x = self.rhs;
        let n = D - 1;
        for i in 0..n {
            for j in 0..i {
                let mut v = a[i][j];
                for t in 0..j {
                    v -= a[i][t] * a[j][t];
                }
                a[i][j] = v / a[j][j];
                x[i] -= a[i][j] * x[j];
            }
            let d = a[i][i] + penalty - a[i][..i].iter().map(|z| z * z).sum::<f64>();
            assert!(d > 0.);
            a[i][i] = d.sqrt();
            x[i] /= a[i][i];
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                x[i] -= a[j][i] * x[j];
            }
            x[i] /= a[i][i];
        }
        assert!(x.iter().all(|v| v.is_finite()));
        x
    }
}

pub fn input(row: &Feature, method: Method) -> Feature {
    if method == Method::Context4 {
        let mut out = *row;
        out[9..23].fill(0.);
        return out;
    }
    if method != Method::Plain4 {
        return *row;
    }
    let mut out = [0.; D];
    out[0] = 2. * row[0];
    out[1] = row[1] * row[1];
    out[4] = row[4];
    out[5] = row[5];
    out[D - 1] = 1.;
    out
}

#[cfg(test)]
#[path = "derivative.rs"]
mod derivative;
