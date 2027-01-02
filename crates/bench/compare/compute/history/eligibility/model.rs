//! One shared score function for all neural updates. A failed fit never resumes.

pub const WIDTH: usize = 32;
pub const GAMMA: f32 = 0.99;
const P: f32 = GAMMA * 0.8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    H1,
    H100,
    A,
    A0,
    Q,
    C,
    O,
    Table,
}
use Arm::*;
pub const ARMS: [Arm; 8] = [H1, H100, A, A0, Q, C, O, Table];

#[derive(Clone, PartialEq, Debug)]
pub struct Model {
    pub arm: Arm,
    rate: f32,
    pub w: Vec<f32>,
    pub first: Vec<f32>,
    pub second: Vec<f32>,
    pub target: Vec<f32>,
}

pub fn finite(v: &[f32]) -> bool {
    v.iter().fold(true, |ok, x| ok & x.is_finite())
}

impl Model {
    pub fn new(arm: Arm, rate: f32, w: Vec<f32>) -> Self {
        let zeros = |needed| if needed { vec![0.; w.len()] } else { vec![] };
        Self {
            arm,
            rate,
            first: zeros(!matches!(arm, Table | A0)),
            second: zeros(matches!(arm, A | H1 | H100)),
            target: if arm == H100 { w.clone() } else { vec![] },
            w,
        }
    }

    pub fn update(&mut self, step: usize, g: &[f32], delta: f32, reset: bool) -> Option<bool> {
        if !delta.is_finite() || !finite(g) {
            return None;
        }
        let (w, m, v) = (&mut self.w, &mut self.first, &mut self.second);
        let rate = self.rate;
        let c = delta.clamp(-1., 1.);
        let mut capped = false;
        assert_eq!(g.len(), w.len());
        match self.arm {
            H1 | H100 => {
                let (b1, b2) = (0.9_f32, 0.999_f32);
                let bias = (1. - b2.powi(step as i32)).sqrt();
                let correction = bias / (1. - b1.powi(step as i32));
                let eps = 1e-5 * bias;
                for (((x, mi), vi), &gi) in w.iter_mut().zip(m.iter_mut()).zip(v.iter_mut()).zip(g)
                {
                    let d = -c * gi;
                    *mi = b1 * *mi + (1. - b1) * d;
                    *vi = b2 * *vi + (1. - b2) * (d * d);
                    *x -= rate * ((*mi * correction) / (vi.sqrt() + eps));
                }
            }
            A0 => {
                for (x, &gi) in w.iter_mut().zip(g) {
                    let square = gi * gi;
                    if !square.is_finite() {
                        return None;
                    }
                    *x += rate * c * (gi / (square.sqrt() + 0.1));
                }
            }
            Q | C | A | O => {
                for (z, &gi) in m.iter_mut().zip(g) {
                    *z = P * *z + gi;
                }
                if self.arm == A {
                    for (((x, &z), vi), &gi) in w.iter_mut().zip(m.iter()).zip(v.iter_mut()).zip(g)
                    {
                        *vi = P * *vi + (1. - P) * (gi * gi);
                        *x += rate * c * (z / (vi.sqrt() + 0.1));
                    }
                } else {
                    let scale = if self.arm == O {
                        let norm = m.iter().map(|x| x.abs()).sum::<f32>();
                        let factor = 2. * rate * delta.abs().max(1.) * norm;
                        if !factor.is_finite() {
                            return None;
                        }
                        capped = factor > 1.;
                        rate / factor.max(1.)
                    } else {
                        rate
                    };
                    let change = scale * if self.arm == C { c } else { delta };
                    for (x, &z) in w.iter_mut().zip(m.iter()) {
                        *x += change * z;
                    }
                }
            }
            Table => unreachable!(),
        }
        if !(finite(w) & finite(m) & finite(v)) {
            return None;
        }
        if reset && matches!(self.arm, Q | C | A | O) {
            m.fill(0.);
        }
        if self.arm == H100 && step.is_multiple_of(100) {
            self.target.copy_from_slice(w);
        }
        Some(capped)
    }

    pub fn table_step(&mut self, index: usize, delta: f32) -> Option<bool> {
        self.w[index] += self.rate * delta;
        self.w[index].is_finite().then_some(false)
    }
}

pub type Features = [f32; WIDTH];

pub fn hidden(w: &[f32], x: &[f32]) -> Option<Features> {
    let offset = x.len() * WIDTH;
    let mut h = [0.; WIDTH];
    for (&value, row) in x.iter().zip(w[..offset].as_chunks::<WIDTH>().0) {
        for (sum, &weight) in h.iter_mut().zip(row) {
            *sum += value * weight;
        }
    }
    for (sum, &bias) in h.iter_mut().zip(&w[offset..]) {
        *sum += bias;
    }
    if !finite(&h) {
        return None;
    }
    Some(h.map(|x| x.max(0.)))
}

pub fn head(w: &[f32], h: &Features, n: usize, a: usize, actions: usize) -> f32 {
    let start = (n + 1 + a) * WIDTH;
    let mut dot = 0.;
    for (&x, &weight) in h.iter().zip(&w[start..]) {
        dot += x * weight;
    }
    dot + w[w.len() - actions + a]
}

pub fn gradient(w: &[f32], x: &[f32], h: &Features, a: usize, actions: usize, g: &mut [f32]) {
    let start = (x.len() + 1 + a) * WIDTH;
    let mut d = [0.; WIDTH];
    for j in 0..WIDTH {
        if h[j] > 0. {
            d[j] = w[start + j];
        }
    }
    let (bottom, top) = g.split_at_mut(x.len() * WIDTH);
    for (&value, row) in x.iter().zip(bottom.as_chunks_mut::<WIDTH>().0) {
        for (v, &slope) in row.iter_mut().zip(&d) {
            *v = value * slope;
        }
    }
    top.fill(0.);
    top[..WIDTH].copy_from_slice(&d);
    g[start..start + WIDTH].copy_from_slice(h);
    g[w.len() - actions + a] = 1.;
}
