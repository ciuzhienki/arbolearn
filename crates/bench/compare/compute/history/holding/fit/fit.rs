//! One full-batch update through detached targets. Averaging has separate storage.
use crate::rows::*;
use std::array;

pub const MODES: [&str; 8] = ["D", "I", "H14", "H100", "R", "G", "D2", "S"];
pub const RATES: [f64; 3] = [0.001, 0.004, 0.016];
pub const TIMES: [usize; 8] = [144, 192, 240, 288, 576, 768, 960, 1152];
pub const MAIN: [usize; 2] = [192, 768];

type Hidden = [[f64; WIDTH]; LIVE];

fn forward(w: &Weights, x: &[[f64; FEATURES]; LIVE]) -> (Hidden, Scores) {
    let hidden: Hidden = array::from_fn(|s| {
        let mut row = [0.; WIDTH];
        row.copy_from_slice(&w[512..HEAD]);
        for (&v, weights) in x[s].iter().zip(w.as_chunks::<WIDTH>().0) {
            for (h, weight) in row.iter_mut().zip(weights) {
                *h += v * weight;
            }
        }
        assert!(row.iter().all(|v| v.is_finite()));
        row.map(|v| v.max(0.))
    });
    let q = array::from_fn(|i| {
        let a = i % 4;
        let start = HEAD + a * WIDTH;
        let y = hidden[i / 4]
            .iter()
            .zip(&w[start..])
            .fold(w[BIAS + a], |s, (h, z)| s + h * z);
        assert!(y.is_finite());
        y
    });
    (hidden, q)
}

fn gradient(w: &Weights, x: &[[f64; FEATURES]; LIVE], hidden: &Hidden, err: &Scores) -> Weights {
    let mut g = [0.; BIAS + 4];
    for (s, h) in hidden.iter().enumerate() {
        let mut back = [0.; WIDTH];
        for a in 0..4 {
            let delta = err[s * 4 + a];
            g[BIAS + a] += delta;
            for k in 0..WIDTH {
                let i = HEAD + a * WIDTH + k;
                g[i] += delta * h[k];
                back[k] += delta * w[i];
            }
        }
        for k in 0..WIDTH {
            if h[k] <= 0. {
                back[k] = 0.;
            }
        }
        let inputs = x[s].iter().copied().chain([1.]);
        for (d, row) in inputs.zip(g.as_chunks_mut::<WIDTH>().0) {
            for (out, v) in row.iter_mut().zip(back) {
                *out += d * v
            }
        }
    }
    g
}

fn power(mut x: f64, mut k: usize) -> f64 {
    let mut y = 1.;
    while k != 0 {
        if k % 2 == 1 {
            y *= x
        }
        k /= 2;
        x *= x;
    }
    y
}

fn one_step(bank: &Bank, v: &Values) -> Scores {
    array::from_fn(|j| {
        let s = j / 4;
        bank[j].external(s, v) + bank[j].p[s] * v[s]
    })
}

pub struct Learner {
    w: Weights,
    first: Weights,
    second: Weights,
    saved: Option<Box<Scores>>,
    period: usize,
    mode: &'static str,
    rate: f64,
    pub low: f64,
    pub high: f64,
    pub clipped: usize,
}

impl Learner {
    pub fn new(initial: Weights, code: usize, rate: usize) -> Self {
        let period = match MODES[code] {
            "H14" => 14,
            "H100" => 100,
            _ => 0,
        };
        Self {
            w: initial,
            first: [0.; BIAS + 4],
            second: [0.; BIAS + 4],
            saved: (period > 0).then(|| Box::new([0.; 44])),
            period,
            mode: MODES[code],
            rate: RATES[rate],
            low: f64::INFINITY,
            high: f64::NEG_INFINITY,
            clipped: 0,
        }
    }

    fn slope(&mut self, q: f64, label: f64, times: u32) -> f64 {
        self.low = self.low.min(label);
        self.high = self.high.max(label);
        let d = q - label;
        assert!(d.is_finite());
        if d.abs() > 1. {
            self.clipped += times as usize
        }
        d.clamp(-1., 1.) * f64::from(times)
    }

    pub fn errors(&mut self, case: &Case<'_>, bank: &Bank, q: &Scores, t: usize) -> Scores {
        if self.mode == "S" {
            let labels = **self.saved.get_or_insert_with(|| {
                let (_, _, _, v) = direct(bank, &case.order);
                Box::new(one_step(bank, &v))
            });
            return array::from_fn(|j| self.slope(q[j], labels[j], 1));
        }
        if let Some(saved) = &mut self.saved
            && (t - 1).is_multiple_of(self.period)
        {
            **saved = *q;
        }
        let target = self.saved.as_deref().unwrap_or(q);
        let mut v: Values = array::from_fn(|s| target[best(q, s, &case.order)]);
        if self.mode == "D2" {
            let next = one_step(bank, &v);
            v = array::from_fn(|s| next[best(&next, s, &case.order)]);
        }
        if self.mode == "I" {
            return array::from_fn(|i| {
                let mut y = 0.;
                for (j, &count) in bank[i].count.iter().enumerate() {
                    if count != 0 {
                        let label = if j < LIVE {
                            0.99 * v[j]
                        } else {
                            f64::from(j == LIVE + 1)
                        };
                        y += self.slope(q[i], label, count)
                    }
                }
                y / case.n as f64
            });
        }
        let mut result = [0.; 44];
        for (s, &winner) in v.iter().enumerate() {
            let offset = 4 * s;
            let out: [f64; 4] = array::from_fn(|a| bank[offset + a].external(s, &v));
            let mut r = [0.; 4];
            let mut value = winner;
            if matches!(self.mode, "G" | "R") {
                r = array::from_fn(|a| out[a] / bank[offset + a].leave);
                value = r.into_iter().fold(f64::NEG_INFINITY, f64::max);
            }
            for a in 0..4 {
                let i = offset + a;
                let label = if self.mode == "R" {
                    r[a]
                } else {
                    out[a] + bank[i].p[s] * value
                };
                result[i] = self.slope(q[i], label, 1);
            }
        }
        result
    }

    pub fn update(&mut self, c: &Case<'_>, bank: &Bank, t: usize) {
        let (hidden, q) = forward(&self.w, &c.inputs);
        let e = self.errors(c, bank, &q, t);
        let g = gradient(&self.w, &c.inputs, &hidden, &e);
        let b1 = 1. - power(0.9, t);
        let b2 = 1. - power(0.999, t);
        for (i, d) in g.into_iter().enumerate() {
            let x = d / 44.;
            self.first[i] = 0.9 * self.first[i] + 0.1 * x;
            self.second[i] = 0.999 * self.second[i] + 0.001 * x * x;
            self.w[i] -= self.rate * (self.first[i] / b1) / ((self.second[i] / b2).sqrt() + 1e-5);
            assert!(self.w[i].is_finite() && self.second[i].is_finite());
        }
    }

    pub fn add(&self, total: &mut Weights) {
        for (x, y) in total.iter_mut().zip(&self.w) {
            *x += y
        }
    }

    pub fn export(&self, c: &Case<'_>, total: Option<&Weights>) -> Scores {
        if let Some(sum) = total {
            forward(&sum.map(|v| v / 9.), &c.inputs).1
        } else {
            forward(&self.w, &c.inputs).1
        }
    }
}
