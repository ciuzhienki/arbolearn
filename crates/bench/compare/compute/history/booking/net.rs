//! Dense one-output control. Its target cache and average never share storage.
use crate::Measurement;
use crate::case::{CELLS, Frame, Plan, high, index, position};
use crate::source::draw;
use crate::tables::{observed, supported};
use std::{array, hint::black_box, time::Instant};

pub const CODES: usize = 12;
const WIDTH: usize = 16;
const LEN: usize = 81;
type Model = [f64; LEN];
type Hidden = [f64; WIDTH];

fn start(seed: u64) -> Model {
    array::from_fn(|i| {
        let endpoints = match i {
            0..48 => 19.,
            64..80 => 17.,
            _ => return 0.,
        };
        (2. * draw(seed, i) - 1.) * (6.0_f64 / endpoints).sqrt()
    })
}

fn inputs(k: usize, use_band: bool) -> [f64; 3] {
    let (t, z, j) = position(k);
    [
        t as f64 / 3. - 1.,
        (2. * z as f64 - 5.) / 3.,
        if use_band { 2. * j as f64 - 1. } else { 0. },
    ]
}

fn point(w: &Model, k: usize, aware: bool) -> (Hidden, f64) {
    let [x, y, z] = inputs(k, aware);
    let h = array::from_fn(|j| {
        let u = w[48 + j] + x * w[j] + y * w[16 + j] + z * w[32 + j];
        assert!(u.is_finite());
        u.max(0.)
    });
    let value = (0..WIDTH).fold(w[80], |s, j| s + w[64 + j] * h[j]);
    assert!(value.is_finite());
    (h, value)
}

fn values(w: &Model, aware: bool) -> Frame {
    array::from_fn(|k| point(w, k, aware).1)
}

fn label(q: &Frame, target: &Frame, k: usize, price: f64) -> f64 {
    let (t, z, _) = position(k);
    let j = high(price);
    if t == 6 {
        return price / 4.;
    }
    let left = index(t + 1, z, j);
    let after = |scores: &Frame| {
        let value = if z == 1 { 0. } else { scores[left - 2] };
        value + price / 4.
    };
    if q[left] >= after(q) {
        target[left]
    } else {
        after(target)
    }
}

struct Trainer {
    w: Model,
    sum: Model,
    first: Model,
    second: Model,
    frozen: Option<Frame>,
    rate: f64,
    aware: bool,
    step: usize,
}

impl Trainer {
    fn new(seed: u64, code: usize) -> Self {
        assert!(code < CODES);
        let w = start(seed);
        let aware = code >= 6;
        Self {
            w,
            sum: [0.; LEN],
            first: [0.; LEN],
            second: [0.; LEN],
            frozen: (code % 6 >= 3).then(|| values(&w, aware)),
            rate: [0.004, 0.016, 0.032][code % 3],
            aware,
            step: 0,
        }
    }

    fn advance(&mut self, rows: &[Frame], gap: bool) {
        let points: [(Hidden, f64); CELLS] = array::from_fn(|k| point(&self.w, k, self.aware));
        let q = array::from_fn(|k| points[k].1);
        let target = self.frozen.as_ref().unwrap_or(&q);
        let mut g = [0.; LEN];
        for k in 0..CELLS {
            if !supported(position(k).1, gap) {
                continue;
            }
            let mut avg = 0.;
            for row in rows {
                avg += label(&q, target, k, row[k]);
            }
            let err = q[k] - avg / rows.len() as f64;
            let (h, _) = points[k];
            g[80] += err;
            let [x, y, z] = inputs(k, self.aware);
            for i in 0..WIDTH {
                if h[i] > 0. {
                    let d = err * self.w[64 + i];
                    g[i] += d * x;
                    g[i + 16] += d * y;
                    g[i + 32] += d * z;
                    g[i + 48] += d;
                    g[i + 64] += err * h[i];
                }
            }
        }
        self.step += 1;
        let b1 = 1. - 0.9_f64.powi(self.step as i32);
        let b2 = 1. - 0.999_f64.powi(self.step as i32);
        for (i, d) in g.into_iter().enumerate() {
            let grad = d / observed(gap) as f64;
            self.first[i] = 0.9 * self.first[i] + 0.1 * grad;
            self.second[i] = 0.999 * self.second[i] + 0.001 * grad * grad;
            self.w[i] -= self.rate * (self.first[i] / b1) / ((self.second[i] / b2).sqrt() + 1e-8);
            assert!(self.w[i].is_finite());
        }
        if self.frozen.is_some() && self.step.is_multiple_of(14) {
            self.frozen = Some(values(&self.w, self.aware));
        }
    }

    fn add(&mut self) {
        for (s, w) in self.sum.iter_mut().zip(self.w) {
            *s += w;
        }
    }

    fn export(&self, label: u8) -> Plan {
        let weights = if label == b'M' {
            self.sum.map(|w| w / self.step as f64)
        } else {
            self.w
        };
        Plan {
            data: values(&weights, self.aware).to_vec(),
        }
    }
}

pub fn fit(
    rows: &[Frame],
    seed: u64,
    gap: bool,
    code: usize,
    setting: Option<(usize, u8)>,
) -> Vec<Measurement> {
    let mut outputs = Vec::new();
    let mut now = Instant::now();
    let mut learner = Trainer::new(seed, code);
    let mut train = 0;
    for t in 1..=setting.map_or(256, |p| p.0) {
        learner.advance(rows, gap);
        if setting.is_none_or(|x| x.1 == b'M') {
            learner.add();
        }
        if setting.map_or(t == 128 || t == 256, |p| p.0 == t) {
            black_box(&learner);
            train += now.elapsed().as_nanos();
            for &label in b"LM" {
                if setting.is_some_and(|x| x != (t, label)) {
                    continue;
                }
                let now = Instant::now();
                let plan = black_box(learner.export(label));
                let export = now.elapsed().as_nanos();
                outputs.push(Measurement {
                    key: format!("N{code}.{t}.{}", label as char),
                    fit: train,
                    mean: if label == b'M' { t } else { 0 },
                    export,
                    plan,
                    clipped: 0,
                });
            }
            if setting.is_none() && t == 128 {
                now = Instant::now();
            }
        }
    }
    outputs
}
