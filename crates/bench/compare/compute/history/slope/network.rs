//! One gradient from each half. The direction uses their mean, with labels detached.
use crate::learn::{Model, PARAMS};
use crate::task::{ACTIONS, GAMMA, Row, Sample, TRAIN, features};
use std::array;

pub type Batch = [[Sample; ACTIONS]; TRAIN];
pub type Pair = [Batch; 2];
type Values = [Row; TRAIN];
const K: usize = 32;
const W: usize = 4 * K;
const B: usize = W + ACTIONS * K;
const COUNT: f64 = (ACTIONS * TRAIN) as f64;

struct Point {
    x: [f64; 4],
    h: [f64; K],
    y: Row,
}

impl Point {
    fn new(m: &Model, row: usize) -> Self {
        let [x, t, b] = features(row);
        let x = [x, t, b, 1.];
        let h = array::from_fn(|j| {
            (0..3)
                .fold(m[3 * K + j], |s, i| s + m[i * K + j] * x[i])
                .max(0.)
        });
        let y = array::from_fn(|a| (0..K).fold(m[B + a], |s, j| s + m[W + a * K + j] * h[j]));
        Self { x, h, y }
    }

    fn accumulate(&self, m: &Model, residual: Row, gradient: &mut Model) {
        for (a, r) in residual.iter().enumerate() {
            gradient[B + a] += r;
        }
        for j in 0..K {
            if self.h[j] > 0. {
                let mut back = 0.;
                for (a, r) in residual.iter().enumerate() {
                    let k = W + a * K + j;
                    gradient[k] += self.h[j] * r;
                    back += m[k] * r;
                }
                for (i, x) in self.x.iter().enumerate() {
                    gradient[i * K + j] += x * back;
                }
            }
        }
    }

    fn directional(&self, m: &Model, g: &Model) -> Row {
        let mut out = [g[B], g[B + 1], g[B + 2]];
        for j in 0..K {
            if self.h[j] > 0. {
                let dh = (0..4).fold(0., |s, i| s + self.x[i] * g[i * K + j]);
                for (a, z) in out.iter_mut().enumerate() {
                    let k = W + a * K + j;
                    *z += g[k] * self.h[j] + m[k] * dh;
                }
            }
        }
        out
    }
}

pub fn scores(m: &Model, i: usize) -> Row {
    Point::new(m, i).y
}

fn dot(a: &Model, b: &Model) -> f64 {
    a.iter().zip(b).fold(0., |s, (x, y)| s + x * y)
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Report {
    pub signal: f64,
    pub norm2: f64,
    pub anomaly: bool,
    pub curvature: f64,
    pub rate: f64,
}

pub fn ratio(d: f64, c: f64) -> f64 {
    assert!(
        d.is_finite() && c.is_finite() && c >= 0.,
        "disqualified by signal or curvature"
    );
    let r = if c == 0. { 0. } else { d.max(0.) / c };
    assert!(
        r.is_finite(),
        "disqualified by step overflow with D={d}, C={c}"
    );
    r
}

struct Adam {
    mean: Model,
    second: Model,
}

impl Adam {
    fn apply(&mut self, m: &mut Model, g: &Model, step: i32, rate: f64) {
        let b = 1. - 0.9_f64.powi(step);
        let v = 1. - 0.999_f64.powi(step);
        for (i, x) in m.iter_mut().enumerate() {
            self.mean[i] = 0.9 * self.mean[i] + 0.1 * g[i];
            self.second[i] = 0.999 * self.second[i] + 0.001 * g[i] * g[i];
            *x -= rate * (self.mean[i] / b) / ((self.second[i] / v).sqrt() + 1e-8);
        }
    }
}

pub struct Fit {
    pub m: Model,
    code: usize,
    fraction: f64,
    adam: Option<Box<Adam>>,
    frozen: Option<Box<Values>>,
}

impl Fit {
    pub fn new(m: Model, code: usize, fraction: f64) -> Self {
        assert!(code <= 18 && (0.0..=1.).contains(&fraction));
        let adam = ((2..18).contains(&code)).then(|| {
            Box::new(Adam {
                mean: [0.; PARAMS],
                second: [0.; PARAMS],
            })
        });
        let frozen = (adam.is_some() && (code - 2) % 8 >= 4)
            .then(|| Box::new(array::from_fn(|i| scores(&m, i))));
        Self {
            m,
            code,
            fraction,
            adam,
            frozen,
        }
    }

    pub fn step(&mut self, pair: &Pair, t: usize) -> Report {
        let current: [Point; TRAIN] = array::from_fn(|i| Point::new(&self.m, i));
        let continuation: [f64; TRAIN] = array::from_fn(|i| {
            let q = current[i].y;
            let a = (1..ACTIONS).fold(0, |a, b| if q[b] > q[a] { b } else { a });
            GAMMA * self.frozen.as_ref().map_or(q[a], |f| f[i][a])
        });
        let split = self.code == 0;
        let mut g = [0.; PARAMS];
        let mut other = [0.; PARAMS];
        for (i, p) in current.iter().enumerate() {
            let half = |k: usize| -> Row {
                array::from_fn(|a| {
                    let sample = pair[k][i][a];
                    let y = sample.reward + sample.next.map_or(0., |j| continuation[j]);
                    let e = p.y[a] - y;
                    if (10..18).contains(&self.code) {
                        e.clamp(-1., 1.)
                    } else {
                        e
                    }
                })
            };
            let first = half(0);
            let second = half(1);
            if split {
                p.accumulate(&self.m, first, &mut g);
                p.accumulate(&self.m, second, &mut other);
            } else {
                let mean = array::from_fn(|a| (first[a] + second[a]) * 0.5);
                p.accumulate(&self.m, mean, &mut g);
            }
        }
        for v in &mut g {
            *v /= COUNT;
        }
        if let Some(adam) = &mut self.adam {
            let rate = [0.004, 0.008, 0.016, 0.032][(self.code - 2) % 4];
            adam.apply(&mut self.m, &g, t as i32, rate);
            if let Some(frozen) = &mut self.frozen
                && t.is_multiple_of(14)
            {
                **frozen = array::from_fn(|i| scores(&self.m, i));
            }
            assert!(self.m.iter().all(|x| x.is_finite()));
            return Report {
                rate,
                ..Report::default()
            };
        }
        let signal = if split {
            for v in &mut other {
                *v /= COUNT;
            }
            let d = dot(&g, &other);
            for i in 0..PARAMS {
                g[i] = (g[i] + other[i]) * 0.5;
            }
            d
        } else {
            dot(&g, &g)
        };
        let norm2 = if split { dot(&g, &g) } else { signal };
        let curvature = current
            .iter()
            .flat_map(|p| p.directional(&self.m, &g))
            .fold(0., |s, y| s + y * y)
            / COUNT;
        let rate = ratio(signal, curvature) * if self.code == 18 { self.fraction } else { 1. };
        for (v, z) in self.m.iter_mut().zip(&g) {
            *v -= rate * z;
        }
        assert!(self.m.iter().all(|x| x.is_finite()) && norm2.is_finite());
        Report {
            signal,
            anomaly: curvature == 0. && g.iter().any(|x| *x != 0.),
            norm2,
            curvature,
            rate,
        }
    }
}
