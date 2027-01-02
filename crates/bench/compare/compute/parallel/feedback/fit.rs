//! Online shared learners. No learner sees validation losses, full teachers
//! outside its quota, or other learners' states.

use crate::{
    signals::{Moments, Sample, subtract},
    tasks::{D, Feature, Menu, Query, World, dot, normalize},
};
use std::{collections::BTreeSet, time::Instant};

pub const STOPS: [usize; 6] = [1, 4, 16, 64, 256, 512];

fn project(v: &mut Feature, cap: f64) -> usize {
    let size = dot(v, v).sqrt();
    assert!(size.is_finite());
    if size > cap {
        v.iter_mut().for_each(|x| *x *= cap / size);
        return 1;
    }
    0
}

pub fn parameters(menu: &Menu, gradient: &[f64]) -> Feature {
    assert_eq!(gradient.len(), menu.p.len());
    let mut out = [0.; D];
    for (features, g) in menu.features.iter().zip(gradient) {
        for i in 0..D {
            out[i] += features[i] * g;
        }
    }
    out
}

struct Fit<'a> {
    method: &'a str,
    rate: f64,
    theta: Feature,
    moments: Moments,
    billed: usize,
    unique: BTreeSet<usize>,
    credit: usize,
    updates: usize,
    projected: usize,
    limited: usize,
}

impl<'a> Fit<'a> {
    fn new(method: &'a str, rate: f64) -> Self {
        Self {
            method,
            rate,
            theta: [0.; D],
            moments: Moments::default(),
            billed: 0,
            unique: BTreeSet::new(),
            credit: 0,
            updates: 0,
            projected: 0,
            limited: 0,
        }
    }

    fn update(&mut self, q: &Query) {
        let menu = &q.menu;
        let n = menu.p.len();
        let gradient = match self.method {
            "prior" => return,
            "quota" | "full" | "quota-fit" | "full-fit" => {
                if self.method.starts_with("quota") {
                    self.credit += Sample::charge(menu);
                    if self.credit < n {
                        return;
                    }
                    self.credit -= n;
                }
                self.billed += n;
                self.unique.extend(q.ids.iter().copied());
                self.updates += 1;
                if self.method.ends_with("-fit") {
                    self.moments.full(q);
                    return;
                }
                let mass = menu
                    .p
                    .iter()
                    .zip(&q.teacher)
                    .map(|(p, &m)| p * m as f64)
                    .collect();
                subtract(menu.student(&self.theta), &normalize(mass))
            }
            method => {
                let sample = Sample::new(q);
                self.billed += sample.labels().len();
                if !q.ids.is_empty() {
                    self.unique
                        .extend(sample.labels().iter().map(|&i| q.ids[i]));
                }
                self.updates += 1;
                if matches!(method, "logfit" | "temperature") {
                    self.moments.observe(&sample, method == "temperature");
                    return;
                }
                sample.gradient(method, &menu.student(&self.theta))
            }
        };
        let mut g = parameters(menu, &gradient);
        if self.method == "limited" {
            self.limited += project(&mut g, 1.);
        }
        for (w, value) in self.theta.iter_mut().zip(g) {
            *w -= self.rate * value;
        }
        self.projected += project(&mut self.theta, 8.);
    }

    fn publish(&mut self) {
        if matches!(
            self.method,
            "logfit" | "temperature" | "quota-fit" | "full-fit"
        ) {
            self.theta = self.moments.solve(self.rate);
            self.projected += project(&mut self.theta, 8.);
        }
    }

    fn read(&self, menu: &Menu) -> Vec<f64> {
        if self.method == "temperature" {
            let power = 1. + self.theta[0];
            normalize(menu.p.iter().map(|p| p.powf(power)).collect())
        } else {
            menu.student(&self.theta)
        }
    }
}

fn mode(p: &[f64]) -> usize {
    (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best })
}

pub fn kl(truth: &[f64], prediction: &[f64]) -> f64 {
    let mut total = 0.;
    for (&a, &b) in truth.iter().zip(prediction) {
        let z = (b - a) / a;
        total += if z.abs() < 1e-5 {
            a * z * z * (0.5 + z * (-1. / 3. + z * (0.25 - 0.2 * z)))
        } else if z.abs() < 0.5 {
            a * (z - z.ln_1p())
        } else {
            a * (a / b).ln() + b - a
        };
    }
    assert!(total >= 0. && total.is_finite());
    total
}

fn metrics(learner: &Fit<'_>, test: &[Query]) -> [f64; 6] {
    let mut out = [0.; 6];
    for q in test {
        let r = learner.read(&q.menu);
        let pi = &q.truth;
        let mut tv = 0.;
        let mut gap = 0.;
        for ((a, b), &m) in pi.iter().zip(&r).zip(&q.teacher) {
            tv += (a - b).abs() / 2.;
            gap += (a - b) * m as f64;
        }
        let selected = mode(&r);
        let best = q.teacher.iter().max().unwrap();
        out[0] += kl(pi, &r);
        out[1] += tv;
        out[2] += gap / q.menu.high as f64;
        out[3] += f64::from(selected == mode(pi));
        out[4] += (best - q.teacher[selected]) as f64 / q.menu.high as f64;
        out[5] += f64::from(selected != mode(&q.menu.p));
    }
    out.map(|x| x / test.len() as f64)
}

pub fn fit(prefix: &str, world: &World, method: &str, rate: f64) {
    let mut learner = Fit::new(method, rate);
    let mut start = 0;
    let mut time = 0;
    for stop in STOPS {
        let clock = Instant::now();
        for q in &world.train[start..stop] {
            learner.update(q);
        }
        learner.publish();
        time += clock.elapsed().as_nanos();
        let [loss, tv, gap, agreement, regret, changed] = metrics(&learner, &world.test);
        let unique = if world.train[0].ids.is_empty() {
            learner.billed
        } else {
            learner.unique.len()
        };
        let weights = learner.theta.map(|x| x.to_string()).join(",");
        println!(
            "{prefix}\t{method}\t{rate}\t{stop}\t{}\t{unique}\t{}\t{}\t{}\t{loss}\t{tv}\t{gap}\t{agreement}\t{regret}\t{changed}\t{time}\t{weights}",
            learner.billed, learner.updates, learner.projected, learner.limited
        );
        start = stop;
    }
}
