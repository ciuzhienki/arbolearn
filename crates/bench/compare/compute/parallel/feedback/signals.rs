//! All sparse learners use the same four-list plan, including its full final ticket.

use crate::{
    estimator::{Packet, Read},
    pairs::Pairs,
    sampler::Plan,
    tasks::{D, Feature, Menu, Query, normalize},
};
use arbolearn::rng::Rng;

const K: usize = 4;

pub struct Sample<'a> {
    pub menu: &'a Menu,
    plan: Plan,
    pub paid: Vec<u64>,
    rng: Rng,
}

impl<'a> Sample<'a> {
    fn design(menu: &Menu) -> (Plan, Rng) {
        let mut rng = Rng::new(menu.seed);
        let plan = Plan::draw(&menu.count, menu.low, menu.high, K, &mut || rng.next_u64()).unwrap();
        (plan, rng)
    }

    pub fn charge(menu: &Menu) -> usize {
        Self::design(menu).0.needs().len()
    }

    pub fn new(query: &'a Query) -> Self {
        let menu = &query.menu;
        let (plan, rng) = Self::design(menu);
        // This is the only teacher access for a sparse update.
        let paid = plan.needs().iter().map(|&i| query.teacher[i]).collect();
        Self {
            menu,
            plan,
            paid,
            rng,
        }
    }

    pub fn labels(&self) -> &[usize] {
        self.plan.needs()
    }

    fn floor(&self) -> f64 {
        self.menu.low as f64 / self.menu.high as f64
    }

    fn scores(&self) -> Vec<f64> {
        self.paid
            .iter()
            .map(|&m| m as f64 / self.menu.high as f64)
            .collect()
    }

    fn inclusion(&self, i: usize) -> f64 {
        let p = self.menu.p[i];
        let hit = p / (self.floor() + (1. - self.floor()) * p);
        let miss = 1. - hit;
        hit * (1. + miss) * (1. + miss * miss)
    }

    pub fn gradient(mut self, name: &str, r: &[f64]) -> Vec<f64> {
        let mut gradient = r.to_vec();
        match name {
            "winner" => {
                let needs = self.labels().to_vec();
                let actions = self
                    .plan
                    .finish(&self.paid, &mut || self.rng.next_u64())
                    .unwrap();
                for i in actions {
                    gradient[needs[i]] -= 1. / K as f64;
                }
                gradient
            }
            "budget" => self
                .plan
                .training(&self.paid, &vec![0.; self.paid.len()])
                .unwrap()
                .logit_gradient(&self.menu.count, r)
                .unwrap(),
            "fill" => {
                let mean = self.paid.iter().sum::<u64>() as f64 / self.paid.len() as f64;
                let mut base: Vec<_> = self.menu.p.iter().map(|p| p * mean).collect();
                for (&i, &m) in self.labels().iter().zip(&self.paid) {
                    base[i] = self.menu.p[i] * m as f64;
                }
                subtract(gradient, &normalize(base))
            }
            "subset" | "hajek" | "inclusion" => {
                // Compare just the paid menu. Inclusion uses the full student.
                let correct = name != "subset";
                if name != "inclusion" {
                    gradient.fill(0.);
                }
                let mut target = Vec::new();
                let mut model = Vec::new();
                for (&i, &m) in self.labels().iter().zip(&self.paid) {
                    let q = if correct { self.inclusion(i) } else { 1. };
                    target.push(self.menu.p[i] * m as f64 / q);
                    model.push(r[i] / q);
                }
                let t = normalize(target);
                let u = normalize(model);
                for (j, &i) in self.labels().iter().enumerate() {
                    if name == "inclusion" {
                        gradient[i] -= t[j];
                    } else {
                        gradient[i] = u[j] - t[j];
                    }
                }
                gradient
            }
            "feedback" | "once" | "impute" | "inverse" | "limited" | "pairs" | "pair"
            | "static" => {
                let x = self.scores();
                let packet = Packet {
                    p: &self.menu.p,
                    student: r,
                    s: self.floor(),
                    paid: self.labels(),
                    x: &x,
                    lists: self.plan.lists(),
                };
                let target = match name {
                    "feedback" => packet.estimate(Read::Average),
                    "once" => packet.estimate(Read::One),
                    "impute" => packet.estimate(Read::Impute),
                    "pairs" => packet.pairs(Pairs::Average),
                    "pair" => packet.pairs(Pairs::First),
                    "static" => packet.pairs(Pairs::Prior),
                    _ => packet.inverse(),
                };
                subtract(gradient, &target)
            }
            _ => panic!("unknown signal {name}"),
        }
    }
}

pub fn subtract(mut a: Vec<f64>, b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    for (g, y) in a.iter_mut().zip(b) {
        *g -= y;
    }
    a
}

// Center each menu separately. Its unknown log normalizer is an intercept.
#[derive(Default)]
pub struct Moments {
    covariance: [Feature; D],
    rhs: Feature,
}

impl Moments {
    pub fn observe(&mut self, sample: &Sample<'_>, temperature: bool) {
        self.add(
            sample.menu,
            sample
                .labels()
                .iter()
                .zip(&sample.paid)
                .map(|(&i, &m)| (i, m, sample.inclusion(i))),
            temperature,
        );
    }

    pub fn full(&mut self, query: &Query) {
        self.add(
            &query.menu,
            query.teacher.iter().enumerate().map(|(i, &m)| (i, m, 1.)),
            false,
        );
    }

    fn add(
        &mut self,
        menu: &Menu,
        rows: impl Iterator<Item = (usize, u64, f64)>,
        temperature: bool,
    ) {
        let mut mean = [0.; D];
        let (mut target, mut mass) = (0., 0.);
        for (i, m, inclusion) in rows {
            let weight = menu.p[i] * m as f64 / inclusion;
            let mut f = menu.features[i];
            if temperature {
                f = [0.; D];
                f[0] = menu.p[i].ln();
            }
            // Incremental weighted centering is invariant to the common log scale.
            let y = (m as f64 / menu.high as f64).ln();
            let fraction = weight / (mass + weight);
            let prev = mean;
            for j in 0..D {
                mean[j] += fraction * (f[j] - prev[j]);
            }
            let w = fraction * mass / menu.high as f64;
            for j in 0..D {
                let delta = w * (f[j] - prev[j]);
                self.rhs[j] += delta * (y - target);
                for k in 0..=j {
                    self.covariance[j][k] += delta * (f[k] - prev[k]);
                }
            }
            target += fraction * (y - target);
            mass += weight;
        }
    }

    pub fn solve(&self, ridge: f64) -> Feature {
        let mut l = self.covariance;
        let mut sol = self.rhs;
        for j in 0..D {
            l[j][j] += ridge;
            for k in 0..=j {
                for i in 0..k {
                    l[j][k] -= l[j][i] * l[k][i];
                }
                if j == k {
                    assert!(l[j][j] > 0.);
                    l[j][j] = l[j][j].sqrt();
                } else {
                    l[j][k] /= l[k][k];
                    sol[j] -= l[j][k] * sol[k];
                }
            }
            sol[j] /= l[j][j];
        }
        for j in (0..D).rev() {
            for k in j + 1..D {
                sol[j] -= l[k][j] * sol[k];
            }
            sol[j] /= l[j][j];
        }
        sol
    }
}
