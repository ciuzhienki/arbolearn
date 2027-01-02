//! Bayesian model averaging for a localized change on an unknown smooth trend.

use crate::dynamics::{
    Cell, Counts, Observations, Policy, SITES, TEST, Table, act, position, target,
};
use crate::planner;

pub const CANDIDATES: usize = 63;
const SCALES: [f64; 4] = [0.018, 0.035, 0.07, 0.14];
const NOISE: [f64; 3] = [0.10, 0.14, 0.18];
const GAIN: [f64; 3] = [1., 1.4, 1.8];
const AMPLITUDE: f64 = 0.11;

fn slopes(table: &Table) -> Cell {
    let mut out = Cell::default();
    for group in table.as_chunks::<3>().0 {
        out.add(group[2], 1. / 12.);
        out.add(group[0], -1. / 12.);
    }
    out.p *= 1.5;
    out
}

struct Trend {
    center: f64,
    total: f64,
    scale: f64,
    weights: [f64; SITES],
}

impl Trend {
    fn new(counts: &Counts) -> Self {
        let weights = counts.map(|v| v as f64);
        let total = weights.iter().sum::<f64>();
        let center = weights
            .iter()
            .enumerate()
            .map(|(i, n)| n * position(i))
            .sum::<f64>()
            / total;
        let scale = weights
            .iter()
            .enumerate()
            .map(|(i, n)| n * (position(i) - center).powi(2))
            .sum::<f64>();
        assert!(scale > 0.);
        Self {
            center,
            total,
            scale,
            weights,
        }
    }

    fn project(&self, items: &[f64; SITES]) -> (f64, f64) {
        let mut sum = 0.;
        let mut cross = 0.;
        for (i, &v) in items.iter().enumerate() {
            let term = self.weights[i] * v;
            sum += term;
            cross += term * (position(i) - self.center);
        }
        (sum / self.total, cross / self.scale)
    }
}

struct Shape {
    product: f64,
    energy: f64,
    prediction: [f64; TEST],
}

fn basis(trend: &Trend, signal: &[f64; SITES], width: f64, center: f64) -> Shape {
    let bump = |x: f64| (-0.5 * ((x - center) / width).powi(2)).exp();
    let observed = std::array::from_fn(|i| bump(position(i)));
    let (a, b) = trend.project(&observed);
    let residual = |x: f64, v: f64| v - a - b * (x - trend.center);
    let mut energy = 0.;
    let mut product = 0.;
    for j in 0..SITES {
        let phi = residual(position(j), observed[j]);
        product += trend.weights[j] * signal[j] * phi;
        energy += trend.weights[j] * phi * phi;
    }
    let prediction = std::array::from_fn(|j| residual(target(j), bump(target(j))));
    Shape {
        product,
        energy,
        prediction,
    }
}

struct Component {
    log_evidence: f64,
    effect: [f64; TEST],
}

fn posterior(shapes: &[Shape; TEST], noise: f64) -> Component {
    let logits: [(f64, f64); TEST] = std::array::from_fn(|i| {
        let t = &shapes[i];
        let term = AMPLITUDE * t.product / noise.powi(2);
        let cost = 0.5 * AMPLITUDE.powi(2) * t.energy / noise.powi(2);
        (term - cost, -term - cost)
    });
    let high = logits.iter().fold(0.0_f64, |v, (p, m)| v.max(*p).max(*m));
    // Null prior is one quarter. The remaining mass splits over centers and signs.
    let mut norm = (2 * TEST) as f64 / 3. * (-high).exp();
    let mut values = [0.; TEST];
    for ((p, m), shape) in logits.into_iter().zip(shapes) {
        let (positive, negative) = ((p - high).exp(), (m - high).exp());
        norm += positive + negative;
        for (v, phi) in values.iter_mut().zip(shape.prediction) {
            *v += (positive - negative) * phi;
        }
    }
    Component {
        log_evidence: high + norm.ln(),
        effect: values.map(|v| v / norm),
    }
}

fn mix(components: &[Component], weighted: bool) -> [f64; TEST] {
    let high = components
        .iter()
        .map(|c| c.log_evidence)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut result = [0.; TEST];
    let mut total = 0.;
    for c in components {
        let w = if weighted {
            (c.log_evidence - high).exp()
        } else {
            1.
        };
        total += w;
        for (v, phi) in result.iter_mut().zip(c.effect) {
            *v += w * phi;
        }
    }
    result.map(|v| v / total)
}

struct Fit {
    pooled: Table,
    trend: Trend,
    slope: Cell,
    residuals: [f64; SITES],
}

impl Fit {
    fn new(counts: &Counts, data: &Observations) -> Self {
        let trend = Trend::new(counts);
        let mut pooled = Table::default();
        for (table, n) in data.iter().zip(trend.weights) {
            for (out, item) in pooled.iter_mut().zip(table) {
                out.add(*item, n / trend.total);
            }
        }
        let items = data.map(|t| slopes(&t));
        let (r, sr) = trend.project(&items.map(|v| v.r));
        let (p, sp) = trend.project(&items.map(|v| v.p));
        let slope = Cell { r: sr, p: sp };
        let residuals = std::array::from_fn(|j| {
            let x = position(j) - trend.center;
            (items[j].r - r - sr * x) + 0.2 * (items[j].p - p - sp * x)
        });
        Self {
            pooled,
            trend,
            slope,
            residuals,
        }
    }

    fn deploy(&self, effect: &[f64; TEST], gain: f64) -> Policy {
        std::array::from_fn(|j| {
            let mut delta = self.slope.scaled(target(j) - self.trend.center);
            delta.add(Cell { r: 0.086, p: 0.12 }, effect[j] * gain);
            let table = std::array::from_fn(|i| {
                let mut row = self.pooled[i];
                row.add(delta, (i % 3) as f64 - 1.);
                row.p = if i < 12 { row.p.clamp(0., 1.) } else { 0. };
                row
            });
            act(&table)
        })
    }

    fn shapes(&self, k: usize) -> [Shape; TEST] {
        std::array::from_fn(|i| basis(&self.trend, &self.residuals, SCALES[k], target(i)))
    }
}

fn basic(k: usize, budget: usize, counts: &Counts, data: &Observations) -> Policy {
    match k {
        0 => planner::policy(if budget == 140 { 3 } else { 2 }, counts, data),
        1..=5 => planner::plan(counts, data, [0.06, 0.09, 0.12, 0.18, 0.24][k - 1], 1.),
        6..=7 => planner::policy(k - 2, counts, data),
        _ => panic!("unknown baseline"),
    }
}

pub fn all(budget: usize, counts: &Counts, data: &Observations) -> Vec<Policy> {
    let mut policies: Vec<_> = (0..8).map(|k| basic(k, budget, counts, data)).collect();
    let fit = Fit::new(counts, data);
    policies.push(fit.deploy(&[0.; TEST], 0.));
    let mut components: [Vec<Component>; 3] = std::array::from_fn(|_| Vec::new());
    for scale in 0..4 {
        let shapes = fit.shapes(scale);
        for (i, noise) in NOISE.into_iter().enumerate() {
            let posterior = posterior(&shapes, noise);
            for g in GAIN {
                policies.push(fit.deploy(&posterior.effect, g));
            }
            components[i].push(posterior);
        }
    }
    for weighted in [false, true] {
        for terms in &components {
            let combined = mix(terms, weighted);
            for g in GAIN {
                policies.push(fit.deploy(&combined, g));
            }
        }
    }
    assert_eq!(policies.len(), CANDIDATES);
    policies
}

pub fn one(k: usize, budget: usize, counts: &Counts, data: &Observations) -> Policy {
    assert!(k < CANDIDATES);
    if k < 8 {
        return basic(k, budget, counts, data);
    }
    let fit = Fit::new(counts, data);
    if k == 8 {
        return fit.deploy(&[0.; TEST], 0.);
    }
    let noise = NOISE[k % 9 / 3];
    let effect = if k < 45 {
        posterior(&fit.shapes((k - 9) / 9), noise).effect
    } else {
        let terms: Vec<_> = (0..4).map(|j| posterior(&fit.shapes(j), noise)).collect();
        mix(&terms, k >= 54)
    };
    fit.deploy(&effect, GAIN[k % 3])
}
