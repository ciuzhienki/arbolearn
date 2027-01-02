//! One step on independent menu logits. Only the evaluation sees unpaid multipliers.

use crate::{
    certify::proposal,
    clocks::Observation,
    control::Paid,
    input::{HIGH, LOW, Row},
};

pub const POLICIES: [&str; 10] = [
    "Prior",
    "Dense",
    "Fill",
    "Step",
    "Signed",
    "Budget",
    "Increment",
    "Reverse",
    "Forward",
    "Certified",
];
pub const DIAGNOSE: [&str; 4] = ["Signed1", "Budget1", "Signed4", "Budget4"];

pub struct Truth {
    pub p: Vec<f64>,
    pub target: Vec<f64>,
    pub base: f64,
    pub top: f64,
    pub gain: f64,
    pub lower: f64,
    pub expected: f64,
}

pub fn normalize(mut p: Vec<f64>) -> Vec<f64> {
    let z = p.iter().sum::<f64>();
    for x in &mut p {
        *x /= z;
    }
    p
}

impl Truth {
    pub fn new(row: &Row) -> Self {
        let total = row.prior.iter().sum::<u64>();
        let p = row
            .prior
            .iter()
            .map(|&w| w as f64 / total as f64)
            .collect::<Vec<_>>();
        let weights = row
            .prior
            .iter()
            .zip(&row.multipliers)
            .map(|(&w, &m)| u128::from(w) * u128::from(m));
        let z = weights.clone().sum::<u128>() as f64;
        let target = weights.map(|w| w as f64 / z).collect::<Vec<_>>();
        let base = p.iter().zip(&row.scores).map(|(a, b)| a * b).sum::<f64>();
        let top = row.scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let gain = row.mean - base;
        let (mut lower, mut expected) = (0., 0.);
        for (&u, &t) in p.iter().zip(&target) {
            let miss =
                (((1. - u) * LOW as f64) / ((1. - u) * LOW as f64 + u * HIGH as f64)).powi(4);
            expected += 1. - miss;
            lower += (t - u).powi(2) * miss / (1. - miss);
        }
        assert!(gain >= -1e-12 && lower.is_finite());
        Self {
            p,
            target,
            base,
            top,
            gain,
            lower,
            expected,
        }
    }

    fn step(&self, y: &[f64], rate: f64) -> (Vec<f64>, f64) {
        let mut slope = 0.;
        let mut out = Vec::with_capacity(y.len());
        let mut top = f64::NEG_INFINITY;
        for ((&p, &t), &v) in self.p.iter().zip(&self.target).zip(y) {
            let d = v - p;
            slope += (t - p) * d;
            let logit = p.ln() + rate * d;
            top = top.max(logit);
            out.push(logit);
        }
        for z in &mut out {
            *z = (*z - top).exp();
        }
        (normalize(out), slope)
    }
}

#[derive(Default)]
pub struct Stats {
    n: usize,
    error: f64,
    gain: f64,
    neg: usize,
    wrong: usize,
    worst: f64,
    index: usize,
    score: f64,
    drops: usize,
    tail: f64,
    case: usize,
    regret: f64,
    hit: f64,
    negative: usize,
    risk: f64,
}

impl Stats {
    fn observe(
        &mut self,
        row: &Row,
        t: &Truth,
        y: &[f64],
        policy: &[f64],
        slope: Option<f64>,
    ) -> (f64, f64) {
        assert_eq!(y.len(), t.p.len());
        assert_eq!(policy.len(), t.p.len());
        assert!((y.iter().sum::<f64>() - 1.).abs() < 1e-10);
        assert!((policy.iter().sum::<f64>() - 1.).abs() < 1e-11);
        let (mut err, mut ce, mut change, mut neg, mut best) = (0., 0., 0., 0., 0.);
        for i in 0..y.len() {
            let (p, u, q, v) = (t.p[i], t.target[i], row.scores[i], policy[i]);
            assert!(v > 0.);
            err += (y[i] - u).powi(2);
            ce += u * (v / p).ln();
            change += (v - p) * q;
            neg += (-y[i]).max(0.);
            if q == t.top {
                best += v;
            }
        }
        assert!(ce.is_finite() && err.is_finite() && change.is_finite());
        self.error += err;
        self.gain += ce;
        self.score += change;
        self.hit += best;
        self.regret += t.top - t.base - change;
        self.negative += usize::from(neg > 1e-12);
        self.risk = self.risk.max(neg);
        if ce < -1e-12 {
            self.neg += 1;
            self.wrong += usize::from(slope.is_some_and(|s| s <= 0.));
        }
        self.drops += usize::from(change < -1e-12);
        if self.n == 0 || ce < self.worst {
            self.worst = ce;
            self.index = self.n;
        }
        if self.n == 0 || change < self.tail {
            self.tail = change;
            self.case = self.n;
        }
        self.n += 1;
        (ce, change)
    }

    fn update(&mut self, row: &Row, t: &Truth, y: &[f64], rate: f64) {
        let (policy, slope) = t.step(y, rate);
        self.observe(row, t, y, &policy, Some(slope));
    }

    pub fn print(&self, name: &str) {
        let Self {
            n,
            error,
            gain,
            neg,
            wrong,
            worst,
            index,
            score,
            drops,
            tail,
            case,
            regret,
            hit,
            negative,
            risk,
        } = *self;
        println!(
            "POLICY {name} {n} {error} {gain} {neg} {wrong} {worst} {index} {score} {drops} {tail} {case} {regret} {hit} {negative} {risk}"
        );
    }
}

fn labels(row: &Row, pkt: &Observation) -> (Vec<f64>, Vec<f64>) {
    let trained = pkt.plan.training(&pkt.m, &pkt.q).unwrap();
    let mut budget = row
        .prior
        .iter()
        .map(|&p| p as f64 * trained.factor())
        .collect::<Vec<_>>();
    for (i, value) in trained.replacements() {
        budget[i] = value;
    }
    let signed = pkt.old.signed().expand(&row.prior, pkt.plan.needs());
    (signed, budget)
}

pub fn diagnose(row: &Row, t: &Truth, pkt: &Observation, stats: &mut [Stats; 4]) {
    let (s, b) = labels(row, pkt);
    for (k, (y, rate)) in [(&s, 1.), (&b, 1.), (&s, 4.), (&b, 4.)]
        .into_iter()
        .enumerate()
    {
        stats[k].update(row, t, y, rate);
    }
}

pub fn impute(pkt: &Observation, prior: &[u64], c: f64) -> Vec<f64> {
    let mut q = prior.iter().map(|&p| p as f64 * c).collect::<Vec<_>>();
    for (&i, &m) in pkt.plan.needs().iter().zip(&pkt.m) {
        q[i] = prior[i] as f64 * m as f64;
    }
    normalize(q)
}

pub fn center(p: &Paid, m: &[u64]) -> f64 {
    let mut weight = 0.;
    let mut log = 0.;
    for (&a, &v) in p.counts.iter().zip(m) {
        let w = a as f64 * v as f64;
        weight += w;
        log += w * (v as f64).ln();
    }
    (log / weight).exp()
}

pub fn observe(
    row: &Row,
    t: &Truth,
    pkt: &Observation,
    p: &Paid,
    stats: &mut [Stats; 10],
    step: f64,
    estimate: f64,
) -> Option<f64> {
    let (s, b) = labels(row, pkt);
    let paid = pkt.plan.needs();
    let fill = pkt.old.fill().expand(&row.prior, paid);
    let mut y = t.p.clone();
    let mut basis = vec![0.; paid.len()];
    let mut dot = 0.;
    for (k, &i) in paid.iter().enumerate() {
        basis[k] = 1.;
        let d = pkt.plan.improvement(&pkt.m, &basis).unwrap();
        y[i] += d;
        dot += d * row.scores[i];
        basis[k] = 0.;
    }
    assert!((dot - estimate).abs() < 1e-11);
    let reverse = pkt.plan.redistribute(&row.prior, &pkt.m).unwrap();
    let q = (0..row.prior.len())
        .map(|i| reverse.probability(i).unwrap())
        .collect::<Vec<_>>();
    let c = center(p, &pkt.m);
    let forward = impute(pkt, &row.prior, c);
    let certified = proposal(p.total, &p.counts, &pkt.m, LOW, HIGH);
    let actual = certified
        .map(|(v, _)| impute(pkt, &row.prior, v as f64))
        .unwrap_or_else(|| q.clone());
    for (j, target) in [
        (0, &t.p),
        (1, &t.target),
        (2, &fill),
        (7, &q),
        (8, &forward),
        (9, &actual),
    ] {
        let (gain, change) = stats[j].observe(row, t, target, target, None);
        if j >= 7 {
            assert!(gain >= -1e-12);
        }
        if j == 7 {
            assert!(change >= -1e-12);
        }
        if j == 8 {
            let d = target
                .iter()
                .zip(&t.p)
                .map(|(&a, &u)| a * (a / u).ln())
                .sum::<f64>();
            assert!((gain - d).abs() < 1e-11);
        }
        if let (9, Some((_, floor))) = (j, certified) {
            assert!(gain + 1e-12 >= floor);
        }
    }
    for (j, label, rate) in [(3, &fill, step), (4, &s, 4.), (5, &b, 4.), (6, &y, 4.)] {
        stats[j].update(row, t, label, rate);
    }
    certified.map(|(_, floor)| floor)
}
