//! Strong reference. Compute both value estimates on one scan of each discovery order.

use crate::{
    input::{HIGH, LOW},
    sampler::Plan,
};

pub struct Paid {
    pub total: u64,
    pub counts: Vec<u64>,
}

impl Paid {
    pub fn new(prior: &[u64], plan: &Plan) -> Self {
        Self {
            total: prior.iter().sum(),
            counts: plan.needs().iter().map(|&i| prior[i]).collect(),
        }
    }
}

struct Control<'a> {
    p: &'a Paid,
    m: &'a [u64],
    q: &'a [f64],
    c: f64,
    g: f64,
    repeat: f64,
}

impl Control<'_> {
    fn order<'a>(&self, list: impl Iterator<Item = &'a usize>, seen: &mut [u8], epoch: u8) -> f64 {
        let total = self.p.total as f64;
        let ratio = 1. / total;
        let u = LOW as f64 / HIGH as f64;
        let v = (HIGH - LOW) as f64 / HIGH as f64;
        let mut remaining = seen.len();
        let (mut one, mut two, mut three) = (0., 0., 0.);
        let (mut primary, mut base, mut score, mut norm) = (0., 0., 0., 0.);
        let (mut mass, mut diff, mut sum, mut moment) = (0., 0., 0., 0.);
        let (mut count, mut b, mut g) = (0, 0., 1.);
        for &i in list {
            if seen[i] == epoch {
                continue;
            }
            seen[i] = epoch;
            remaining -= 1;
            let q = self.q[i];
            let height = self.m[i] as f64 / HIGH as f64;
            if count != 0 {
                let r = primary / (g + diff);
                let s = base / (g + (self.c - u) * b);
                score += r * diff * (moment / mass) - s * (self.c - u) * sum;
                primary = r * g * (1. - height) / v;
                base = s * g * (1. - self.c) / v;
                score += q * g * (r * (height - u) / v - s * (self.c - u) / v);
                if remaining == 0 {
                    score += q * self.g * (primary - base);
                    primary *= self.repeat;
                    base *= self.repeat;
                }
            }
            let p = self.p.counts[i] as f64 * ratio;
            count += self.p.counts[i];
            b = count as f64 * ratio;
            sum += p * q;
            diff += p * (height - u);
            mass += p * height;
            moment += p * height * q;
            g = (self.p.total - count) as f64 * ratio + u * b;
            let h = self.g / g;
            let repeat = v * b;
            let next = h * (one + repeat * h);
            three += two;
            two = next;
            one += h;
            let w = h * (three + repeat * two) * if remaining == 0 { repeat } else { 1. };
            primary += w;
            base += w;
            norm += w;
            if remaining == 0 {
                break;
            }
        }
        (score + primary * moment / mass - base * sum / b) / norm
    }
}

pub fn joint(plan: &Plan, p: &Paid, m: &[u64], q: &[f64], center: u64, offsets: &[usize]) -> f64 {
    let b = p.counts.iter().sum::<u64>() as f64 / p.total as f64;
    let repeat = b * ((HIGH - LOW) as f64 / HIGH as f64);
    let scan = Control {
        p,
        m,
        q,
        c: center as f64 / HIGH as f64,
        g: 1. - repeat,
        repeat,
    };
    let mut seen = vec![0; m.len()];
    let mut total = 0.;
    for &k in offsets {
        let (left, right) = plan.lists().split_at(k);
        let word = right.iter().chain(left).flatten();
        total += scan.order(word.clone(), &mut seen, 2 * k as u8 + 1);
        total += scan.order(word.rev(), &mut seen, 2 * k as u8 + 2);
    }
    total / (offsets.len() * 2) as f64
}
