//! Use one student proxy draw and one teacher draw, on different lists.

use crate::estimator::Packet;

#[derive(Clone, Copy)]
pub enum Pairs {
    First,
    Average,
    Prior,
}

// Minimize KL(u || student) over the feasible family in pairs.md.
// For a feasible student take the largest t, giving the lowest multipliers.
pub fn project(p: &[f64], student: &[f64], s: f64) -> Vec<f64> {
    assert!(!p.is_empty() && p.len() == student.len() && s > 0. && s < 1.);
    let h: Vec<_> = student.iter().zip(p).map(|(&r, &q)| r / q).collect();
    assert!(h.iter().all(|v| *v > 0. && v.is_finite()));
    let low = h.iter().copied().fold(f64::INFINITY, f64::min) / s;
    let high = h.iter().copied().fold(0., f64::max);
    let t = if low < high {
        let logs: Vec<_> = h.iter().map(|v| v.ln()).collect();
        let floor = s.ln();
        let (mut left, mut right) = (low.ln(), high.ln());
        for _ in 0..64 {
            let mid = (left + right) * 0.5;
            if mid <= left || mid >= right {
                break;
            }
            let mut at_floor = 0.;
            let mut at_ceiling = 0.;
            for (&v, &q) in logs.iter().zip(p) {
                at_floor += q * (mid + floor - v).max(0.);
                at_ceiling += q * (v - mid).max(0.);
            }
            if s * at_floor < at_ceiling {
                left = mid;
            } else {
                right = mid;
            }
        }
        left.exp()
    } else {
        low
    };
    h.iter().map(|v| (v / t).clamp(s, 1.)).collect()
}

struct Order {
    slots: Vec<usize>,
    model: Vec<f64>,
    truth: Vec<f64>,
}

impl Packet<'_> {
    // Distribution of the first acceptance given the discovery order.
    // Each gap contributes to all earlier slots. Accumulate its suffix once.
    fn conditional(&self, order: &[usize], m: &[f64], out: &mut [f64]) {
        let mut prefix = Vec::with_capacity(order.len());
        let (mut mass, mut extra) = (0., 0.);
        let mut remaining = 1.;
        for (j, &i) in order.iter().enumerate() {
            let p = self.p[self.paid[i]];
            mass += p;
            extra += p * (m[i] - self.s);
            let g = (1. - mass).max(0.) + self.s * mass;
            let fail = if j + 1 == order.len() {
                mass * (1. - m[i])
            } else {
                (1. - m[i]) / (1. - self.s)
            };
            out[i] += remaining * (1. - fail);
            let gap = remaining * fail / (g + extra);
            prefix.push(gap);
            remaining = gap * g;
        }
        let mut total = 0.;
        for (&i, gap) in order.iter().zip(prefix).rev() {
            total += gap;
            out[i] += self.p[self.paid[i]] * (total * (m[i] - self.s) + remaining / mass);
        }
    }

    fn distributions(&self, row: &[usize], m: &[f64]) -> Order {
        let mut seen = vec![false; m.len()];
        let mut slots = Vec::with_capacity(row.len());
        let mut model = vec![0.; m.len()];
        let mut truth = vec![0.; m.len()];
        for reverse in [false, true] {
            seen.fill(false);
            slots.clear();
            for j in 0..row.len() {
                let i = row[if reverse { row.len() - 1 - j } else { j }];
                if !std::mem::replace(&mut seen[i], true) {
                    slots.push(i);
                }
            }
            self.conditional(&slots, m, &mut model);
            self.conditional(&slots, self.x, &mut truth);
        }
        for &i in &slots {
            model[i] *= 0.5;
            truth[i] *= 0.5;
        }
        Order {
            slots,
            model,
            truth,
        }
    }

    pub fn pairs(&self, mode: Pairs) -> Vec<f64> {
        assert!(self.lists.len() >= 2);
        assert_eq!(self.x.len(), self.paid.len());
        let proxy = match mode {
            Pairs::Prior => vec![self.s; self.p.len()],
            _ => project(self.p, self.student, self.s),
        };
        let z = self.p.iter().zip(&proxy).map(|(p, x)| p * x).sum::<f64>();
        let mut out: Vec<_> = self.p.iter().zip(&proxy).map(|(p, x)| p * x / z).collect();
        let m: Vec<_> = self.paid.iter().map(|&i| proxy[i]).collect();
        let first = matches!(mode, Pairs::First);
        let k = if first { 2 } else { self.lists.len() };
        let orders: Vec<_> = self.lists[..k]
            .iter()
            .map(|row| self.distributions(row, &m))
            .collect();
        let divisor = if first { 1. } else { (k * (k - 1)) as f64 };
        for (j, left) in orders.iter().enumerate() {
            for right in &orders[j + 1..] {
                for &a in &left.slots {
                    for &b in &right.slots {
                        let la = self.x[a] * m[b];
                        let lb = self.x[b] * m[a];
                        let mut weight = left.model[a] * right.truth[b];
                        if !first {
                            weight += left.truth[a] * right.model[b];
                        }
                        let transfer = weight * ((la - lb) / (la + lb)) / divisor;
                        out[self.paid[a]] += transfer;
                        out[self.paid[b]] -= transfer;
                    }
                }
            }
        }
        out
    }
}
