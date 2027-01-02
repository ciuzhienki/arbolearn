//! Evaluate a detached target from paid multipliers and a pre-draw student.

#[derive(Clone, Copy, Debug)]
pub enum Read {
    One,
    Average,
    Impute,
}

pub struct Packet<'a> {
    pub p: &'a [f64],
    pub student: &'a [f64],
    pub s: f64,
    // x and the indices in each list address paid slots only.
    pub paid: &'a [usize],
    pub x: &'a [f64],
    pub lists: &'a [Vec<usize>],
}

struct Pilot {
    order: Vec<usize>,
    inverse: f64,
}

impl Packet<'_> {
    fn pilot<const CLIP: bool>(
        &self,
        row: impl Iterator<Item = usize>,
        seen: &mut [bool],
    ) -> Pilot {
        seen.fill(false);
        let mut order = Vec::with_capacity(row.size_hint().0.min(self.paid.len()));
        for i in row {
            if !std::mem::replace(&mut seen[i], true) {
                order.push(i);
            }
        }
        let (mut b, mut extra, mut moment, mut weighted) = (0., 0., 0., 0.);
        let mut carry = 1.;
        let mut inverse = 0.;
        for (j, &i) in order.iter().enumerate() {
            let a = self.paid[i];
            let p = self.p[a];
            let x = self.x[i];
            let ratio = self.student[a] / (p * x);
            let h = if CLIP {
                ratio.clamp(1., self.s.recip())
            } else {
                ratio
            };
            b += p;
            moment += p * h;
            extra += p * (x - self.s);
            weighted += p * (x - self.s) * h;
            let uncovered = (1. - b).max(0.);
            let g = uncovered + self.s * b;
            // Conditional on this discovery order, the last new ticket
            // might stop. Integrate acceptance at repeats in each gap.
            let fail = if j + 1 == order.len() {
                b * (1. - x)
            } else {
                (1. - x) / (1. - self.s)
            };
            inverse += carry * ((1. - fail) * h + fail * weighted / (g + extra));
            carry *= fail * g / (g + extra);
        }
        inverse += carry * (moment / b);
        Pilot { order, inverse }
    }

    fn pilots<const CLIP: bool>(&self, reverse: bool, seen: &mut [bool]) -> Vec<Pilot> {
        self.lists
            .iter()
            .map(|row| {
                if reverse {
                    self.pilot::<CLIP>(row.iter().rev().copied(), seen)
                } else {
                    self.pilot::<CLIP>(row.iter().copied(), seen)
                }
            })
            .collect()
    }

    // Independent reciprocal and inclusion estimates. Unbounded at rare labels.
    pub fn inverse(&self) -> Vec<f64> {
        let mut seen = vec![false; self.x.len()];
        let mut out = vec![0.; self.p.len()];
        let mut on_student = 1.;
        for reverse in [false, true] {
            let rows = self.pilots::<false>(reverse, &mut seen);
            for (j, held) in rows.iter().enumerate() {
                let factor = rows
                    .iter()
                    .enumerate()
                    .filter(|&(index, _)| index != j)
                    .map(|(_, row)| row.inverse)
                    .sum::<f64>()
                    / ((rows.len() - 1) as f64);
                for &i in &held.order {
                    let a = self.paid[i];
                    let p = self.p[a];
                    let term = (self.s + (1. - self.s) * p)
                        * (factor * self.x[i] - self.student[a] / p)
                        / (2 * rows.len()) as f64;
                    out[a] += term;
                    on_student -= term;
                }
            }
        }
        for (y, r) in out.iter_mut().zip(self.student) {
            *y += on_student * r;
        }
        out
    }

    pub fn estimate(&self, mode: Read) -> Vec<f64> {
        assert_eq!(self.x.len(), self.paid.len());
        assert_eq!(self.p.len(), self.student.len());
        assert!(self.lists.len() >= 2);
        assert!(self.s > 0. && self.s < 1.);
        let mut output = vec![0.; self.p.len()];
        let mut seen = vec![false; self.x.len()];
        let mut estimates = 0;
        for reverse in [false, true] {
            let pilots = self.pilots::<true>(reverse, &mut seen);
            let k = pilots.len();
            for index in 0..k {
                let held = match mode {
                    Read::Impute => None,
                    Read::One => Some(k - 1),
                    Read::Average => Some(index),
                };
                let mut inverse = 0.;
                let mut order = Vec::with_capacity(self.paid.len());
                seen.fill(false);
                let mut append = |row: &Pilot| {
                    for &i in &row.order {
                        if !std::mem::replace(&mut seen[i], true) {
                            order.push(i);
                        }
                    }
                    order.len()
                };
                let mut known = 0;
                for (j, pilot) in pilots.iter().enumerate() {
                    if Some(j) != held {
                        known = append(pilot);
                        inverse += pilot.inverse;
                    }
                }
                if let Some(i) = held {
                    append(&pilots[i]);
                }
                assert_eq!(order.len(), self.paid.len());
                let scale = (k - usize::from(held.is_some())) as f64 / inverse;
                self.release(scale, &order, known, &mut output);
                estimates += 1;
                if !matches!(mode, Read::Average) {
                    break;
                }
            }
            if matches!(mode, Read::One) {
                break;
            }
        }
        for x in &mut output {
            *x /= f64::from(estimates);
        }
        output
    }

    fn release(&self, scale: f64, order: &[usize], known: usize, out: &mut [f64]) {
        let s = self.s;
        let d = self.paid.len();
        let mut other = 0.;
        let mut predicted = 0.;
        let mut guess = Vec::with_capacity(self.p.len());
        let mut paid = self.paid.iter().copied().peekable();
        for (a, (&p, &r)) in self.p.iter().zip(self.student).enumerate() {
            let m = (scale * r / p).clamp(s, 1.);
            guess.push(m);
            if paid.next_if_eq(&a).is_none() {
                other += p;
                predicted += p * m;
            }
        }
        assert!(paid.next().is_none());
        // Compute tail totals by addition. Subtracting the heavy head from one
        // would lose tiny unseen weights if the prior is concentrated.
        let mut tail = vec![(other, predicted); d - known + 1];
        for j in (known..d).rev() {
            let a = self.paid[order[j]];
            let (b, t) = tail[j + 1 - known];
            tail[j - known] = (b + self.p[a], t + self.p[a] * guess[a]);
        }

        let (mut b, mut actual) = (0., 0.);
        for &i in &order[..known] {
            let prob = self.p[self.paid[i]];
            b += prob;
            actual += prob * self.x[i];
        }
        let (mut carry, mut eta) = (1., 1.);
        let (mut first, mut second) = (0., 0.);
        let mut coefficients = Vec::with_capacity(tail.len());
        for (j, &(remaining, prediction)) in tail.iter().enumerate() {
            let alpha = (1. - eta) * s;
            let denom = actual + alpha * remaining + eta * prediction;
            let mut next = 0.;
            let mut direct = 0.;
            let mut updated = eta;
            if let Some(&i) = order.get(known + j) {
                let a = self.paid[i];
                let q = (remaining + s * b) / (remaining + actual);
                let gap = self.x[i] - (alpha + eta * guess[a]);
                let prob = self.p[a];
                b += prob;
                actual += prob * self.x[i];
                let fail = if known + j + 1 == d {
                    (1. - self.x[i]) * b
                } else {
                    (1. - self.x[i]) / (1. - s)
                };
                next = carry * q * fail;
                direct = carry * q * gap;
                updated = (eta + gap.min(0.) / (1. - s)).max(0.);
                out[a] += direct;
            }
            let weight = (carry - direct - next) / denom;
            first += weight * alpha;
            second += weight * eta;
            coefficients.push((first, second, weight));
            carry = next;
            eta = updated;
        }

        // Each paid slot receives an affine prefix and one known suffix.
        let mut suffix = 0.;
        for j in (known..=d).rev() {
            let (left, right, weight) = coefficients[j - known];
            if j < d {
                let i = order[j];
                let a = self.paid[i];
                out[a] += self.p[a] * (left + right * guess[a] + suffix * self.x[i]);
            }
            suffix += weight;
        }
        for &i in &order[..known] {
            let a = self.paid[i];
            out[a] += self.p[a] * self.x[i] * suffix;
        }
        let mut paid = self.paid.iter().copied().peekable();
        for (a, y) in out.iter_mut().enumerate() {
            if paid.next_if_eq(&a).is_none() {
                *y += self.p[a] * (first + second * guess[a]);
            }
        }
    }
}
