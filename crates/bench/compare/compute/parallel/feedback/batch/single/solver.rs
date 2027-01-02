//! A single posterior request in terminal-first order. No scores outside that order.

#[derive(Clone, Copy)]
pub struct Scores {
    pub count: u64,
    pub student: u64,
    pub teacher: u64,
}

impl Scores {
    fn determinant(self, other: Self) -> (u128, u128) {
        (
            u128::from(self.student) * u128::from(other.teacher),
            u128::from(self.teacher) * u128::from(other.student),
        )
    }

    fn bucket(self) -> i32 {
        let e = self.student.leading_zeros() as i32 - self.teacher.leading_zeros() as i32;
        let below =
            (u128::from(self.teacher) << (-e).max(0)) < (u128::from(self.student) << e.max(0));
        e - i32::from(below)
    }

    fn offset(self, origin: Self) -> f64 {
        let (a, b) = origin.determinant(self);
        let delta =
            a.abs_diff(b) as f64 / (u128::from(self.student) * u128::from(origin.student)) as f64;
        if a < b { -delta } else { delta }
    }
}

struct Slot {
    visible: f64,
    hidden: f64,
    mass: f64,
    gap: f64,
    paid: f64,
    dx: f64,
    accept: f64,
    reject: f64,
}

pub struct Conditional<'a> {
    scores: &'a [Scores],
    slots: Vec<Slot>,
}

impl<'a> Conditional<'a> {
    pub fn new(total: u128, low: u64, high: u64, scores: &'a [Scores]) -> Option<Self> {
        if low == 0 || low > high || total == 0 || scores.is_empty() {
            return None;
        }
        let band = low..=high;
        let width = high - low;
        let mut gap = total.checked_mul(u128::from(high))?;
        let (mut rest, mut pm, mut px) = (total, 0_u128, 0_u128);
        let mut reach = 1.;
        let mut slots = Vec::with_capacity(scores.len());
        for (
            i,
            &Scores {
                count,
                student,
                teacher,
            },
        ) in scores.iter().enumerate()
        {
            if count == 0 || !band.contains(&student) || !band.contains(&teacher) {
                return None;
            }
            let p = u128::from(count);
            rest = rest.checked_sub(p)?;
            // If the scores are constant, valid one-list records have only a terminal.
            if width == 0 {
                if i != 0 {
                    return None;
                }
                continue;
            }
            gap -= p * u128::from(width);
            pm += p * u128::from(student - low);
            let paid = p * u128::from(teacher - low);
            px += paid;
            let visible = if i != 0 {
                let value = reach * student as f64 / width as f64;
                reach *= (high - student) as f64 / width as f64;
                value
            } else {
                0.
            };
            let hidden = reach / (gap + pm) as f64;
            reach = hidden * gap as f64;
            slots.push(Slot {
                visible,
                hidden,
                mass: (p * u128::from(student)) as f64,
                gap: gap as f64,
                paid: paid as f64,
                dx: (gap + px) as f64,
                accept: (teacher - low) as f64 / width as f64,
                reject: (high - teacher) as f64 / width as f64,
            });
        }
        Some(Self { scores, slots })
    }

    pub fn complete(&self) -> Vec<f64> {
        let n = self.scores.len();
        let mut gradient = vec![0.; n];
        let mut tail = vec![0.; n];
        let mut saved = vec![0.; n];
        tail[0] = 1.;
        for (k, slot) in self.slots.iter().enumerate().rev() {
            for j in 0..n {
                let paid = if j <= k { self.slots[j].paid } else { 0. };
                let r = (slot.gap * tail[j] + paid) / slot.dx;
                tail[j] = r * slot.reject;
                saved[j] += slot.hidden * r;
                if j == k {
                    continue;
                }
                let (a, b) = self.scores[k].determinant(self.scores[j]);
                let w = a.abs_diff(b) as f64 / (a as f64 + b as f64);
                let flow = (slot.visible * r + slot.mass * saved[j]) * if a < b { -w } else { w };
                gradient[k] += flow;
                gradient[j] -= flow;
            }
            tail[k] += slot.accept;
        }
        gradient
    }

    // Add a ⊙ Wb − b ⊙ Wᵀa. Prefix sums are built forward to avoid
    // recovering a small prefix by subtracting a large suffix from a total.
    fn add(&self, a: &[f64], b: &[f64], out: &mut [f64], scratch: &mut [(f64, f64)]) {
        let (mut prefix, mut carry, mut first) = (0., 0., 0.);
        for (k, r) in self.slots.iter().enumerate() {
            prefix += r.mass * a[k];
            first += r.paid * b[k];
            let mut here = r.visible * a[k] + r.hidden * prefix;
            if k != 0 {
                out[k] -= b[k] * carry * r.accept;
                here += carry * r.reject;
            }
            let u = here / r.dx;
            scratch[k] = (first, u);
            carry = r.gap * u;
        }
        out[0] -= b[0] * carry;
        let (mut tail, mut saved, mut total) = (b[0], 0., 0.);
        for (k, r) in self.slots.iter().enumerate().rev() {
            let (prefix, t) = scratch[k];
            let value = (r.gap * tail + prefix) / r.dx;
            saved += r.hidden * value;
            total += t;
            out[k] += a[k] * (r.visible * value + r.mass * saved) - b[k] * r.paid * total;
            tail = r.reject * value + r.accept * b[k];
        }
    }
}

mod centered;
mod series;
