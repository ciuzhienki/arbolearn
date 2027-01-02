//! Ordered flow in linear time per occupied dyadic interval.

use super::{List, Posterior, Roles, Slot};

#[derive(Clone, Copy)]
struct Ratio {
    x: u64,
    m: u64,
    bucket: i32,
}

impl Ratio {
    fn new(x: u64, m: u64) -> Self {
        let e = m.leading_zeros() as i32 - x.leading_zeros() as i32;
        let below = (u128::from(x) << (-e).max(0)) < (u128::from(m) << e.max(0));
        Self {
            x,
            m,
            bucket: e - i32::from(below),
        }
    }

    fn offset(self, origin: Self) -> f64 {
        let a = u128::from(self.x) * u128::from(origin.m);
        let b = u128::from(self.m) * u128::from(origin.x);
        let difference = a.abs_diff(b) as f64 / (u128::from(self.m) * u128::from(origin.m)) as f64;
        if a < b { -difference } else { difference }
    }
}

#[derive(Default, Clone)]
struct Basis {
    delta: f64, // Centered numerator. Keep small differences between large integer ratios.
    inverse: f64,
    factors: Roles,
    steps: Roles,
}

struct Action<'a> {
    slots: &'a [Slot],
    lists: &'a [List],
    ends: Vec<usize>,
    column: Vec<Roles>,
    prefix: Vec<Roles>,
    correction: f64,
}

impl<'a> Action<'a> {
    fn new(plan: &Posterior, slots: &'a [Slot], lists: &'a [List]) -> Self {
        let mut cross = 0.0;
        for list in lists {
            cross += list.sum.crossed(list.reach);
        }
        Self {
            slots,
            lists,
            ends: plan.ends().collect(),
            column: vec![Roles::default(); lists.len()],
            prefix: vec![Roles::default(); lists.len()],
            correction: cross / (lists.len() - 2) as f64,
        }
    }

    // Simultaneously apply W to the second factor and W^T to the first.
    fn add(&mut self, values: &[Roles], output: &mut [f64]) {
        let mut terminal = Roles::default();
        for (row, &v) in self.slots.iter().zip(values) {
            terminal += Roles(row.terminal * v.0, row.terminal * v.1);
        }
        let mut known = Roles::default();
        let mut sum = Roles::default();
        let mut start = 0;
        for (l, (&end, list)) in self.ends.iter().zip(self.lists).enumerate() {
            let mut value = list.alpha * known + list.reach * terminal;
            for (slot, &v) in self.slots[start..end].iter().zip(&values[start..end]) {
                value += slot.first * v;
                known += slot.mass * v;
            }
            self.prefix[l] = sum;
            self.column[l] = value;
            sum += value;
            start = end;
        }
        let mut later = Roles::default();
        let mut share = terminal.swapped() * Roles(self.correction, self.correction);
        for l in (0..self.lists.len()).rev() {
            let off = (self.prefix[l] + later).swapped();
            later += self.column[l];
            self.column[l] = off;
            share += self.lists[l].reach * off;
        }

        let mut hidden = Roles::default();
        for l in (0..self.lists.len()).rev() {
            let start = if l == 0 { 0 } else { self.ends[l - 1] };
            for i in start..self.ends[l] {
                let row = &self.slots[i];
                let both = row.first * self.column[l]
                    + row.mass * hidden
                    + Roles(row.terminal, row.terminal) * share;
                output[i] += values[i].0 * both.0 - values[i].1 * both.1;
            }
            hidden += self.column[l] * self.lists[l].alpha;
        }
    }
}

impl Posterior {
    pub fn linear(&self, student: &[u64], teacher: &[u64]) -> Option<Vec<f64>> {
        if !self.valid(student, teacher) {
            return None;
        }
        let d = self.slots.len();
        let mut result = vec![0.0; d];
        let ratios: Vec<_> = teacher
            .iter()
            .zip(student)
            .map(|(&x, &m)| Ratio::new(x, m))
            .collect();
        if ratios.iter().all(|r| r.offset(ratios[0]) == 0.0) {
            return Some(result);
        }
        let mut slots = self.histogram();
        let lists = self.lists(student, teacher, &mut slots);
        let mut action = Action::new(self, &slots, &lists);
        let mut values = vec![Roles::default(); d];
        let mut basis = vec![Basis::default(); d];
        let mut anchors = [None; 128];
        for &r in &ratios {
            anchors[(r.bucket + 64) as usize].get_or_insert(r);
        }
        for origin in anchors.iter().flatten() {
            // h = 2^bucket exactly, for exponents -64 through 63.
            let h = f64::from_bits(((origin.bucket + 1023) as u64) << 52);
            for (&r, item) in ratios.iter().zip(&mut basis) {
                let u = r.x as f64 / r.m as f64 / h;
                let inverse = (1.5 + u).recip();
                let pair = if r.bucket == origin.bucket {
                    Roles(1.0, 0.5 * inverse)
                } else if r.bucket > origin.bucket {
                    Roles(0.0, inverse)
                } else {
                    Roles::default()
                };
                *item = Basis {
                    delta: r.offset(*origin) / h,
                    inverse: 0.5 / u,
                    factors: pair,
                    steps: Roles(1.5 - u, inverse),
                };
            }
            for power in 0..=3 {
                for reverse in [false, true] {
                    for positive in [true, false] {
                        for (value, item) in values.iter_mut().zip(&basis) {
                            let mut pair = if reverse {
                                item.factors.swapped()
                            } else {
                                item.factors
                            };
                            if power == 3 {
                                pair.1 *= item.inverse;
                            }
                            if positive {
                                pair.1 *= item.delta;
                            } else {
                                pair.0 *= -item.delta;
                            }
                            *value = pair;
                        }
                        action.add(&values, &mut result);
                    }
                }
                for item in &mut basis {
                    item.factors.0 *= item.steps.0;
                    if power < 2 {
                        item.factors.1 *= item.steps.1;
                    }
                }
            }
        }
        let k = self.stops.len();
        let scale = 1.0 / (k as f64 * (k - 1) as f64);
        for v in &mut result {
            *v *= scale;
        }
        Some(result)
    }
}
