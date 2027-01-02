//! Complete, integrated log-score gradient on an existing posterior request.

mod linear;

use super::Posterior;
use std::collections::HashMap;
use std::ops::{Add, AddAssign, Mul};

#[derive(Clone, Copy, Default)]
struct Roles(f64, f64);

impl Roles {
    fn crossed(self, other: Self) -> f64 {
        self.0 * other.1 + self.1 * other.0
    }

    fn swapped(self) -> Self {
        Self(self.1, self.0)
    }
}

impl Add for Roles {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}

impl AddAssign for Roles {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Mul for Roles {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0, self.1 * rhs.1)
    }
}

#[derive(Clone, Default)]
struct Slot {
    mass: Roles,    // Unnormalized hidden acceptance weights.
    first: Roles,   // Nonterminal probability on the discovery list.
    earlier: Roles, // Gap scratch, then the sum over earlier lists.
    terminal: f64,
    mixed: f64,
}

#[derive(Default)]
struct List {
    alpha: Roles,
    reach: Roles, // Terminal on this list.
    sum: Roles,   // Prefix reach, then suffix alpha.
    pairs: f64,   // Distinct later lists.
}

impl Posterior {
    fn valid(&self, student: &[u64], teacher: &[u64]) -> bool {
        let d = self.slots.len();
        self.stops.len() >= 2
            && student.len() == d
            && teacher.len() == d
            && student
                .iter()
                .chain(teacher)
                .all(|&a| (self.lo..=self.hi).contains(&a))
    }

    fn histogram(&self) -> Vec<Slot> {
        let k = self.stops.len();
        let d = self.slots.len();
        let mut slots = vec![Slot::default(); d];
        let mut counts = HashMap::with_capacity(self.initial);
        for stop in &self.stops {
            *counts.entry(stop.terminal).or_insert(0_usize) += 1;
        }
        for (row, i) in slots.iter_mut().zip(&self.slots[..self.initial]) {
            row.terminal = counts[i] as f64 / k as f64;
        }

        slots
    }

    pub fn gradient(&self, student: &[u64], teacher: &[u64]) -> Option<Vec<f64>> {
        if !self.valid(student, teacher) {
            return None;
        }
        let d = self.slots.len();
        let k = self.stops.len();
        let mut result = vec![0.0; d];
        if d == 1 || student == teacher {
            return Some(result);
        }
        let mut slots = self.histogram();
        let mut lists = self.lists(student, teacher, &mut slots);
        let terminal = self.suffix(&mut slots, &mut lists);
        let scale = 1.0 / (k as f64 * (k - 1) as f64);
        let mut skip = Roles::default();
        let mut start = 0;
        for (list, end) in lists.iter().zip(self.ends()) {
            if start == end {
                skip += list.alpha;
                continue;
            }
            for item in &mut slots[..start] {
                item.earlier += item.mass * skip;
            }
            skip = Roles::default();
            for j in start..end {
                let item = &slots[j];
                let later = item.mass * list.sum;
                let total = item.first + later;
                for i in 0..j {
                    let old = &slots[i];
                    let now = if i < start {
                        old.mass * list.alpha
                    } else {
                        old.first
                    };
                    let weight = old.earlier.crossed(total)
                        + now.crossed(later)
                        + (old.mass * list.sum).crossed(item.first)
                        + old.mass.crossed(item.mass) * list.pairs
                        + old.mixed * item.terminal
                        + item.mixed * old.terminal
                        + old.terminal * item.terminal * terminal;
                    let a = u128::from(student[i]) * u128::from(teacher[j]);
                    let b = u128::from(teacher[i]) * u128::from(student[j]);
                    let delta = contrast(a, b) * weight * scale;
                    result[i] += delta;
                    result[j] -= delta;
                }
            }
            for (i, row) in slots[..end].iter_mut().enumerate() {
                row.earlier += if i < start {
                    row.mass * list.alpha
                } else {
                    row.first
                };
            }
            start = end;
        }
        Some(result)
    }

    fn ends(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(self.initial).chain(self.stops.iter().map(|s| s.end))
    }

    fn lists(&self, student: &[u64], teacher: &[u64], slots: &mut [Slot]) -> Vec<List> {
        let mut out = Vec::with_capacity(self.stops.len() + 1);
        let width = u128::from(self.hi - self.lo);
        let mut visible = self.upper;
        let (mut left, mut right) = (self.upper, self.upper);
        let mut prefix = Roles::default();
        let mut start = 0;
        for end in self.ends() {
            let initial = out.is_empty();
            let mut z = Roles(1.0, 1.0);
            for i in start..end {
                let item = &mut slots[i];
                let p = u128::from(self.counts[i]);
                let accept_a = student[i] - self.lo;
                let accept_b = teacher[i] - self.lo;
                let reject_a = self.hi - student[i];
                let reject_b = self.hi - teacher[i];
                item.mass = Roles(
                    (p * u128::from(accept_a)) as f64,
                    (p * u128::from(accept_b)) as f64,
                );
                if !initial {
                    item.earlier = Roles(z.0 / left as f64, z.1 / right as f64);
                    let visible_scale = visible as f64 / width as f64;
                    let direct = item.earlier * Roles(visible_scale, visible_scale);
                    item.first = direct * Roles(accept_a as f64, accept_b as f64);
                    z = direct * Roles(reject_a as f64, reject_b as f64);
                }
                visible -= p * width;
                left -= p * u128::from(reject_a);
                right -= p * u128::from(reject_b);
            }
            let mut list = List {
                sum: prefix,
                ..List::default()
            };
            if !initial {
                list.alpha = Roles(z.0 / left as f64, z.1 / right as f64);
                list.reach = list.alpha * Roles(visible as f64, visible as f64);
                prefix += list.reach;
                for item in slots[start..end].iter_mut().rev() {
                    item.first += item.mass * list.alpha;
                    list.alpha += item.earlier;
                    item.earlier = Roles::default();
                }
            }
            out.push(list);
            start = end;
        }
        out
    }

    fn suffix(&self, slots: &mut [Slot], lists: &mut [List]) -> f64 {
        let mut reach = Roles::default();
        let mut alpha = Roles::default();
        let mut mix = Roles::default();
        let (mut pairs, mut terminal) = (0.0, 0.0);
        let mut end = slots.len();
        for l in (0..lists.len()).rev() {
            let start = match l {
                0 => 0,
                1 => self.initial,
                _ => self.stops[l - 2].end,
            };
            let list = &mut lists[l];
            let others = list.sum + reach;
            for item in &mut slots[start..end] {
                item.mixed = item.first.crossed(others) + item.mass.crossed(mix);
            }
            list.sum = alpha;
            list.pairs = pairs;
            terminal += list.reach.crossed(reach);
            pairs += list.alpha.crossed(alpha);
            mix += list.alpha.swapped() * others;
            alpha += list.alpha;
            reach += list.reach;
            end = start;
        }
        2.0 * terminal * self.stops.len() as f64 / (self.stops.len() - 1) as f64
    }
}

// The numerator can be one even with 128-bit products. The sum may need 129 bits.
pub(super) fn contrast(a: u128, b: u128) -> f64 {
    let ratio = a.abs_diff(b) as f64 / (a as f64 + b as f64);
    if a < b { -ratio } else { ratio }
}
