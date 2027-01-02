//! Use the same eight discovery orders for a sparse, signed estimate of a logit gradient.

use super::{Point, Readout};

/// Unpaid entries share one factor times the original prior count. The paid entries replace that product.
/// A negative entry is a correction for missing information. Never pass it to a probability sampler.
#[derive(Debug, PartialEq)]
pub struct Training {
    pub value: f64,
    size: usize,
    total: u64,
    scale: f64,
    entries: Vec<(usize, u64, f64)>,
}

// Tiny probabilities can vanish when added individually to the largest one, yet sum to more than the normalization tolerance.
fn normalized(student: &[f64]) -> bool {
    let mut total = 0.;
    let mut lost = 0.;
    for &p in student {
        if !(0.0..=1.).contains(&p) {
            return false;
        }
        let add = p - lost;
        let next = total + add;
        lost = (next - total) - add;
        total = next;
    }
    (total - 1.).abs() <= 1e-10
}

impl Training {
    /// Differentiate cross-entropy in logits. Supply the original prior and a student distribution fixed before the draws.
    /// Preserve the original action order and prior for replay. Checks on paid slots and total weight cannot detect a permutation of unpaid counts.
    pub fn logit_gradient(&self, prior: &[u64], student: &[f64]) -> Result<Vec<f64>, &'static str> {
        if prior.len() != self.size
            || prior.len() != student.len()
            || prior.contains(&0)
            || prior.iter().try_fold(0_u64, |a, &p| a.checked_add(p)) != Some(self.total)
            || !normalized(student)
        {
            return Err("expected the original prior and a student distribution");
        }
        let mut gradient: Vec<_> = student
            .iter()
            .zip(prior)
            .map(|(&x, &p)| x - self.scale * p as f64)
            .collect();
        for &(i, count, mass) in &self.entries {
            if prior.get(i) != Some(&count) {
                return Err("changed paid slot");
            }
            *gradient.get_mut(i).ok_or("missing gradient slot")? =
                *student.get(i).ok_or("missing student slot")? - mass;
        }
        Ok(gradient)
    }

    /// One floating factor for every unpaid count.
    pub fn factor(&self) -> f64 {
        self.scale
    }

    /// Replacements in original menu order, one per paid slot.
    pub fn replacements(&self) -> impl ExactSizeIterator<Item = (usize, f64)> + '_ {
        self.entries.iter().map(|&(i, _, mass)| (i, mass))
    }
}

struct Entry {
    slot: usize,
    before: f64,
    known: f64,
    after: f64,
}

pub(super) struct Trace {
    // All pilots use the same running mean and remaining allowance at each prefix.
    allowance: u64,
    width: u64,
    unit: f64,
    sum: u128,
    common: f64,
    prefix: Vec<Entry>,
    output: Training,
}

pub(super) struct Step {
    pub i: usize,
    pub known: u64,
    pub extra: f64,
    pub incoming: f64,
    pub envelope: f64,
    pub final_discovery: bool,
}

impl Trace {
    pub fn new(plan: &super::Plan) -> Self {
        Self {
            allowance: plan.high - plan.low,
            width: plan.high - plan.low,
            unit: 1. / plan.high as f64,
            sum: 0,
            common: 0.,
            prefix: Vec::with_capacity(plan.needs.len()),
            output: Training {
                value: 0.,
                size: plan.size,
                total: plan.total,
                scale: 0.,
                entries: plan
                    .needs
                    .iter()
                    .zip(&plan.prior)
                    .map(|(&i, &p)| (i, p, 0.))
                    .collect(),
            },
        }
    }

    pub fn target(mut self, value: f64) -> Training {
        self.output.value = value;
        self.output
    }

    // The average of at most u64::MAX heights fits in one height. Keep the sum and debit exact even if the remainder is one integer unit.
    fn center(&self) -> u64 {
        let n = self.prefix.len() as u64;
        if n == 0 || self.allowance == 0 {
            return 0;
        }
        let mean = match u64::try_from(self.sum) {
            Ok(small) => small / n,
            Err(_) => (self.sum / u128::from(n)) as u64,
        };
        self.allowance.min(mean)
    }

    fn close(&mut self, read: &Readout, known: u64, extra: f64, release: f64, center: f64) {
        let Some(last) = self.prefix.last_mut() else {
            return;
        };
        let c = read.stop + center;
        let denominator = read.stop * known as f64 + extra + c * (read.total - known) as f64;
        let known_scale = release / denominator;
        last.after = known_scale;
        self.common += c * known_scale;
    }

    pub fn discover(&mut self, read: &Readout, point: Point, step: Step) {
        let Step {
            i,
            known,
            extra,
            incoming,
            envelope,
            final_discovery,
        } = step;
        let raw = self.center();
        let center = raw as f64 * self.unit;
        // Every term in this release is nonnegative. Compute the small complement before combining the terms.
        let terminal = if final_discovery {
            read.end * point.pass
        } else {
            0.
        };
        let release = incoming * (extra + envelope * (center + read.stop * point.take + terminal));
        self.close(read, known, extra, release, center);
        self.allowance -= raw.saturating_sub(point.increment);
        let magnitude = point.increment.abs_diff(raw) as f64 * self.unit;
        let delta = if point.increment < raw {
            -magnitude
        } else {
            magnitude
        };
        self.sum += u128::from(point.increment);
        self.prefix.push(Entry {
            slot: i,
            before: point.count as f64 * self.common + incoming * envelope * delta,
            known: point.weight * self.unit,
            after: 0.,
        });
    }

    pub fn finish(
        &mut self,
        read: &Readout,
        known: u64,
        extra: f64,
        carry: f64,
        norm: f64,
    ) -> Result<(), &'static str> {
        self.close(read, known, extra, carry, self.center() as f64 * self.unit);
        let factor = 1. / (8. * norm);
        self.output.scale += factor * self.common;
        let mut suffix = 0.;
        for entry in self.prefix.drain(..).rev() {
            suffix += entry.after;
            let out = self
                .output
                .entries
                .get_mut(entry.slot)
                .ok_or("missing paid slot")?;
            out.2 += factor * (entry.before + entry.known * suffix);
        }
        self.sum = 0;
        self.allowance = self.width;
        self.common = 0.;
        Ok(())
    }
}

#[test]
fn student_tail_below_half_a_unit_at_one() {
    let mut p = vec![2.0_f64.powi(-54); (1 << 21) + 1];
    p[0] = 1. - 2.0_f64.powi(-33);
    assert!(normalized(&p));
    p[0] = 1.;
    assert!(!normalized(&p));
    p.reverse();
    assert!(!normalized(&p));
}
