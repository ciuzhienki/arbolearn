//! Experimental joint reply on the actual private request representation.
use super::{Posterior, Prefix, Rng, rank};
use std::collections::HashMap;

struct Pending<'a> {
    student: &'a [u64],
    teacher: &'a [u64],
    labels: [Option<usize>; 2],
}

impl Pending<'_> {
    fn waiting(&self) -> Option<usize> {
        match self.labels {
            [None, None] => Some(2),
            [None, _] => Some(0),
            [_, None] => Some(1),
            _ => None,
        }
    }

    fn accept(&mut self, slot: usize, copies: u128, lo: u64, offset: u128) {
        for (label, scores) in self.labels.iter_mut().zip([self.student, self.teacher]) {
            if label.is_none() && offset < copies * u128::from(scores[slot] - lo) {
                *label = Some(slot);
            }
        }
    }

    fn gap(
        &mut self,
        seen: usize,
        visible: u128,
        tables: &[Prefix; 3],
        plan: &Posterior,
        rng: &mut Rng,
    ) -> Option<()> {
        while let Some(role) = self.waiting() {
            let table = &tables[role];
            let sum = table.accepted[seen - 1];
            if sum == 0 {
                break;
            }
            let r = rank(visible + sum, rng);
            if r >= sum {
                break;
            }
            let slot = match &table.guide {
                Some(index) => index.select(&table.accepted, r)?,
                None => table.accepted[..seen].partition_point(|&end| end <= r),
            };
            let offset = r - if slot == 0 {
                0
            } else {
                table.accepted[slot - 1]
            };
            // Revisit this gap when only one role accepted the hidden hit.
            self.accept(slot, u128::from(plan.counts[slot]), plan.lo, offset);
        }
        Some(())
    }
}

impl Posterior {
    /// Both answers index the paid slice, including the terminal fallback.
    pub fn coupled(
        &self,
        student: &[u64],
        teacher: &[u64],
        rng: &mut Rng,
    ) -> Option<Vec<[usize; 2]>> {
        for scores in [student, teacher] {
            if scores.len() != self.slots.len()
                || scores.iter().any(|&v| v < self.lo || v > self.hi)
            {
                return None;
            }
        }
        let both: Vec<_> = student
            .iter()
            .zip(teacher)
            .map(|(&a, &b)| a.max(b))
            .collect();
        let tables = [student, teacher, &both].map(|s| Prefix::new(self, s));
        let terminal: HashMap<_, _> = self.slots[..self.initial]
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i))
            .collect();
        let width = u128::from(self.hi - self.lo);
        let mut visible = self.upper;
        for &c in &self.counts[..self.initial] {
            visible -= width * u128::from(c);
        }
        let mut seen = self.initial;
        let mut pairs = Vec::with_capacity(self.stops.len());
        for stop in &self.stops {
            let mut pending = Pending {
                student,
                teacher,
                labels: [None; 2],
            };
            while seen < stop.end {
                pending.gap(seen, visible, &tables, self, rng)?;
                if pending.waiting().is_some() {
                    pending.accept(seen, 1, self.lo, rank(width, rng));
                }
                visible -= width * u128::from(self.counts[seen]);
                seen += 1;
            }
            pending.gap(seen, visible, &tables, self, rng)?;
            let last = *terminal.get(&stop.terminal)?;
            pairs.push(pending.labels.map(|winner| winner.unwrap_or(last)));
        }
        Some(pairs)
    }
}
