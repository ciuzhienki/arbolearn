//! A policy with a shared successor can sometimes be represented by
//! one ordinary search edge for all subsequent Bellman sweeps.

use super::{Decision, Error, joint};
use crate::utility::Backup;

pub(super) struct Common {
    next: usize,
    step: Backup<f64>,
    low: f64,
    high: f64,
}

impl Decision<'_> {
    // A common transition needs no exact scalar representation of the
    // mean reward. It also occurs inside a single stochastic action.
    pub(super) fn shared_transition(self) -> Option<(usize, f64)> {
        let mut branches = self.actions.iter().flat_map(|&(_, outcomes)| outcomes);
        let first = branches.next()?;
        branches
            .all(|b| b.discount == first.discount && (b.discount == 0. || b.next == first.next))
            .then_some((first.next, first.discount))
    }
}

impl Common {
    pub(super) fn compile(decision: Decision<'_>) -> Option<Self> {
        let row = decision.actions;
        if row.len() < 2 {
            return None;
        }
        let (next, discount) = decision.shared_transition()?;
        let first = row.first()?.1.first()?;
        let mut low = first.reward;
        let mut high = first.reward;
        let mut fixed = true;
        for &(_, outcomes) in row {
            fixed &= matches!(outcomes, [b] if b.probability == 1.);
            for b in outcomes {
                low = low.min(b.reward);
                high = high.max(b.reward);
            }
        }
        let reward = joint::<false>(row.iter().copied(), 0., &[], 1., (decision.mass, 1.))?;
        let proven = if fixed {
            // With deterministic branches the masses match by construction.
            // Two-factor products suffice even when rewards nearly cancel.
            low == high || {
                let mut error = crate::root::Products::zero();
                for &(p, outcomes) in row {
                    error.add(p, outcomes.first()?.reward);
                    error.add(p, -reward);
                }
                error.sign().is_eq()
            }
        } else {
            let terms = row.iter().flat_map(|&(p, outcomes)| {
                outcomes.iter().map(move |b| (p, b.probability, b.reward))
            });
            crate::root::exact_reward(row.iter().map(|a| a.0), terms, reward)
        };
        proven.then_some(Self {
            next,
            step: Backup { reward, discount },
            low,
            high,
        })
    }

    pub(super) fn transition(&self) -> (usize, f64) {
        (self.next, self.step.discount)
    }

    pub(super) fn value(&self, gamma: f64, values: &[f64]) -> Result<f64, Error> {
        let step = Backup {
            discount: gamma * self.step.discount,
            ..self.step
        };
        let future = *values.get(self.next).ok_or(Error::Shape)?;
        // Combining rewards must not hide an overflowing outcome. Test
        // both extremes with the same rounding as a deterministic edge.
        if self.low != self.high {
            for reward in [self.low, self.high] {
                let extreme = Backup { reward, ..step };
                if !extreme.apply(future).is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        let value = step.apply(future);
        value.is_finite().then_some(value).ok_or(Error::NonFinite)
    }
}
