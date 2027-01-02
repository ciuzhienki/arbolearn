//! Forward discounted visits, replayed in reverse to meet the baseline value at the correct depth.

use super::{Error, Plan};

// A rare live path can still carry a large reward. Express one visit as an exact power of two so multiplying many discounts need not lose the path before its contribution is computed.
const ONE: f64 = 1. / f64::MIN_POSITIVE;

#[derive(Clone, Copy)]
pub(super) enum Starts<'a> {
    Point(usize),
    Mix(&'a [f64], f64),
}

impl<'a> Starts<'a> {
    pub(super) fn mixture(weights: &'a [f64], states: usize) -> Result<Self, Error> {
        if weights.len() != states {
            return Err(Error::Shape);
        }
        let mass = crate::root::decision_mass(weights.iter().copied()).map_err(|_| Error::Start)?;
        Ok(Self::Mix(weights, mass))
    }

    pub(super) fn value(self, values: &[f64]) -> Result<f64, Error> {
        match self {
            Self::Point(s) => values.get(s).copied().ok_or(Error::Start),
            // The start distribution is valid. Preserve its original weights
            // so a near cancellation uses the same exact ratio as the root.
            Self::Mix(weights, _) => {
                crate::root::evaluate_policy(weights, values).map_err(|_| Error::NonFinite)
            }
        }
    }

    // Starting at a terminal contributes zero return and takes no decisions.
    fn initial(self, plan: &Plan<'_>) -> Result<Vec<f64>, Error> {
        let mut current = vec![0.; plan.ends.len()];
        match self {
            Self::Point(s) => *current.get_mut(s).ok_or(Error::Start)? = ONE,
            Self::Mix(weights, mass) => {
                for ((x, row), &p) in current.iter_mut().zip(plan.rows()).zip(weights) {
                    if !row.actions.is_empty() {
                        // Lift even subnormal weights into the normal range
                        // before dividing, so the visit keeps its correction.
                        *x = (p * ONE) / mass;
                    }
                }
            }
        }
        Ok(current)
    }
}

pub(super) fn visits(mass: f64) -> f64 {
    mass * f64::MIN_POSITIVE
}

pub(super) fn weight(mass: f64, advantage: f64) -> f64 {
    if mass < 1. {
        visits(mass * advantage)
    } else {
        visits(mass) * advantage
    }
}

impl Plan<'_> {
    // Transpose of the transition part of a Bellman sweep. Only a live decision can receive credit.
    fn advance(&self, gamma: f64, current: &[f64], next: &mut [f64]) -> Result<bool, Error> {
        next.fill(0.);
        for ((row, cached), &weight) in self.compiled().zip(current) {
            if weight == 0. {
                continue;
            }
            if let Some((state, discount)) = cached
                .map(|edge| edge.transition())
                .or_else(|| row.shared_transition())
            {
                // Splitting and summing the same mass can add an ulp at
                // every step of a cycle and defeat exact repeat detection.
                *next.get_mut(state).ok_or(Error::Shape)? += weight * (gamma * discount);
                continue;
            }
            for &(p, outcomes) in row.actions {
                // Apply the scaled visitation weight before division,
                // preserving tiny actions as in Starts::initial.
                let mass = if row.mass == 1. {
                    weight * p
                } else {
                    (weight * p) / row.mass
                };
                for edge in outcomes {
                    let into = next.get_mut(edge.next).ok_or(Error::Shape)?;
                    *into += (mass * edge.probability) * (gamma * edge.discount);
                }
            }
        }
        let mut live = false;
        for (row, value) in self.rows().zip(next) {
            if row.actions.is_empty() {
                *value = 0.;
            }
            live |= *value > 0.;
        }
        Ok(live)
    }
}

pub(super) struct History {
    blocks: Vec<(usize, Vec<f64>)>,
    end: usize,
    // Only the final block can repeat. The suffix after its last full copy can be short.
    extra: usize,
    pub(super) stopped: usize,
}

impl Plan<'_> {
    pub(super) fn forward(
        &self,
        start: Starts<'_>,
        gamma: f64,
        steps: usize,
    ) -> Result<History, Error> {
        let mut current = start.initial(self)?;
        let mut next = vec![0.; self.ends.len()];
        let mut history = History {
            blocks: Vec::new(),
            end: 0,
            extra: 0,
            stopped: 0,
        };
        // Doubling finds short cycles even if steps is enormous. Cap the block size at sqrt(steps) to keep the same space bound for distributions that never repeat.
        let limit = steps.isqrt().max(1);
        let mut size = 1;
        while history.end < steps {
            let begin = history.end;
            let first = current.clone();
            while history.end - begin < size {
                history.end += 1;
                if history.end == steps || !self.advance(gamma, &current, &mut next)? {
                    history.stopped = steps - history.end;
                    break;
                }
                if next == first {
                    history.extra = steps - history.end;
                    break;
                }
                std::mem::swap(&mut current, &mut next);
            }
            history.blocks.push((begin, first));
            if history.stopped != 0 || history.extra != 0 {
                break;
            }
            size = (size * 2).min(limit);
        }
        Ok(history)
    }
}

impl History {
    // The callback returns true once another Bellman sweep would leave the baseline unchanged. Only then can all remaining full copies of a cycle receive the same advantage at each visit.
    pub(super) fn reverse(
        mut self,
        candidate: &Plan<'_>,
        gamma: f64,
        mut visit: impl FnMut(&[f64], usize) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        let mut block = Vec::new();
        let mut fixed = false;
        while let Some((begin, checkpoint)) = self.blocks.pop() {
            let len = self.end - begin;
            let n = checkpoint.len();
            block.resize(len.checked_mul(n).ok_or(Error::Shape)?, 0.);
            let mut forward = block.chunks_exact_mut(n);
            let mut previous = forward.next().ok_or(Error::Shape)?;
            previous.copy_from_slice(&checkpoint);
            for weights in forward {
                candidate.advance(gamma, previous, weights)?;
                previous = weights;
            }
            let mut copies = 1 + self.extra / len;
            for weights in block.chunks_exact(n).take(self.extra % len).rev() {
                fixed = visit(weights, 1)?;
            }
            while copies > 0 {
                let count = if fixed { copies } else { 1 };
                for weights in block.chunks_exact(n).rev() {
                    fixed = visit(weights, count)?;
                }
                copies -= count;
            }
            self.extra = 0;
            self.end = begin;
        }
        Ok(())
    }
}
