//! Backtracking for penalized log loss. Both policy fits and classifiers start from a Newton direction and check a candidate on the full sample.

use super::{Error, Linear};

pub(super) enum Change {
    Reduced,
    Roundoff,
}

impl<const N: usize, const K: usize> Linear<N, K> {
    pub(super) fn add_scaled(&mut self, scale: f64, other: &Self) {
        for (v, d) in self
            .weights
            .iter_mut()
            .flatten()
            .zip(other.weights.iter().flatten())
        {
            *v += scale * d;
        }
    }

    // Commit only successful steps. Both solvers reuse the old model buffer for the next trial.
    pub(super) fn backtrack(
        &mut self,
        candidate: &mut Self,
        direction: &Self,
        loss: f64,
        gain: f64,
        mut objective: impl FnMut(&Self) -> Result<f64, Error>,
    ) -> Result<Change, Error> {
        if !gain.is_finite() || gain < 0. {
            return Err(Error::NonFinite);
        }
        // Loss and penalty are nonnegative. Start below the upper bound for the required decrease even with a very strong prior.
        let initial = if gain > 0. {
            (2. * (loss / gain)).min(1.)
        } else {
            1.
        };
        let mut scale = initial;
        let noise = 16. * f64::EPSILON * (1. + loss);
        loop {
            candidate.weights.copy_from_slice(self.weights());
            candidate.add_scaled(scale, direction);
            if let Ok(next) = objective(candidate) {
                // Allow a full step when the loss change is too small to measure. The caller decides whether to check the gradient again.
                if scale == 1. && gain <= noise && next <= loss + noise {
                    std::mem::swap(self, candidate);
                    return Ok(Change::Roundoff);
                }
                if next < loss && next <= loss - 0.25 * scale * gain {
                    std::mem::swap(self, candidate);
                    return Ok(Change::Reduced);
                }
            }
            scale *= 0.5;
            if scale == 0. || scale < initial * f64::EPSILON {
                return Err(Error::NoConvergence);
            }
        }
    }
}
