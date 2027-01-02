//! Resolve the successor policy and take one Bellman backup in the same pass.

use super::{Error, TraceSteps, clipped};
use crate::{
    DecisionBatch, RootReadout,
    returns::{sweep::Sweep, validate},
    targets::Probabilities,
};

#[cfg(target_arch = "x86_64")]
mod x86;

struct Actions<'a> {
    steps: TraceSteps<'a>,
    slots: Option<&'a [u32]>,
    width: usize,
    values: &'a [f64],
    policy: Probabilities<'a>,
    scores: &'a [f64],
    eligible: Option<&'a [bool]>,
    gamma: f64,
    lambda: f64,
}

impl RootReadout<'_> {
    /// Read the current search scores and evaluate a Tree Backup or Retrace
    /// path once. The reverse pass looks up only recorded successor slots.
    /// To reuse the gathered edges see [`TraceSteps::from_roots`].
    ///
    /// # Errors
    ///
    /// As for [`TraceSteps::from_roots`] followed by [`crate::TraceBatch::run`].
    pub fn action_returns(
        self,
        steps: TraceSteps<'_>,
        gamma: f64,
        lambda: f64,
    ) -> Result<Vec<f64>, Error> {
        validate(gamma, lambda)?;
        let targets = steps.select(self)?;
        let pass = Actions {
            steps,
            slots: None,
            width: self.actions,
            values: &targets.value,
            policy: targets.policy(),
            scores: self.critic.unwrap_or(self.scores),
            eligible: self.eligible,
            gamma,
            lambda,
        };
        if let Some(out) = pass.run(steps.rewards.len(), steps.lanes, self.workers) {
            return Ok(out);
        }
        steps
            .attach(
                self.actions,
                pass.scores,
                self.eligible,
                &targets.value,
                self.workers,
                |i, slot| targets.probability(i, slot),
            )?
            .run(gamma, lambda)
    }
}

impl TraceSteps<'_> {
    pub(crate) fn action_returns(
        self,
        roots: &DecisionBatch<impl AsRef<[f64]>>,
        scores: &[f64],
        gamma: f64,
        lambda: f64,
        workers: usize,
        slots: Option<&[u32]>,
    ) -> Result<Vec<f64>, Error> {
        validate(gamma, lambda)?;
        if workers == 0 {
            return Err(Error::Config);
        }
        let labels = roots.labels();
        self.check_layout(labels.value.as_ref().len())?;
        let pass = Actions {
            steps: self,
            width: labels.actions,
            values: labels.value.as_ref(),
            policy: Probabilities::Dense(labels.policy.as_ref()),
            scores,
            eligible: roots.eligible(),
            slots,
            gamma,
            lambda,
        };
        if let Some(out) = pass.run(self.rewards.len(), self.lanes, workers) {
            return Ok(out);
        }
        // Recheck in chronological order. This also handles finite results with an overflowing intermediate correction and identifies the first bad row.
        roots.traces(self, workers)?.run(gamma, lambda)
    }
}

impl Sweep<1> for Actions<'_> {
    const EXTRA_STRIPS: bool = true;

    // The layout and all matrix lengths were checked. Validate live indices before computing the linear offset. A closed task edge ignores the whole successor.
    #[allow(clippy::indexing_slicing)]
    fn sweep<'a>(
        &self,
        offset: usize,
        mut later: &'a [[f64; 1]],
        rows: impl ExactSizeIterator<Item = &'a mut [[f64; 1]]> + DoubleEndedIterator,
    ) -> bool {
        let steps = self.steps;
        let width = self.width;
        let mut valid = true;
        for (t, dst) in rows.enumerate().rev() {
            let start = t * steps.lanes + offset;
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if t > 0 {
                let ahead = start - steps.lanes;
                let range = ahead..ahead + dst.len();
                if let Some(offsets) = self.slots {
                    self.policy
                        .look_ahead(width, Some(self.scores), range, |j| {
                            (0, offsets[j] as usize)
                        });
                } else {
                    self.policy
                        .look_ahead(width, Some(self.scores), range, |j| {
                            (
                                steps.successors.map_or(j, |ids| ids[j] as usize),
                                steps.next_actions[j] as usize,
                            )
                        });
                }
            }
            #[cfg(target_arch = "x86_64")]
            if start < steps.next_actions.len()
                && dst.len() >= 16
                && dst.len().is_multiple_of(4)
                && crate::returns::avx2::has_fma()
            {
                let scan = if self.slots.is_some() {
                    Self::vector::<true>
                } else {
                    Self::vector::<false>
                };
                // SAFETY: AVX2 and FMA are available. Each strip has complete
                // vectors and the final row is handled separately below.
                if !unsafe { scan(self, start, dst.as_flattened_mut(), later.as_flattened()) } {
                    return false;
                }
                later = dst;
                continue;
            }
            for (j, (cell, &[tail])) in dst.iter_mut().zip(later.iter()).enumerate() {
                let i = start + j;
                let r = steps.rewards[i];
                let d = steps.discounts[i];
                valid &= r.is_finite() & (0. ..=1.).contains(&d);
                if d == 0. {
                    *cell = [r];
                    continue;
                }
                let id = steps.successors.map_or(i, |ids| ids[i] as usize);
                let Some(&v) = self.values.get(id) else {
                    return false;
                };
                let factor = self.gamma * d;
                let a = steps.next_actions.get(i).copied().unwrap_or(-1);
                if a == -1 {
                    *cell = [factor.mul_add(v, r)];
                    valid &= cell[0].is_finite();
                    continue;
                }
                if a as usize >= width {
                    return false;
                }
                let index = self
                    .slots
                    .map_or_else(|| id * width + a as usize, |s| s[i] as usize);
                let Some(pi) = self.policy.legal(i, index, self.eligible) else {
                    return false;
                };
                let probability = if let Some(mu) = steps.behavior {
                    valid &= (mu[i] > 0.) & (mu[i] <= 1.);
                    clipped(pi, mu[i])
                } else {
                    pi
                };
                let weight = self.lambda * probability;
                *cell = [crate::returns::columns::advance::<false, false>(
                    r,
                    factor,
                    v,
                    self.scores[index],
                    weight,
                    tail,
                )];
                valid &= cell[0].is_finite();
            }
            later = dst;
        }
        valid
    }
}
