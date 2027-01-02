//! Resolve one recorded decision and back it up immediately. Reuse the checked preparation path for rare numerical cases and diagnostics.

use super::{
    Backup, Branch, DecisionBatch, Error, GeneralSum, PolicyCost, VTrace, VTraceSteps, advantage,
    state_target,
};
use crate::returns::{sweep::Sweep, validate, vtrace::accepted};
use crate::{RootReadout, targets::Probabilities};
use std::hint::select_unpredictable as choose;

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
mod strip;

impl RootReadout<'_> {
    /// Apply the current root policy to one recording and return V-trace
    /// targets. For several scans of the same edges see [`VTraceSteps::from_roots`].
    ///
    /// # Errors
    ///
    /// Checks the roots and steps as in [`VTraceSteps::from_roots`], gamma
    /// and lambda in `[0,1]`, and finite results.
    pub fn returns(
        self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
    ) -> Result<Vec<f64>, Error> {
        self.scan::<false>(steps, gamma, lambda)
    }

    /// Apply [`Self::returns`] in advantage coordinates. Centering each
    /// backup before the scan keeps small temporal differences visible.
    ///
    /// # Errors
    ///
    /// As for [`VTraceSteps::advantages_from_roots`] followed by [`crate::TraceBatch::run`].
    pub fn advantage_returns(
        self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
    ) -> Result<Vec<f64>, Error> {
        self.scan::<true>(steps, gamma, lambda)
    }

    fn scan<const CENTERED: bool>(
        self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
    ) -> Result<Vec<f64>, Error> {
        validate(gamma, lambda)?;
        let targets = steps.select(self)?;
        let pass = StatePass::<CENTERED> {
            steps,
            gamma,
            lambda,
            table: Table {
                rows: targets.value.len(),
                width: self.actions,
                eligible: self.eligible,
                policy: targets.policy(),
                values: &targets.value,
                slots: None,
                costs: None,
            },
        };
        if let Some(out) = Sweep::<1>::run(&pass, steps.actions.len(), steps.lanes, self.workers) {
            return Ok(out);
        }
        if CENTERED {
            steps
                .resolve_selected(self, &targets, super::advantage(gamma))?
                .run(1., lambda)
        } else {
            steps
                .resolve_selected(self, &targets, super::state_target)?
                .run(gamma, lambda)
        }
    }
}

impl<C: AsRef<[f64]>> DecisionBatch<C> {
    /// Evaluate [`Self::vtrace`] once. One- and two-player decisions can read the original recording during the reverse pass. For several discounts or compensated sums, prepare a batch with [`Self::vtrace`].
    ///
    /// # Errors
    ///
    /// Checks the recording as for [`Self::vtrace`], gamma and lambda in `[0, 1]`, a positive worker limit, and finite results.
    pub fn returns(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        self.scan::<false>(steps, gamma, lambda, workers, None)
    }

    /// Evaluate [`Self::advantages`] once with the same shape and boundary rules as [`Self::returns`]. Matching probabilities give generalized advantages.
    ///
    /// # Errors
    ///
    /// As for [`Self::returns`]. A zero effective discount after gamma needs no successor prediction.
    pub fn advantage_returns(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        self.scan::<true>(steps, gamma, lambda, workers, None)
    }

    pub(super) fn scan<const CENTERED: bool>(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        workers: usize,
        slots: Option<&[u32]>,
    ) -> Result<Vec<f64>, Error> {
        validate(gamma, lambda)?;
        if workers == 0 {
            return Err(Error::Config);
        }
        let (rows, width, players) = self.shape();
        steps.check_layout(rows, players)?;
        let pass = StatePass::<CENTERED> {
            steps,
            gamma,
            lambda,
            table: Table {
                rows,
                width,
                eligible: self.eligible(),
                policy: Probabilities::Dense(self.labels().policy.as_ref()),
                values: self.labels().value.as_ref(),
                slots,
                costs: self.costs(),
            },
        };
        let n = steps.actions.len();
        let result = match players {
            1 => Sweep::<1>::run(&pass, n, steps.lanes, workers),
            2 => Sweep::<2>::run(&pass, n, steps.lanes, workers),
            _ => None,
        };
        if let Some(out) = result {
            return Ok(out);
        }
        if CENTERED {
            self.advantages(steps, gamma, workers)?.run(1., lambda)
        } else {
            self.vtrace(steps, workers)?.run(gamma, lambda)
        }
    }
}

struct Table<'a> {
    rows: usize,
    width: usize,
    eligible: Option<&'a [bool]>,
    policy: Probabilities<'a>,
    values: &'a [f64],
    #[cfg_attr(
        not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )),
        allow(dead_code)
    )]
    slots: Option<&'a [u32]>,
    costs: Option<&'a [PolicyCost]>,
}

struct StatePass<'a, const CENTERED: bool> {
    steps: VTraceSteps<'a>,
    gamma: f64,
    lambda: f64,
    table: Table<'a>,
}

impl<const CENTERED: bool, const W: usize> Sweep<W> for StatePass<'_, CENTERED> {
    fn sweep<'a>(
        &self,
        offset: usize,
        later: &'a [[f64; W]],
        rows: impl ExactSizeIterator<Item = &'a mut [[f64; W]]> + DoubleEndedIterator,
    ) -> bool {
        self.table
            .sweep::<CENTERED, W>(self.steps, self.gamma, self.lambda, offset, later, rows)
    }
}

impl Table<'_> {
    fn sweep<'a, const CENTERED: bool, const W: usize>(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        offset: usize,
        later: &'a [[f64; W]],
        rows: impl ExactSizeIterator<Item = &'a mut [[f64; W]]> + DoubleEndedIterator,
    ) -> bool {
        if self.costs.is_some() {
            return self.backup::<CENTERED, W, true>(steps, gamma, lambda, offset, later, rows);
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: Both state and advantage backups use the detected FMA feature.
            return unsafe { self.fused::<CENTERED, W>(steps, gamma, lambda, offset, later, rows) };
        }
        self.backup::<CENTERED, W, false>(steps, gamma, lambda, offset, later, rows)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn fused<'a, const CENTERED: bool, const W: usize>(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        offset: usize,
        later: &'a [[f64; W]],
        rows: impl ExactSizeIterator<Item = &'a mut [[f64; W]]> + DoubleEndedIterator,
    ) -> bool {
        self.backup::<CENTERED, W, false>(steps, gamma, lambda, offset, later, rows)
    }

    // Column lengths were checked. The next root in a lane has already passed the bounds check when it was current. A failed check retries in forward order to preserve the first error index.
    #[allow(clippy::indexing_slicing)]
    #[inline(always)]
    fn backup<'a, const CENTERED: bool, const W: usize, const CHARGED: bool>(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        offset: usize,
        mut later: &'a [[f64; W]],
        rows: impl ExactSizeIterator<Item = &'a mut [[f64; W]]> + DoubleEndedIterator,
    ) -> bool {
        let lanes = steps.lanes;
        let n = steps.actions.len();
        let rewards = steps.rewards.as_chunks::<W>().0;
        let values = self.values.as_chunks::<W>().0;
        let bootstrap = steps.bootstrap.map(|x| x.as_chunks::<W>().0);
        let root = |i: usize| steps.roots.map_or(i, |ids| ids[i] as usize);
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        let mut scratch = [[0.; strip::BLOCK]; 3];
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        let strip = if steps.roots.is_none() && steps.bootstrap_roots.is_none() {
            Self::strip::<CENTERED, true>
        } else {
            Self::strip::<CENTERED, false>
        };
        // All time slices of one worker have the same width. Retain the
        // vector-aligned prefix of both players' baselines across slices.
        #[cfg(target_arch = "x86_64")]
        let paired = {
            let prefix = later.len() & !3;
            if !CHARGED
                && W == 2
                && strip::supported(prefix)
                && steps.bootstrap_roots.is_none()
                && let Probabilities::Dense(policy) = self.policy
            {
                Some((prefix, policy))
            } else {
                None
            }
        };
        #[cfg(target_arch = "x86_64")]
        let mut wide = match paired {
            Some((prefix, _)) if prefix > strip::BLOCK => vec![0.; prefix * 2],
            _ => Vec::new(),
        };
        let mut valid = true;
        for (t, dst) in rows.enumerate().rev() {
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if t > 0 {
                let start = (t - 1) * lanes + offset;
                let range = start..start + dst.len();
                if let Some(slots) = self.slots {
                    self.policy
                        .look_ahead(self.width, None, range, |j| (0, slots[j] as usize));
                } else {
                    self.policy.look_ahead(self.width, None, range, |j| {
                        (root(j), steps.actions[j] as usize)
                    });
                }
            }
            #[cfg(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon")
            ))]
            if !CHARGED && W == 1 && strip::supported(dst.len()) {
                if !strip(
                    self,
                    steps,
                    gamma,
                    lambda,
                    t * lanes + offset,
                    dst.as_flattened_mut(),
                    later.as_flattened(),
                    &mut scratch,
                ) {
                    return false;
                }
                later = dst;
                continue;
            }
            #[cfg(not(target_arch = "x86_64"))]
            let prefix = 0;
            #[cfg(target_arch = "x86_64")]
            let prefix = if let Some((prefix, policy)) = paired {
                let bases = if wide.is_empty() {
                    scratch.as_flattened_mut()
                } else {
                    &mut wide
                };
                // SAFETY: supported checked AVX2 and FMA. The scratch
                // strip has room for both baselines of every decision.
                let run = if self.slots.is_some() {
                    strip::paired::<CENTERED, true>
                } else {
                    strip::paired::<CENTERED, false>
                };
                if !unsafe {
                    run(
                        self,
                        steps,
                        policy,
                        gamma,
                        lambda,
                        t * lanes + offset,
                        dst[..prefix].as_flattened_mut(),
                        later[..prefix].as_flattened(),
                        bases,
                    )
                } {
                    return false;
                }
                prefix
            } else {
                0
            };
            for (j, (cell, &tail)) in dst.iter_mut().zip(later.iter()).enumerate().skip(prefix) {
                let i = t * lanes + offset + j;
                let id = root(i);
                let slot = steps.actions[i] as usize;
                if id >= self.rows || slot >= self.width {
                    return false;
                }
                let discount = steps.discounts[i];
                let mu = steps.behavior[i];
                valid &= (0. ..=1.).contains(&discount) & (mu > 0.) & (mu <= 1.);
                let index = id * self.width + slot;
                let Some(pi) = self.policy.legal(i, index, self.eligible) else {
                    return false;
                };
                let next = i + lanes;
                let follow = next < n && !steps.cuts.is_some_and(|x| x[i]);
                let child = if follow {
                    values[root(next)]
                } else if let Some(ids) = steps.bootstrap_roots {
                    values
                        .get(ids[i] as usize)
                        .copied()
                        .unwrap_or([f64::NAN; W])
                } else {
                    bootstrap.map_or([f64::NAN; W], |b| b[i])
                };
                let w = choose(follow, lambda, 0.);
                let current = values[id];
                let reward = rewards[i];
                if CHARGED {
                    let Some(costs) = self.costs else {
                        return false;
                    };
                    let branch = Branch {
                        current: VTrace {
                            value: GeneralSum(current),
                            target: pi,
                            behavior: mu,
                        },
                        cost: costs[id],
                        step: Backup {
                            reward: GeneralSum(reward),
                            discount,
                        },
                        next: GeneralSum(child),
                        follow,
                    };
                    let Some(result) = charged::<CENTERED, W>(branch, gamma, lambda, tail) else {
                        return false;
                    };
                    *cell = result;
                    continue;
                }
                let rho = choose(pi >= mu, mu, pi) / mu;
                let d = rho * discount;
                let factor = gamma * d;
                let live = if CENTERED { factor > 0. } else { d > 0. };
                let mut row = [0.; W];
                for p in 0..W {
                    let r = reward[p];
                    let v = current[p];
                    let u = choose(live, child[p], 0.);
                    valid &= r.is_finite() & u.is_finite();
                    row[p] = if CENTERED {
                        valid &= (factor == 0.) | (factor >= f64::MIN_POSITIVE);
                        let sampled = Backup {
                            reward: r,
                            discount: choose(live, gamma * discount, 0.),
                        };
                        (factor * w).mul_add(tail[p], rho * sampled.td_error(v, u))
                    } else {
                        // On continuing steps the estimate and prediction coincide.
                        crate::returns::columns::advance::<true, false>(
                            accepted(r, v, rho),
                            factor,
                            u,
                            u,
                            w,
                            tail[p],
                        )
                    };
                }
                *cell = row;
            }
            later = dst;
        }
        // Scalar rows and centered vector rows always add weight * tail.
        // Even at a cut, 0 * NaN and 0 * infinity propagate a failure
        // through the first row. The uncentered vector loop can discard
        // a successor and checks every output before advancing instead.
        valid && crate::returns::columns::all_finite(later.as_flattened())
    }
}

// Keep both players together when a charge transfers value. The same
// constructors used by the prepared scan handle a doubled charge, a
// zero accepted mass and cancellation against the baseline. Only the
// storage of the resulting edge changes.
#[inline]
#[allow(clippy::indexing_slicing)]
fn charged<const CENTERED: bool, const W: usize>(
    branch: Branch<W>,
    gamma: f64,
    lambda: f64,
    tail: [f64; W],
) -> Option<[f64; W]> {
    let result = if CENTERED {
        let [r, d] = advantage(gamma)(branch).ok()?;
        std::array::from_fn(|p| (d[p] * lambda).mul_add(tail[p], r[p]))
    } else {
        let [r, d, v, c] = state_target(branch).ok()?;
        std::array::from_fn(|p| {
            let discount = gamma * d[p];
            let weight = lambda * c[p];
            crate::returns::columns::advance::<true, false>(
                r[p], discount, v[p], v[p], weight, tail[p],
            )
        })
    };
    result.iter().all(|x| x.is_finite()).then_some(result)
}
