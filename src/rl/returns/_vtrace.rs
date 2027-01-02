//! State-value corrections in the same coordinates as the tree.

use super::{
    _reanalyze::{check_rows, evaluate, missing},
    Advantage, Continuation, Error, Lambda, TraceConfig, TraceError, discount, finite,
};
use crate::rl::{ActionEstimate, ActionQuery, PolicyEstimate, PolicyEvaluator, Transition};
use crate::root::PolicyCost;
use crate::utility::{Backup, Utility};
use std::num::NonZeroUsize;

mod _adaptive;
#[cfg(test)]
mod _regularized;
#[cfg(test)]
mod _tests;

/// A baseline and the probabilities of the **current** recorded action. V-trace uses the same clipped ratio as Retrace. The baseline here is the value of the state, including all actions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VTrace<R = f64> {
    pub value: R,
    pub target: f64,
    pub behavior: f64,
}

impl<R: Utility> ActionEstimate<R> {
    /// Use this policy's value and likelihood for V-trace. Q is not needed.
    pub fn vtrace(self, behavior: f64) -> VTrace<R> {
        PolicyEstimate::from(self).vtrace(behavior)
    }
}

impl<R: Utility> PolicyEstimate<R> {
    /// Attach the probability used to collect this transition.
    pub fn vtrace(self, behavior: f64) -> VTrace<R> {
        VTrace {
            value: self.value,
            target: self.probability,
            behavior,
        }
    }
}

impl<R: Utility> VTrace<R> {
    /// Unit ratio, giving ordinary lambda returns and generalized advantage estimates.
    pub fn on_policy(value: R) -> Self {
        Self {
            value,
            target: 1.,
            behavior: 1.,
        }
    }

    #[inline]
    fn prepare(self, step: Backup<R>, gamma: f64) -> Result<Prepared<R>, Error> {
        super::check(step)?;
        self.prepare_discount(step.discount, gamma)
    }

    // Recorded paths already checked the raw edge, including the discount on terminal steps.
    #[inline]
    fn prepare_discount(self, task_discount: f64, gamma: f64) -> Result<Prepared<R>, Error> {
        finite(self.value)?;
        let ratio = super::_off_policy::clipped(self.target, self.behavior)?;
        // Freeze the ratio before gamma is known. Keep that multiplication order for streams even with subnormal discounts.
        Ok(Prepared {
            value: self.value,
            ratio,
            discount: (ratio * task_discount) * gamma,
        })
    }

    fn uncharged(self, task_discount: f64, gamma: f64) -> Result<(Prepared<R>, PolicyCost), Error> {
        Ok((
            self.prepare_discount(task_discount, gamma)?,
            PolicyCost::default(),
        ))
    }

    /// Replace a share `min(1, target / behavior)` of the current baseline by this sampled branch. The result is an ordinary tree edge. Apply a lambda mixture at the next decision as usual.
    ///
    /// To match [`vtrace`], pass `step.backup(1.)` and multiply the resulting
    /// edge's discount by `gamma` once. Freezing the ratio before applying
    /// gamma matters when the product is close to underflow.
    ///
    /// # Errors
    ///
    /// Requires valid probabilities, a positive behavior probability, a valid discount, and finite rewards and values. Even a terminal payoff is weighted.
    #[inline]
    pub fn edge(self, step: Backup<R>) -> Result<Backup<R>, Error> {
        self.prepare(step, 1.)?.absolute(step.reward)
    }

    /// As [`Self::edge`], paying the current policy's KL charge on the sampled branch. Supply the raw environment reward and an already regularized baseline. A zero importance ratio keeps just the baseline.
    ///
    /// # Errors
    ///
    /// As for [`Self::edge`]. A nonzero charge needs compatible players.
    #[inline]
    pub fn edge_with_cost(self, step: Backup<R>, cost: PolicyCost) -> Result<Backup<R>, Error> {
        let row = self.prepare(step, 1.)?;
        if cost.is_zero() || row.ratio == 0. {
            return row.absolute(step.reward);
        }
        let reward = row.charged::<false>(Continuation::new(R::zero()), step, cost)?;
        Ok(Backup {
            reward: finite(reward.high)?,
            discount: row.discount,
        })
    }

    /// The same branch relative to the current and next baselines. Apply it to the next advantage scaled by lambda. A time limit retains the final `next` prediction but takes zero further advantage. Omit the probabilities with [`Self::on_policy`] to obtain the edge for generalized advantage estimation.
    ///
    /// `step.discount` is the task discount before `gamma`. A zero effective discount ignores `next`.
    ///
    /// # Errors
    ///
    /// Checks the inputs as for [`Self::edge`], the learner's discount, live predictions, and the centered reward.
    #[inline]
    pub fn advantage_edge(self, step: Backup<R>, gamma: f64, next: R) -> Result<Backup<R>, Error> {
        self.advantage_edge_with_cost(step, gamma, next, PolicyCost::default())
    }

    /// Center [`Self::edge_with_cost`] on the current and next values, keeping the signed charge separate until after cancellation.
    ///
    /// # Errors
    ///
    /// Checks the inputs as for [`Self::advantage_edge`] and the charge as for [`Self::edge_with_cost`].
    #[inline]
    pub fn advantage_edge_with_cost(
        self,
        step: Backup<R>,
        gamma: f64,
        next: R,
        cost: PolicyCost,
    ) -> Result<Backup<R>, Error> {
        discount(gamma)?;
        let row = self.prepare(step, gamma)?;
        if row.discount != 0. {
            finite(next)?;
        }
        let step = Backup {
            reward: step.reward,
            discount: step.discount * gamma,
        };
        if cost.is_zero() || row.ratio == 0. {
            return row.centered(step, next);
        }
        let reward = row.charged::<true>(Continuation::new(next), step, cost)?;
        Ok(Backup {
            reward: finite(reward.high)?,
            discount: row.discount,
        })
    }
}

#[derive(Clone, Copy)]
struct Prepared<R> {
    value: R,
    discount: f64,
    ratio: f64,
}

impl<R: Utility> Prepared<R> {
    // V + rho * (r - cost + d * next - V). Only the selected branch pays the cost. The baseline already includes its share.
    fn charged<const CENTERED: bool>(
        &self,
        child: Continuation<R>,
        step: Backup<R>,
        cost: PolicyCost,
    ) -> Result<Continuation<R>, Error> {
        let (unit, twice) = if cost.is_zero() {
            // The unpriced overflow retry is valid for fixed-sum utilities too.
            (R::zero(), false)
        } else {
            cost.term::<R>().map_err(|_| Error::InvalidCost)?
        };
        let evaluate = |scale: f64| {
            // Center the sampled branch before weighting it. Computing a large absolute value and then subtracting V could leave too few bits for cancellation between the charge and bootstrap.
            let base = if CENTERED || self.ratio != 1. {
                self.value.scaled(scale)
            } else {
                R::zero()
            };
            let term = Continuation::new(unit.scaled(scale));
            let mut branch =
                Continuation::sum(step.reward.scaled(scale), base.scaled(-1.)).plus(term);
            if twice {
                branch = branch.plus(term);
            }
            let next = child.scale(scale);
            if self.discount.is_normal() {
                branch = branch.plus(next.scale(step.discount));
            }
            let mut total = branch.scale(self.ratio);
            if !CENTERED {
                total = total.plus(Continuation::new(base));
            }
            if self.discount.is_subnormal() {
                // Use the coefficient of the stored edge, including the low word of its product with a large successor.
                total = total.plus(next.scale(self.discount));
            } else if CENTERED {
                // Like the final addition in the CUDA branch, round the weighted sum including the product's low word.
                total = Continuation::sum(total.high, total.low);
            }
            total
        };
        let result = evaluate(1.);
        if finite(result.high).is_ok() {
            return Ok(result);
        }
        // A partial sum can overflow before the charge or centering brings it back into range. Allow two full charge units.
        Ok(result.repair_with(evaluate(0.125).scale(8.)))
    }

    #[inline]
    fn absolute(&self, sampled: R) -> Result<Backup<R>, Error> {
        // The unobserved branch stops at the current prediction.
        let reward = if self.ratio == 1. {
            sampled
        } else {
            finite(Lambda(self.ratio).mix(self.value, sampled))?
        };
        Ok(Backup {
            reward,
            discount: self.discount,
        })
    }

    #[inline]
    fn centered(&self, mut step: Backup<R>, next: R) -> Result<Backup<R>, Error> {
        let discount = self.discount;
        if discount == 0. || discount.is_subnormal() {
            step.discount = 0.;
        }
        // Apply the potential on the sampled edge before mixing with a zero advantage. Mixing first can round away a small reward against a large baseline.
        let mut reward = step.td_error(self.value, next).scaled(self.ratio);
        if discount.is_subnormal() {
            // Match the stored edge and the resident CUDA lookup. Rounding discount * next separately can erase the entire advantage.
            reward = Backup { reward, discount }.apply(next);
        }
        if finite(reward).is_err() {
            // Retry as a zero-cost sampled branch. Its low word can prevent an overflow even when clipping leaves a unit ratio.
            let retry =
                self.charged::<true>(Continuation::new(next), step, PolicyCost::default())?;
            reward = Continuation::new(reward).repair_with(retry).high;
            finite(reward)?;
        }
        Ok(Backup { reward, discount })
    }
}

/// Compute state targets and advantages on one chronological stream. Both importance thresholds are one, following IMPALA. When the recorded policy matches the target this gives [`super::gae`]. For action targets instead see [`super::off_policy_returns`].
///
/// The current decision supplies a baseline and two probabilities, including on the final transition. At a time limit or the end of a window `bootstrap` supplies the value before any reset. All callbacks run in reverse time order.
///
/// # Errors
///
/// Checks discounts, lambda, probabilities, used estimates, rewards, and results. A zero target probability leaves the baseline unchanged and requires no bootstrap.
///
/// ```
/// use arbolearn::rl::{Step, Transition, returns::{VTrace,vtrace}};
/// let rows = [Transition { observation: 0, action: 1, info: (), next: Step::terminal(1, 8.) }];
/// let values = vtrace(&rows, 0.9, 1., |_| VTrace { value: 2., target: 0.25, behavior: 0.5 }, |_,_| 0.)?;
/// assert_eq!(values[0].target, 5.);
/// assert_eq!(values[0].advantage, 3.);
/// # Ok::<(), arbolearn::rl::returns::Error>(())
/// ```
pub fn vtrace<O, A, R: Utility, I>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    lambda: f64,
    mut estimate: impl FnMut(&Transition<O, A, R, I>) -> VTrace<R>,
    mut bootstrap: impl FnMut(usize, &O) -> R,
) -> Result<Vec<Advantage<R>>, Error> {
    scan(
        rows,
        gamma,
        Lambda::new(lambda)?,
        |row| estimate(row).uncharged(row.next.continuation(), gamma),
        |i, obs| Ok(bootstrap(i, obs)),
    )
}

fn scan<O, A, R: Utility, I, E: From<Error>>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    decay: Lambda,
    estimate: impl FnMut(&Transition<O, A, R, I>) -> Result<(Prepared<R>, PolicyCost), E>,
    bootstrap: impl FnMut(usize, &O) -> Result<R, E>,
) -> Result<Vec<Advantage<R>>, E> {
    visit(rows, gamma, estimate, bootstrap, |sample, later| {
        sample.label(later, decay)
    })
}

#[derive(Clone, Copy)]
struct Sample<R> {
    step: Backup<R>,
    current: Prepared<R>,
    cost: PolicyCost,
    base: R,
    cut: bool,
}

// Resolve each current decision and its immediate successor once.
// Both fixed and fitted traces stop at the same reset or closed branch.
fn visit<O, A, R: Utility, I, E: From<Error>, T>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    mut estimate: impl FnMut(&Transition<O, A, R, I>) -> Result<(Prepared<R>, PolicyCost), E>,
    mut bootstrap: impl FnMut(usize, &O) -> Result<R, E>,
    mut update: impl FnMut(Sample<R>, Option<Continuation<R>>) -> Result<(Continuation<R>, T), Error>,
) -> Result<Vec<T>, E> {
    let mut previous = R::zero();
    super::fold_path(rows, gamma, |i, row, step, later| {
        let (current, cost) = estimate(row)?;
        let next = std::mem::replace(&mut previous, current.value);
        let (base, later) = if current.discount == 0. {
            (R::zero(), None)
        } else if let Some((_, label)) = later {
            (next, Some(label))
        } else {
            (finite(bootstrap(i, &row.next.observation)?)?, None)
        };
        let sample = Sample {
            step,
            current,
            cost,
            base,
            cut: later.is_none(),
        };
        update(sample, later).map_err(E::from)
    })
}

impl<R: Utility> Sample<R> {
    fn backup(self, child: Continuation<R>) -> Result<Continuation<R>, Error> {
        let p = self.current;
        if self.cost.is_zero() || p.ratio == 0. {
            Ok(child.sampled(self.step, p.value, p.ratio, p.discount))
        } else {
            p.charged::<false>(child, self.step, self.cost)
        }
    }

    fn label(
        self,
        later: Option<Continuation<R>>,
        decay: Lambda,
    ) -> Result<(Continuation<R>, Advantage<R>), Error> {
        let Self {
            step,
            current,
            cost,
            base,
            ..
        } = self;
        if current.ratio == 1. && cost.is_zero() && (later.is_none() || decay.weight() == 0.) {
            return Continuation::bootstrap_label(step, base, current.value);
        }
        let child = later.map_or_else(|| Continuation::new(base), |total| total.mix(base, decay));
        self.backup(child)?.label(current.value)
    }
}

/// Use a frozen table, actor or MCTS policy to compute [`vtrace`] on recorded decisions. Use the actual behavior probability at collection. The current action at index `i` uses seed `seed + i`. Additional bootstraps at time limits or the last continuing step use `seed + rows.len() + i`. Both wrap. Chunking does not change any seed.
///
/// If the evaluator supplies a [`PolicyCost`], pass the original environment rewards. Only the sampled branch is charged. A cutoff already includes all costs in its bootstrap. In particular, soft table policies and [`crate::rl::control::ValuePolicy`] compute
/// `V + rho * (reward - KL / beta + discount * next - V)`.
/// [`super::reanalyze_returns`] estimates Q and starts charging at the successor instead.
///
/// # Errors
///
/// Checks all rewards and task discounts before the first prediction. Propagates invalid inputs, prediction errors, and wrong batch sizes. Each current decision must support a query for the recorded action.
pub fn reanalyze_vtrace<
    O,
    A,
    R: Utility,
    I,
    E: Into<PolicyEstimate<R>>,
    T: PolicyEvaluator<O, A, E> + ?Sized,
>(
    rows: &[Transition<O, A, R, I>],
    target: &mut T,
    config: TraceConfig,
    behavior: impl FnMut(&I) -> f64,
) -> Result<Vec<Advantage<R>>, TraceError<T::Error>> {
    discount(config.gamma)?;
    let decay = Lambda::new(config.lambda)?;
    let Predictions {
        mut snapshots,
        mut final_values,
    } = predictions(rows, target, config, behavior)?;
    scan(
        rows,
        config.gamma,
        decay,
        |_| snapshots.pop().ok_or_else(missing),
        |_, _| final_values.pop().ok_or_else(missing),
    )
}

struct Predictions<R> {
    snapshots: Vec<(Prepared<R>, PolicyCost)>,
    final_values: Vec<R>,
}

fn predictions<
    O,
    A,
    R: Utility,
    I,
    E: Into<PolicyEstimate<R>>,
    T: PolicyEvaluator<O, A, E> + ?Sized,
>(
    rows: &[Transition<O, A, R, I>],
    target: &mut T,
    config: TraceConfig,
    mut behavior: impl FnMut(&I) -> f64,
) -> Result<Predictions<R>, TraceError<T::Error>> {
    check_rows(rows)?;
    let limit = config.batch_limit.map_or(usize::MAX, NonZeroUsize::get);
    let mut batch = Vec::with_capacity(limit.min(rows.len()));
    let mut snapshots = Vec::with_capacity(rows.len());
    let mut boundaries = Vec::new();
    for group in rows.chunks(limit) {
        let offset = snapshots.len();
        for (i, row) in group.iter().enumerate() {
            batch.push(ActionQuery {
                observation: &row.observation,
                action: Some(&row.action),
                seed: config.seed.wrapping_add((offset + i) as u64),
            });
        }
        let estimates = target
            .evaluate_policy_costs(&batch)
            .map_err(TraceError::Prediction)?
            .into_rows();
        if estimates.len() != batch.len() {
            return Err(TraceError::Count {
                expected: batch.len(),
                received: estimates.len(),
            });
        }
        for (row, (estimate, cost)) in group.iter().zip(estimates) {
            let i = snapshots.len();
            let current = estimate.into().vtrace(behavior(&row.info));
            let prepared = current.prepare_discount(row.next.continuation(), config.gamma)?;
            let live = prepared.discount != 0.;
            snapshots.push((prepared, cost));
            if live && (row.next.end.done() || i + 1 == rows.len()) {
                boundaries.push(ActionQuery {
                    observation: &row.next.observation,
                    action: None,
                    seed: config
                        .seed
                        .wrapping_add(rows.len() as u64)
                        .wrapping_add(i as u64),
                });
            }
        }
        batch.clear();
    }
    let mut final_values = Vec::with_capacity(boundaries.len());
    for group in boundaries.chunks(limit) {
        final_values.extend(evaluate(target, group)?.into_iter().map(|v| v.into().value));
    }
    Ok(Predictions {
        snapshots,
        final_values,
    })
}
