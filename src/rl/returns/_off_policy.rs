//! Off-policy multi-step targets from the same affine edges as search.

use super::{Continuation, Error, Lambda, finite, fold_returns};
use crate::rl::Transition;
use crate::utility::{ActionEstimate, Backup, Utility};

#[cfg(test)]
mod _tests;

/// Frozen estimates and probabilities **at one decision**. The target policy gives the expected value `V`, the estimate `Q` of the recorded action, and the probability of that action. Retrace also uses its probability under the behavior policy at collection time.
///
/// A trace changes the edge *into* this decision. The first recorded action therefore needs no likelihood ratio. The estimates must use the same player coordinates as the rewards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trace<R = f64> {
    estimate: ActionEstimate<R>,
    behavior: Option<f64>,
}

impl<R: Utility> ActionEstimate<R> {
    /// Follow the recorded branch with the target policy's probability.
    pub fn tree_backup(self) -> Trace<R> {
        Trace {
            estimate: self,
            behavior: None,
        }
    }

    /// Correct a recorded action using its probability at collection time.
    pub fn retrace(self, behavior: f64) -> Trace<R> {
        Trace {
            estimate: self,
            behavior: Some(behavior),
        }
    }
}

impl<R: Utility> Trace<R> {
    /// Tree Backup retains `lambda * target` of the sampled continuation. At lambda one this expands the recorded branch and leaves all sibling actions at their Q estimates.
    pub fn tree_backup(value: R, q: R, target: f64) -> Self {
        ActionEstimate {
            value,
            q,
            probability: target,
        }
        .tree_backup()
    }

    /// Retrace retains `lambda * min(1, target / behavior)`. A matched policy keeps the whole lambda weight even when its actions are stochastic.
    pub fn retrace(value: R, q: R, target: f64, behavior: f64) -> Self {
        ActionEstimate {
            value,
            q,
            probability: target,
        }
        .retrace(behavior)
    }

    /// # Errors
    ///
    /// Rejects probabilities outside `[0, 1]` and zero probability under the behavior policy.
    pub fn coefficient(self, trace: Lambda) -> Result<f64, Error> {
        // A unit denominator leaves the Tree Backup probability unchanged.
        let weight = clipped(self.estimate.probability, self.behavior.unwrap_or(1.))?;
        Ok(trace.weight() * weight)
    }

    /// Frozen values and effective weight `(V, Q, c)` for a batched calculation. The unused Q is zero for a closed trace.
    ///
    /// # Errors
    ///
    /// Rejects invalid probabilities and non-finite values that contribute to the return.
    pub fn terms(self, trace: Lambda) -> Result<(R, R, f64), Error> {
        let c = self.coefficient(trace)?;
        let q = if c == 0. {
            R::zero()
        } else {
            finite(self.estimate.q)?
        };
        Ok((finite(self.estimate.value)?, q, c))
    }

    // Validate the incoming edge before consulting the successor. A closed edge needs no prediction or probability.
    fn entering(self, edge: Backup<R>, trace: Lambda) -> Result<(R, R, f64), Error> {
        super::check(edge)?;
        if edge.discount == 0. {
            return Ok((R::zero(), R::zero(), 0.));
        }
        self.terms(trace)
    }

    /// Back up an advantage at the following decision. `baseline` is the value at the **start** of `edge`. The continuation is relative to the value inside this trace. The branch has the same discount as [`Self::edge`] and a reward of `r + d V_next - baseline + d c (V_next - Q_next)`.
    ///
    /// # Errors
    ///
    /// Checks inputs as in [`Self::edge`] and requires a finite starting baseline and centered reward. The absolute reward may overflow before centering.
    pub fn advantage_edge(
        self,
        edge: Backup<R>,
        trace: Lambda,
        baseline: R,
    ) -> Result<Backup<R>, Error> {
        finite(baseline)?;
        let (value, q, c) = self.entering(edge, trace)?;
        let discount = edge.discount * c;
        let td = edge.td_error(baseline, value);
        let mut reward = if discount == 0. {
            td
        } else {
            td.plus_scaled(value.plus_scaled(q, -1.), discount)
        };
        // Either rounded difference can erase the residual. Recompute
        // when the action correction cancels at least half the precision,
        // or when subnormal terms may have rounded away independently.
        let refine = |p| {
            let magnitude = reward.of(p).abs();
            !magnitude.is_finite()
                || (discount != 0.
                    && (magnitude < f64::MIN_POSITIVE
                        || magnitude <= f64::EPSILON.sqrt() * td.of(p).abs())
                    && value.of(p) != q.of(p))
        };
        if (0..R::PLAYERS).any(refine) {
            // Use the stored continuation discount, including underflow.
            reward = R::from_coordinates(|p| {
                if !refine(p) {
                    return reward.of(p);
                }
                crate::root::exact_dot(
                    [
                        (1., edge.reward.of(p)),
                        (-1., baseline.of(p)),
                        (edge.discount, value.of(p)),
                        (discount, value.of(p)),
                        (-discount, q.of(p)),
                    ]
                    .into_iter(),
                )
            });
            finite(reward)?;
        }
        Ok(Backup { reward, discount })
    }

    /// Continue a reverse pass without rounding each corrected branch to a single value. This is the operation in [`off_policy_returns`]. A closed edge ignores both the trace and the continuation.
    ///
    /// # Errors
    ///
    /// Checks the discount, reward, contributing estimates, and resulting target.
    pub fn backup(
        self,
        step: Backup<R>,
        lambda: Lambda,
        later: Continuation<R>,
    ) -> Result<Continuation<R>, Error> {
        super::check(step)?;
        if step.discount == 0. {
            return Ok(Continuation::new(step.reward));
        }
        let target = later.branch(step, self, lambda)?;
        finite(target.value())?;
        Ok(target)
    }

    /// Transform the entering edge so that a backup of `G` computes `r + d * (V + c * (G - Q))`. Compose transformed edges with [`Backup::then`] or apply them in reverse order. Only Tree Backup with consistent estimates has an interpretation as splitting probability between branches.
    ///
    /// # Errors
    ///
    /// Rejects invalid discounts, invalid probabilities and non-finite inputs or transformed rewards. A closed edge ignores the trace.
    pub fn edge(self, edge: Backup<R>, trace: Lambda) -> Result<Backup<R>, Error> {
        let (value, q, c) = self.entering(edge, trace)?;
        let combined = edge.then_target(value, q, c);
        finite(combined.reward)?;
        Ok(combined)
    }
}

/// Tree Backup or Retrace targets for a single chronological stream. Use `estimate` on each following row for its target policy estimates and recorded action. The callback receives no row across an episode boundary. Use `bootstrap` at a time limit or the last continuing step to evaluate the final observation. A terminal or zero discount needs neither callback.
///
/// With `lambda = 0` this gives one-step expected SARSA. A live interior
/// edge still calls `estimate` on the next row for its state value and
/// validates the supplied probabilities. Its Q is unused. If only a value
/// is available, return `ActionEstimate::bootstrap(value).tree_backup()`.
/// For independent rows use [`super::bootstrap_returns`] or
/// [`super::reanalyze_returns`] at lambda zero. Both query each live
/// successor directly and need no behavior probabilities.
///
/// With `V = Q` and a unit probability this gives [`super::lambda_returns`]. See Munos et al., *Safe and Efficient Off-Policy Reinforcement Learning*.
///
/// # Errors
///
/// Rejects invalid parameters, invalid probabilities on used traces, or non-finite estimates, rewards, or returns.
///
/// ```
/// use arbolearn::rl::{Step, Transition, returns::{Trace, off_policy_returns}};
/// let rows = [
///     Transition { observation: 0, action: 0, info: (), next: Step::new(1, 1.) },
///     Transition { observation: 1, action: 1, info: (), next: Step::terminal(2, 8.) },
/// ];
/// // At state 1 the recorded action has Q = 4 and probability 1/4. The other action has Q = 0.
/// let returns = off_policy_returns(&rows, 0.5, 1., |_| Trace::tree_backup(1., 4., 0.25), |_, _| 0.)?;
/// assert_eq!(returns, [2., 8.]);
/// # Ok::<(), arbolearn::rl::returns::Error>(())
/// ```
pub fn off_policy_returns<O, A, R: Utility, I>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    lambda: f64,
    mut estimate: impl FnMut(&Transition<O, A, R, I>) -> Trace<R>,
    mut bootstrap: impl FnMut(usize, &O) -> R,
) -> Result<Vec<R>, Error> {
    let trace = Lambda::new(lambda)?;
    fold_returns(rows, gamma, |index, obs, edge, later| {
        if let Some((row, target)) = later {
            target.branch(edge, estimate(row), trace)
        } else {
            Continuation::bootstrap(edge, bootstrap(index, obs))
        }
    })
}

// Used on the following action for Retrace and the current one for V-trace. Compare before dividing, including for a subnormal behavior probability.
#[inline]
pub(super) fn clipped(target: f64, behavior: f64) -> Result<f64, Error> {
    if !(0. ..=1.).contains(&target) || !(0. < behavior && behavior <= 1.) {
        return Err(Error::InvalidProbability);
    }
    Ok(if target >= behavior {
        1.
    } else {
        target / behavior
    })
}
