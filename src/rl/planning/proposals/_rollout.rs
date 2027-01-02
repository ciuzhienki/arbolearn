//! Fortified rollout for deterministic finite-horizon problems.

use super::{Decision, Error, Infallible, Step, check_step, sampled};
use crate::utility::Continuation;

/// The result of evaluating one complete action sequence from the current root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trial {
    pub steps: usize,
    pub value: f64,
    /// True for the first complete path at a root (including a successful
    /// rebase) and for a strict improvement on the best remaining path.
    pub improved: bool,
}

struct Edge<S, A> {
    action: A,
    step: Step<S>,
    value: f64,
}

/// Retain the best complete rollout and compare new paths with its remaining return after every move.
///
/// Use for a fully observed, deterministic simulator with a fixed number of steps and a scalar objective. Seed the first rollout with a baseline policy. Propose more paths from any source, including a tree search. Each path gets an exact backup to the current root. A tie preserves the incumbent. [`Self::advance`] takes the best first action and retains the rest as a fallback. Planning again at each move therefore preserves or improves the original path's bootstrapped score under a fixed evaluator, up to floating-point error, when the simulator is exact and the scoring rule stays fixed.
///
/// An episode ends at either boundary or when the original horizon runs out. [`Self::new`] uses a zero tail value. [`Self::new_with_tail`] accepts a fixed tail estimator matching [`Step::backup`] and [`super::SampledPlanner`]. It calls the estimator once on the final observation only when truncation or the horizon ends with a positive effective discount. Termination, a zero discount on the final edge, and `gamma = 0` skip the call. Rewards stay untouched, and the estimator cannot be swapped while a suffix is retained. Use `gamma = 1` and unit task discounts for undiscounted evaluation. For stochastic outcomes use [`super::SampledPlanner`] to estimate means. Replaying the luckiest sample would overstate the achievable value.
///
/// The method follows [fortified rollout](https://www.mit.edu/~jnt/Papers/J066-97-rollout.pdf) and the saved sequence in [nested Monte Carlo search](https://ijcai.org/proceedings/2009/0083.pdf). The two buffers each hold at most the largest requested horizon in edges. [`Self::try_rebase`] starts a new comparison from an observed state. Neither the states nor the actions have to implement `Clone`.
///
/// ```
/// use arbolearn::rl::{Step, planning::RolloutPlan};
/// let model = |s: &i32, a: &i32| Ok::<_, ()>(Step::new(s + a, f64::from(*a)));
/// let mut plan = RolloutPlan::new(0, model, 3, 1.)?;
/// plan.rollout(|_, _| 1)?;
/// assert!(plan.rollout(|i, _| if i == 0 { 4 } else { 0 })?.improved);
/// assert_eq!(plan.advance().unwrap().action, 4);
/// assert!(!plan.rollout(|_, _| -1)?.improved);
/// assert_eq!(plan.remaining(), 2);
/// assert_eq!(plan.value(), Some(0.));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct RolloutPlan<S, A, T, V = fn(&S) -> f64> {
    root: S,
    step: T,
    tail: V,
    remaining: usize,
    gamma: f64,
    // The next move is at the end of the vector.
    path: Vec<Edge<S, A>>,
    scratch: Vec<Edge<S, A>>,
}

impl<S, A, D, T: FnMut(&S, &A) -> Result<Step<S>, D>> RolloutPlan<S, A, T> {
    /// Start at a live state with no proposed path and a zero tail value. Require a positive horizon and a discount in `[0, 1]`.
    pub fn new(root: S, step: T, horizon: usize, gamma: f64) -> Result<Self, sampled::Error> {
        Self::new_with_tail(root, step, |_| 0., horizon, gamma)
    }
}

impl<S, A, D, T, V> RolloutPlan<S, A, T, V>
where
    T: FnMut(&S, &A) -> Result<Step<S>, D>,
    V: FnMut(&S) -> f64,
{
    /// Start at a live state with no proposed path and a fixed tail value estimator for cutoffs. Require a positive horizon and a discount in `[0, 1]`.
    pub fn new_with_tail(
        root: S,
        step: T,
        tail: V,
        horizon: usize,
        gamma: f64,
    ) -> Result<Self, sampled::Error> {
        if horizon == 0 {
            return Err(sampled::Error::InvalidConfig);
        }
        if !(0.0..=1.).contains(&gamma) {
            return Err(sampled::Error::InvalidDiscount);
        }
        Ok(Self {
            root,
            step,
            tail,
            gamma,
            remaining: horizon,
            path: Vec::new(),
            scratch: Vec::new(),
        })
    }

    /// The simulated state after the committed prefix.
    pub fn state(&self) -> &S {
        &self.root
    }

    /// Maximum number of further steps. Drops to zero at either episode boundary.
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Return of the retained suffix, if one is available.
    pub fn value(&self) -> Option<f64> {
        self.path.last().map(|e| e.value)
    }

    /// The best remaining actions in execution order.
    pub fn actions(&self) -> impl ExactSizeIterator<Item = &A> {
        self.path.iter().rev().map(|edge| &edge.action)
    }

    /// Evaluate a policy from this root. The first argument counts moves from zero within this path.
    ///
    /// # Errors
    ///
    /// See [`Self::try_rollout`].
    pub fn rollout(
        &mut self,
        mut act: impl FnMut(usize, &S) -> A,
    ) -> Result<Trial, Error<D, Infallible>> {
        self.try_rollout(|i, s| Ok(act(i, s)))
    }

    /// Evaluate a sequence with a fallible actor. A zero task discount cuts the return at that edge. Any later suffix keeps its own bootstrap for [`Self::advance`].
    ///
    /// # Errors
    ///
    /// Rejects an exhausted horizon, failed calls, invalid steps, non-finite tail estimates, or non-finite suffix returns. The incumbent, state, and horizon are unchanged on error. The caller owns the internal state of all callbacks.
    pub fn try_rollout<P>(
        &mut self,
        mut act: impl FnMut(usize, &S) -> Result<A, P>,
    ) -> Result<Trial, Error<D, P>> {
        if self.remaining == 0 {
            return Err(sampled::Error::InvalidRoot.into());
        }
        self.assess(None, self.remaining, |depth, s, _| act(depth, s))
    }

    /// Recheck the unplayed actions from an observed live state. Use a
    /// fresh positive horizon, for example the number of real steps left.
    /// The actor receives the step index, the new simulated state and
    /// the old action at that index, if any. It can reject a now-illegal
    /// action, repair it, or extend a short path with a fallback policy.
    /// Old actions remain available by index after a repair.
    ///
    /// This starts a **new comparison**. The first successful trial sets
    /// the baseline even if its return is lower than the previous estimate.
    /// No old reward, state or bootstrap enters that estimate. A change
    /// of model, state or deadline breaks the original improvement guarantee.
    /// For exact dynamics with an unchanged deadline, use [`Self::advance`]
    /// alone to keep the suffix without paying for a replay.
    ///
    /// # Errors
    ///
    /// A zero horizon returns [`sampled::Error::InvalidConfig`]. As in
    /// [`Self::try_rollout`], a failed trial leaves the previous root,
    /// remaining steps and path intact. Callback side effects are external.
    pub fn try_rebase<P>(
        &mut self,
        observed: S,
        horizon: usize,
        act: impl FnMut(usize, &S, Option<&A>) -> Result<A, P>,
    ) -> Result<Trial, Error<D, P>> {
        if horizon == 0 {
            return Err(sampled::Error::InvalidConfig.into());
        }
        self.assess(Some(observed), horizon, act)
    }

    fn assess<P>(
        &mut self,
        observed: Option<S>,
        horizon: usize,
        mut act: impl FnMut(usize, &S, Option<&A>) -> Result<A, P>,
    ) -> Result<Trial, Error<D, P>> {
        self.scratch.clear();
        let root = observed.as_ref().unwrap_or(&self.root);
        let mut old = self.path.iter().rev();
        for depth in 0..horizon {
            let state = self.scratch.last().map_or(root, |e| &e.step.observation);
            let action =
                act(depth, state, old.next().map(|e| &e.action)).map_err(Error::Proposal)?;
            let step = (self.step)(state, &action).map_err(Error::Dynamics)?;
            check_step(&step)?;
            let done = step.end.done();
            self.scratch.push(Edge {
                action,
                step,
                value: 0.,
            });
            if done {
                break;
            }
        }
        let bootstrap = match self.scratch.last() {
            Some(last) if last.step.backup(self.gamma).discount > 0. => {
                let estimate = (self.tail)(&last.step.observation);
                if !estimate.is_finite() {
                    return Err(sampled::Error::InvalidUtility.into());
                }
                estimate
            }
            _ => 0.,
        };
        let path = self
            .scratch
            .iter_mut()
            .map(|entry| (&mut entry.value, entry.step.backup(self.gamma)));
        let value = Continuation::new(bootstrap)
            .back_up(path, |slot, value| *slot = value)
            .ok_or(sampled::Error::InvalidUtility)?
            .value();
        let trial = Trial {
            steps: self.scratch.len(),
            value,
            improved: observed.is_some() || self.value().is_none_or(|v| value > v),
        };
        if let Some(root) = observed {
            self.root = root;
            self.remaining = horizon;
        }
        if trial.improved {
            self.scratch.reverse();
            std::mem::swap(&mut self.scratch, &mut self.path);
        }
        self.scratch.clear();
        Ok(trial)
    }

    /// Follow a proposed sequence until it runs out, then complete the path with `tail`. The depth passed to `tail` counts the prefix. An episode boundary or the remaining horizon can stop the trial before it consumes the sequence.
    ///
    /// For a deterministic decision tree, try one prefix from each [`crate::search::Outcome::variations`] and use the original actor to finish. Only supply actions of the controlled agent. Chance outcomes and an opponent's actions are not controls.
    ///
    /// # Errors
    ///
    /// The same checks and preservation of the current best path as [`Self::try_rollout`] apply.
    pub fn try_prefix<P>(
        &mut self,
        prefix: impl IntoIterator<Item = A>,
        mut tail: impl FnMut(usize, &S) -> Result<A, P>,
    ) -> Result<Trial, Error<D, P>> {
        let mut prefix = prefix.into_iter().fuse();
        self.try_rollout(|i, s| match prefix.next() {
            Some(action) => Ok(action),
            None => tail(i, s),
        })
    }

    /// Commit one move and shift the root to its simulated successor. The decision contains the action and its full return before the move.
    pub fn advance(&mut self) -> Option<Decision<A, f64>> {
        let edge = self.path.pop()?;
        self.remaining = if edge.step.end.done() {
            0
        } else {
            self.remaining - 1
        };
        self.root = edge.step.observation;
        Some(Decision {
            action: edge.action,
            info: edge.value,
        })
    }
}

#[cfg(test)]
mod _tests;
