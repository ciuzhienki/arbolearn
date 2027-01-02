//! Targets for independent steps and contiguous trajectories. Keep rows in time order for [`reanalyze_starts`], or compute multi-step targets before shuffling transitions into replay.
//!
//! Rewards and values use fixed player coordinates. With a single reward, use `f64`.
//! Use [`ReturnFit`] to learn a mixture of horizons from separate reference returns.

use super::{End, Transition};
use crate::utility::{Backup, Utility};
use std::collections::VecDeque;
use std::num::NonZeroUsize;

mod _adaptive;
mod _off_policy;
mod _reanalyze;
mod _total;
mod _vtrace;
use crate::utility::Continuation;
pub use _adaptive::{Forecast, ReturnFit, ReturnPlan};
pub use _reanalyze::{
    TraceConfig, TraceError, bootstrap_returns, reanalyze_advantages, reanalyze_returns,
    reanalyze_starts,
};
use _total::one_step;
pub use _vtrace::{VTrace, reanalyze_vtrace, vtrace};
#[cfg(test)]
mod _tests;
pub use _off_policy::{Trace, off_policy_returns};

/// Errors in return parameters or data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidDiscount,
    InvalidLambda,
    InvalidProbability,
    /// A forecast needs the first decision of a path.
    EmptyPath,
    /// The calibration and forecast used different limits on the length of a path.
    HorizonMismatch,
    /// The actor or transfer in the decision cost does not fit the reward type.
    InvalidCost,
    NonFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidDiscount => "discount must be in [0, 1]",
            Self::InvalidLambda => "lambda must be in [0, 1]",
            Self::EmptyPath => "forecast requires at least one edge",
            Self::HorizonMismatch => "forecast and calibration horizons differ",
            Self::InvalidProbability => {
                "target probability must be in [0, 1] and behavior probability in (0, 1]"
            }
            Self::InvalidCost => "decision cost is incompatible with the reward coordinates",
            Self::NonFinite => "non-finite reward, value, or return",
        })
    }
}

impl std::error::Error for Error {}

#[inline]
pub(super) fn discount(x: f64) -> Result<(), Error> {
    if (0.0..=1.0).contains(&x) {
        Ok(())
    } else {
        Err(Error::InvalidDiscount)
    }
}

// Validate the task edge before a terminal flag, trace cut or zero
// learner discount can mask it. Replay, streaming and search use the
// same range and coordinate checks.
#[inline]
fn check<R: Utility>(edge: Backup<R>) -> Result<(), Error> {
    edge.check_edge(Error::InvalidDiscount, Error::NonFinite)
}

#[inline]
pub(super) fn finite<R: Utility>(x: R) -> Result<R, Error> {
    if crate::root::finite(x) {
        Ok(x)
    } else {
        Err(Error::NonFinite)
    }
}

/// The weight on the continuation beyond the next decision. Zero uses the next prediction. One retains the full path return.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lambda(f64);

impl Lambda {
    /// # Errors
    ///
    /// Rejects non-finite weights or weights outside `[0, 1]`.
    pub fn new(weight: f64) -> Result<Self, Error> {
        if (0.0..=1.0).contains(&weight) {
            Ok(Self(weight))
        } else {
            Err(Error::InvalidLambda)
        }
    }

    pub fn weight(self) -> f64 {
        self.0
    }

    // Combining two independent continuation factors keeps the result
    // in [0, 1]. Fold the estimate into a sampled edge only once.
    #[cfg(feature = "search")]
    pub(in crate::rl) fn compose(self, other: Self) -> Self {
        Self(self.0 * other.0)
    }

    /// Fold the share of the next prediction into an edge before the rest of the trajectory is known. Applying the resulting edge to a later return `G` gives `r + d * ((1 - lambda) * estimate + lambda * G)`. Use this once per transition into a new decision. A final payoff already closes the path.
    ///
    /// Assumes finite estimates and a valid edge. The transformed reward must be representable. For a complete recorded path, [`lambda_returns`] mixes the continuations first to avoid overflowing an intermediate reward.
    ///
    /// ```
    /// use arbolearn::rl::returns::Lambda;
    /// use arbolearn::utility::Backup;
    /// let step = Backup { reward: 1., discount: 0.5 };
    /// let edge = Lambda::new(0.25)?.edge(step, 4.);
    /// assert_eq!(edge.apply(8.), 3.5);
    /// assert_eq!(edge.apply(4.), step.apply(4.));
    /// # Ok::<(), arbolearn::rl::returns::Error>(())
    /// ```
    #[inline]
    pub fn edge<R: Utility>(self, edge: Backup<R>, estimate: R) -> Backup<R> {
        if self.0 == 1. {
            return edge;
        }
        // TD(lambda) is the branch V = Q. Build the residual before
        // applying d so d*(1-lambda) cannot underflow independently.
        edge.then_target(estimate, estimate, self.0)
    }

    pub(in crate::rl) fn mix<R: Utility>(self, estimate: R, later: R) -> R {
        crate::utility::interpolate(estimate, later, self.0)
    }
}

/// Compute forward-view lambda returns in one reverse pass over one environment's stream. The output is in the same order as `rows`. Use [`gae`] to compute advantages before rounding each target to a single value.
///
/// A return uses `reward + gamma * discount * ((1 - lambda) * value(next) + lambda * later_return)`. At truncation or a cut at the end of the slice, the continuation is just `value(next)`. A terminal or zero discount takes only the reward. Consecutive episodes may share a slice.
///
/// # Errors
///
/// Returns an error for invalid discounts, invalid lambda, or non-finite inputs or outputs. The value callback is only called when the estimate affects the target.
pub fn lambda_returns<O, A, R: Utility, I>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    lambda: f64,
    mut value: impl FnMut(&O) -> R,
) -> Result<Vec<R>, Error> {
    let trace = Lambda::new(lambda)?;
    fold_returns(rows, gamma, |_, obs, edge, later| {
        let next = match later {
            Some((_, target)) if lambda == 1.0 => target,
            Some((_, target)) if lambda > 0.0 => target.mix(finite(value(obs))?, trace),
            _ => return Continuation::bootstrap(edge, value(obs)),
        };
        Ok(next.prepend(edge))
    })
}

// The next action belongs to the same trajectory only across a continuing step. A cut or a time limit can still use its final observation.
fn fold_returns<O, A, R: Utility, I, E: From<Error>>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    mut update: impl FnMut(
        usize,
        &O,
        Backup<R>,
        Option<(&Transition<O, A, R, I>, Continuation<R>)>,
    ) -> Result<Continuation<R>, E>,
) -> Result<Vec<R>, E> {
    fold_path(rows, gamma, |index, row, edge, later| {
        let value = if edge.discount == 0. {
            Continuation::new(edge.reward)
        } else {
            update(index, &row.next.observation, edge, later)?
        };
        Ok((value, finite(value.high)?))
    })
}

// All sequential estimators traverse the same edges. At a cut the current decision still gets a label, including any correction to a terminal reward. It cannot read a label after reset.
fn fold_path<O, A, R: Utility, I, T, E: From<Error>>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    mut label: impl FnMut(
        usize,
        &Transition<O, A, R, I>,
        Backup<R>,
        Option<(&Transition<O, A, R, I>, Continuation<R>)>,
    ) -> Result<(Continuation<R>, T), E>,
) -> Result<Vec<T>, E> {
    discount(gamma)?;
    let mut result = Vec::with_capacity(rows.len());
    let mut following = None;
    for (index, row) in rows.iter().enumerate().rev() {
        check(row.next.raw_edge())?;
        let edge = row.next.backup(gamma);
        let later = following.filter(|_| edge.discount != 0. && row.next.end == End::Continuing);
        let (total, item) = label(index, row, edge, later)?;
        result.push(item);
        following = Some((row, total));
    }
    result.reverse();
    Ok(result)
}

/// A return target and its difference from a baseline in the same player coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Advantage<R = f64> {
    /// Target minus the value before the recorded action. GAE and V-trace can preserve small advantages even when the absolute target and baseline round to the same number.
    pub advantage: R,
    /// Complete return in reward units.
    pub target: R,
}

/// Generalized advantage estimates for one chronological stream from a fixed policy snapshot. `value` reads the baseline saved with a decision. A continuing step uses the next decision's baseline. Only a time limit or the last continuing row needs a separate `bootstrap` estimate. Its arguments are the row index and the actual final observation, before reset.
///
/// # Errors
///
/// Checks the same inputs as [`lambda_returns`] and rejects non-finite baselines and differences.
pub fn gae<O, A, R: Utility, I>(
    rows: &[Transition<O, A, R, I>],
    gamma: f64,
    lambda: f64,
    value: impl Fn(&I) -> R,
    bootstrap: impl FnMut(usize, &O) -> R,
) -> Result<Vec<Advantage<R>>, Error> {
    vtrace(
        rows,
        gamma,
        lambda,
        |row| VTrace::on_policy(value(&row.info)),
        bootstrap,
    )
}

/// Streaming targets for a one-step learner. Use one queue per environment.
/// A boundary emits every remaining start, including shorter tails. Each
/// target keeps the first action and its policy data, the accumulated
/// discounted reward, and the final observation. For `k` input decisions the
/// stored discount is `gamma^(k-1)` times the product of their continuations.
/// Pass the **same gamma** to the learner for the final factor.
///
/// **Read each target independently.** Successive starts can overlap.
/// At horizon two, a target from decision 0 to 2 can be followed by one
/// from 1 to 3. Use each target's own successor with [`bootstrap_returns`]
/// or [`reanalyze_returns`] at lambda zero. For [`gae`], replay sequences
/// or multi-step backups, keep the original adjacent transitions. These
/// can include [repeated actions](crate::rl::EnvExt::repeat) or options.
///
/// Intermediate actions come from the behavior policy. No off-policy correction is applied.
#[derive(Clone, Debug)]
pub struct NStep<O, A, R = f64, I = ()> {
    horizon: NonZeroUsize,
    gamma: f64,
    queue: VecDeque<Transition<O, A, R, I>>,
}

impl<O: Clone, A, R: Utility, I> NStep<O, A, R, I> {
    /// # Errors
    ///
    /// Returns [`Error::InvalidDiscount`] if gamma is outside `[0, 1]`.
    pub fn new(horizon: NonZeroUsize, gamma: f64) -> Result<Self, Error> {
        discount(gamma)?;
        Ok(Self {
            horizon,
            gamma,
            queue: VecDeque::new(),
        })
    }

    /// The maximum number of input decisions folded into a target.
    pub fn horizon(&self) -> NonZeroUsize {
        self.horizon
    }

    /// Discount the one-step learner should also use.
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Number of starts still waiting for their horizon.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.queue.len()
    }

    /// The original pending rows, oldest first. To resume after saving it, push these rows into a new queue with the same horizon and gamma. No start in this suffix can already have reached its horizon.
    pub fn pending_rows(&self) -> impl ExactSizeIterator<Item = &Transition<O, A, R, I>> {
        self.queue.iter()
    }

    /// Discard an interrupted trajectory, for example after an environment failure.
    pub fn clear(&mut self) {
        self.queue.clear();
    }

    /// Add one observed step in time order. Feed the returned targets to a
    /// one-step learner or store them for independent replay. Their windows
    /// can overlap even before any shuffling.
    ///
    /// # Errors
    ///
    /// Rejects invalid discounts, non-finite rewards or overflow in any
    /// target due now. A full continuing window emits only its oldest
    /// start. A boundary emits every pending start. On error the previous
    /// rows remain pending without the rejected step.
    pub fn push(
        &mut self,
        row: Transition<O, A, R, I>,
    ) -> Result<Vec<Transition<O, A, R, I>>, Error> {
        let mut out = Vec::new();
        self.push_into(row, &mut out)?;
        Ok(out)
    }

    /// Append completed targets for independent replay or reuse of an output
    /// buffer. Returns the number appended. A continuing step that fills its
    /// horizon needs no intermediate target buffer.
    ///
    /// # Errors
    ///
    /// The same validation as [`Self::push`]. On error neither the queue nor the destination changes.
    pub fn push_into(
        &mut self,
        mut row: Transition<O, A, R, I>,
        out: &mut impl Extend<Transition<O, A, R, I>>,
    ) -> Result<usize, Error> {
        check(row.next.raw_edge())?;
        if self.horizon.get() == 1 {
            row.next.discount = row.next.continuation();
            out.extend([row]);
            return Ok(1);
        }
        let end = row.next.end;
        self.queue.push_back(row);
        if !end.done() && self.pending() < self.horizon.get() {
            return Ok(0);
        }
        let result = self.emit(end, out);
        if result.is_err() {
            self.queue.pop_back();
        }
        result
    }

    /// Treat an early collection cut as a time limit and emit one independent
    /// target per remaining start. For a pause with a later resume, keep the queue instead.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] on overflow, leaving the queue unchanged.
    /// A pending suffix may overflow at this cut even after a successful
    /// push. Inspect [`Self::pending_rows`] and use [`Self::clear`] to discard
    /// an unusable suffix before starting another episode.
    pub fn finish(&mut self) -> Result<Vec<Transition<O, A, R, I>>, Error> {
        let mut output = Vec::new();
        self.finish_into(&mut output)?;
        Ok(output)
    }

    /// As for [`Self::finish`], appending to the same kinds of destination as [`Self::push_into`]. Returns the number appended.
    ///
    /// # Errors
    ///
    /// On overflow the queue and destination are unchanged.
    pub fn finish_into(
        &mut self,
        out: &mut impl Extend<Transition<O, A, R, I>>,
    ) -> Result<usize, Error> {
        self.emit(End::Truncated, out)
    }

    fn emit(
        &mut self,
        end: End,
        out: &mut impl Extend<Transition<O, A, R, I>>,
    ) -> Result<usize, Error> {
        let Some(last) = self.queue.back() else {
            return Ok(0);
        };
        let n = if end.done() { self.queue.len() } else { 1 };
        let mut tails = Vec::with_capacity(n - 1);
        // The consuming one-step learner applies the last factor of gamma.
        let mut path = last.next.backup(1.0);
        let earlier = self.queue.iter().take(self.queue.len() - 1).map(|row| {
            let edge = row.next.backup(self.gamma);
            (edge.discount, edge)
        });
        let root = Continuation::new(path.reward).back_up(earlier, |discount, value| {
            if end.done() {
                tails.push(path);
            }
            path.reward = value;
            path.discount *= discount;
        });
        if root.is_none() {
            if end.done() {
                return Err(Error::NonFinite);
            }
            // Only this start is due. Other starts may receive more rewards.
            let edges = self
                .queue
                .iter()
                .take(self.queue.len() - 1)
                .map(|row| row.next.backup(self.gamma));
            path.reward = Continuation::recover_root(last.next.reward, edges.clone())?;
            path.discount = edges
                .rev()
                .fold(last.next.continuation(), |d, edge| d * edge.discount);
        }
        // Validation is complete. Move out the starts in chronological order.
        for path in std::iter::once(path).chain(tails.into_iter().rev()) {
            let Some(mut row) = self.queue.pop_front() else {
                break;
            };
            if let Some(last) = self.queue.back() {
                row.next.observation = last.next.observation.clone();
            }
            row.next.reward = path.reward;
            row.next.discount = path.discount;
            row.next.end = end;
            out.extend([row]);
        }
        Ok(n)
    }
}
