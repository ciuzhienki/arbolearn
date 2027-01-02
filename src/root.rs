//! Policy and value targets from the branches of a decision.
//!
//! A fixed action score, a first backup and the mean from a deeper search all supply a [`Branch`]. The rule decides how to weight those returns. It does not decide which branches to visit. For the default search targets use the search's own `training_targets` method.
//!
//! ```
//! use arbolearn::root::{Branch, Rule};
//!
//! let branches = [Branch::new('a', 1.), Branch::new('b', 3.), Branch::new('c', 3.)];
//! let target = Rule::GREEDY.targets(0, branches)?;
//! assert_eq!(target.policy, [('a', 0.), ('b', 0.5), ('c', 0.5)]);
//! assert_eq!(target.value, Some(3.));
//! # Ok::<(), arbolearn::root::Error>(())
//! ```

use crate::rng::Rng;
use crate::utility::{Player, Utility};

mod _audit;
use arbolearn_numerics::binary as _binary;
mod _dense;
mod _elite;
mod _guard;
#[cfg(feature = "rl")]
mod _joint;
mod _loss;
mod _masked;
mod _mean;
mod _moments;
mod _pooling;
mod _posterior;
mod _prior;
mod _projection;
mod _reservation;
mod _samples;
mod _scores;
mod _selection;
#[cfg(test)]
mod _tests;
#[cfg(any(feature = "rl", feature = "search"))]
mod _tournament;
mod _tree;
mod _visits;
mod _winner;

pub use _audit::{DecisionAudit, DecisionGrade};
pub use _dense::normalize_vector_policy;
pub use _guard::guard_policy;
pub use _loss::{PolicyLoss, policy_loss};
pub use _masked::{masked_argmax_by, masked_maximum_by};
pub use _pooling::Pooling;
pub use _posterior::{Posterior, VisitSampler};
pub use _prior::{
    KlDirection, LogPolicy, PolicyCost, PriorExample, PriorUpdate, PriorValue, improved_policy,
    prior_targets,
};
pub use _projection::{evaluate_masked_policy, evaluate_policy};
pub use _reservation::Reservation;
pub use _samples::{BoundedReturns, BranchSamples, Comparison, PairedSamples};
pub use _selection::{Selection, preferred_maxima};
pub use _tree::{
    BranchRule, ChanceBackup, Target, TreeEvaluation, TreePolicy, TreeProfile, TreeReadout,
    TreeRule,
};
pub use _winner::{masked_argmax, ranked_argmax};

pub(crate) use self::{
    _binary::Products,
    _elite::Elite,
    _mean::{finite, mean_step, policy_mean},
    _samples::Samples,
    _scores::with_policy,
    _tree::Conditional,
    _winner::rank::{first_max, try_first_max},
};
#[cfg(feature = "search")]
pub(crate) use self::{
    _binary::average::MeanBounds,
    _mean::{Mixture, combine, conditional_mean, with_prediction},
    _prior::{improve_at, prior_peak, project_reverse, reverse_offset, scaled_difference},
    _projection::evaluate_slots,
    _tournament::rank as score_rank,
    _winner::rank::first_with_rival,
};
#[cfg(feature = "rl")]
pub(crate) use self::{
    _binary::dot as exact_dot,
    _joint::{exact_reward, joint_value},
};
#[cfg(feature = "learning")]
pub(crate) use self::{
    _loss::checked_scale,
    _moments::{diagonal, residual},
};
#[cfg(any(feature = "rl", feature = "search"))]
pub(crate) use self::{
    _samples::SampleTotal,
    _scores::{checked_argmax, with_policy_in},
    _tournament::Tournament,
};

/// Read one complete payoff in fixed player order. A compact utility such as [`ZeroSum`](crate::utility::ZeroSum) must reproduce every coordinate, including the ones it does not store.
///
/// # Errors
///
/// Rejects an empty or incompatible vector and non-finite payoffs.
pub fn read_payoff<U: Utility>(values: &[f64]) -> Result<U, Error> {
    if U::PLAYERS == 0 || values.len() != usize::from(U::PLAYERS) {
        return Err(Error::Dimensions);
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }
    // The length matches the player range required by Utility.
    #[allow(clippy::indexing_slicing)]
    let value = U::from_coordinates(|p| values[usize::from(p)]);
    if (0..U::PLAYERS).zip(values).any(|(p, &x)| value.of(p) != x) {
        return Err(Error::Dimensions);
    }
    Ok(value)
}

/// The target distribution and its expected return in fixed player coordinates. A terminal may supply a final value without any actions. Each entry is a slot. Several draws can represent the same physical action. If a tree sorts by prior, use [`Self::probability_of`] or [`Self::probabilities_for`] to look up actions by label.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingTargets<A, U = f64> {
    pub policy: Vec<(A, f64)>,
    pub value: Option<U>,
}

/// Check the probabilities of a decision and return their sum in slot order. Use this for borrowed action columns. Repeated proposals count once per slot.
///
/// # Errors
///
/// Returns [`Error::NoDecision`] for an empty distribution, probabilities outside `[0, 1]`, or a total mass farther than `1e-10` from one.
pub fn decision_mass(probabilities: impl Iterator<Item = f64>) -> Result<f64, Error> {
    decision_mass_with_tolerance(probabilities, POLICY_TOLERANCE)
}

const POLICY_TOLERANCE: f64 = 1e-10;

/// As [`decision_mass`] with an absolute tolerance on the sum, for example `1e-6` for a distribution stored in single precision.
///
/// Add successive groups of 65,536 slots in slot order, then add the group sums in the same order. The final group may be shorter. This bounds drift in very wide distributions and matches device label validation.
///
/// # Errors
///
/// Checks each probability as in [`decision_mass`]. Rejects a tolerance outside `[0, 1)` or a sum outside the specified tolerance.
pub fn decision_mass_with_tolerance(
    probabilities: impl Iterator<Item = f64>,
    tolerance: f64,
) -> Result<f64, Error> {
    if !(0.0..1.0).contains(&tolerance) {
        return Err(Error::NoDecision);
    }
    let checked = probabilities.map(|p| {
        if (0.0..=1.0).contains(&p) {
            Ok(p)
        } else {
            Err(Error::NoDecision)
        }
    });
    policy_mass(ordered_sum(checked)?, tolerance)
}

// Balance the two serial reductions for a u32 row. Each probability participates in fewer than 2 * 2^16 additions, for a relative error below 1.46e-11. Preserve slot order within a block, including padding.
const MASS_BLOCK: usize = 1 << (u32::BITS / 2);

#[inline]
fn ordered_sum<T: std::iter::Sum>(slots: impl Iterator<Item = T>) -> T {
    if slots.size_hint().1.is_some_and(|n| n <= MASS_BLOCK) {
        return slots.sum();
    }
    // Sum also propagates the first bad probability for a fallible stream.
    let mut slots = slots.fuse().peekable();
    std::iter::from_fn(|| {
        slots.peek()?;
        Some(slots.by_ref().take(MASS_BLOCK).sum::<T>())
    })
    .sum()
}

#[inline]
fn policy_mass(total: f64, tolerance: f64) -> Result<f64, Error> {
    ((total - 1.).abs() <= tolerance)
        .then_some(total)
        .ok_or(Error::NoDecision)
}

impl<A, U> TrainingTargets<A, U> {
    /// Check the distribution of a decision and return its mass before normalization. Repeated actions count once per slot.
    ///
    /// # Errors
    ///
    /// Rejects an empty policy, a probability outside `[0, 1]` or a sum farther than `1e-10` from one.
    pub fn policy_mass(&self) -> Result<f64, Error> {
        self.policy_mass_with_tolerance(POLICY_TOLERANCE)
    }

    /// Intersect this decision with a second distribution in the same slot order. Return the shared mass and the policy proportional to `min(p, q)`. Both inputs are normalized before comparison. The previous value is cleared. Recompute it with [`Self::evaluate`] if needed.
    ///
    /// For unit-clipped V-trace the mass is the expected accepted fraction of a behavior sample. In a fixed tabular model the normalized overlap is the policy evaluated at the fixed point. Combine duplicate proposals before calling if the recorded probabilities refer to physical actions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Dimensions`] if the slot counts differ and [`Error::NoDecision`] if a distribution is invalid or the two have disjoint support.
    ///
    /// ```
    /// use arbolearn::root::TrainingTargets;
    /// let pi = TrainingTargets { policy: vec![('a', 0.75), ('b', 0.25)], value: Some(3.) };
    /// let (mass, shared) = pi.normalized_overlap(&[0.25, 0.75])?;
    /// assert_eq!(mass, 0.5);
    /// assert_eq!(shared.policy, [('a', 0.5), ('b', 0.5)]);
    /// assert_eq!(shared.value, None);
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    pub fn normalized_overlap(mut self, other: &[f64]) -> Result<(f64, Self), Error> {
        if self.policy.len() != other.len() {
            return Err(Error::Dimensions);
        }
        let left = self.policy_mass()?;
        let right = decision_mass(other.iter().copied())?;
        let mass = ordered_sum(self.policy.iter_mut().zip(other).map(|((_, p), &q)| {
            *p = (*p / left).min(q / right);
            *p
        }));
        if mass == 0. {
            return Err(Error::NoDecision);
        }
        for (_, p) in &mut self.policy {
            *p /= mass;
        }
        self.value = None;
        Ok((mass.min(1.), self))
    }

    /// Translate slot labels without changing their probabilities or the value.
    pub fn map_actions<B>(self, mut map: impl FnMut(A) -> B) -> TrainingTargets<B, U> {
        TrainingTargets {
            policy: self.policy.into_iter().map(|(a, p)| (map(a), p)).collect(),
            value: self.value,
        }
    }
}

/// One candidate and its backed-up value in every player's coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Branch<A, U = f64> {
    pub action: A,
    pub value: U,
    pub visits: u64,
}

impl<A, U> Branch<A, U> {
    /// A single observation, as in a complete one-step sweep.
    pub fn new(action: A, value: U) -> Self {
        Self {
            action,
            value,
            visits: 1,
        }
    }
}

/// A weighting rule on a finite set of candidates. Only [`Self::Visits`] weights by the allocation. All other rules count each slot once, including repeated proposals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Rule {
    /// Empirical frequency among completed visits. When cancellation, underflow or overflow threatens the result, back up the integer counts directly before rounding. Re-evaluating only the stored probabilities can differ because each ratio is already rounded.
    #[default]
    Visits,
    /// Give the first eligible maximum in slot order probability one. Unlike [`Self::GREEDY`], this breaks ties before evaluating a separate critic or another player's payoff.
    Argmax,
    /// Uniform exploration with this probability. Otherwise split the mass among the tied best actions.
    EpsilonGreedy(f64),
    /// Weights proportional to `exp(Q / temperature)`. The returned value is the expected Q, without an entropy bonus.
    Boltzmann(f64),
    /// Keep this many slots by descending value. Ties at the boundary share the remaining mass, as in the cross-entropy method.
    Elite(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Dimensions,
    NoDecision,
    NoVisits,
    InvalidRule,
    NonFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Dimensions => "expected one score, count, mask entry, and probability per slot",
            Self::NoDecision => "expected a decision and a valued action for the acting player",
            Self::NoVisits => "expected a completed visit",
            Self::InvalidRule => {
                "invalid exploration rate, temperature, prior, elite count, trace decay, or return bounds"
            }
            Self::NonFinite => "expected finite returns for all players",
        })
    }
}
impl std::error::Error for Error {}

impl Rule {
    /// Select a chance backup independently of the interior decision rule.
    #[must_use]
    pub fn with_chance(self, chance: ChanceBackup) -> TreeRule {
        TreeRule {
            chance,
            ..self.into()
        }
    }

    pub const GREEDY: Self = Self::EpsilonGreedy(0.);

    /// Whether this policy assigns mass only to actions with the highest score in each row. A single critic can read the maximum directly. With a separate critic, `Argmax` selects the first tie and the other greedy rules share the mass equally. An elite set of size one uses shared ties.
    #[must_use]
    pub const fn is_greedy(self) -> bool {
        matches!(
            self,
            Self::Argmax | Self::EpsilonGreedy(0.) | Self::Elite(1)
        )
    }

    /// Form a policy on just these candidates in input order, then evaluate every player's return under it. Mask actions before calling this method. The actions need no equality, ordering, or cloning.
    ///
    /// # Errors
    ///
    /// Rejects a missing player or branch, non-finite values, zero total visits under [`Rule::Visits`], or an invalid rule. Epsilon must lie in `[0, 1]`, temperature must be finite and positive, and the elite count must be in `1..=len`.
    pub fn targets<A, U: Utility>(
        self,
        player: Player,
        branches: impl IntoIterator<Item = Branch<A, U>>,
    ) -> Result<TrainingTargets<A, U>, Error> {
        BranchRule::from(self).targets(player, branches)
    }

    /// Check the parameters against the number of eligible candidates. For a shared rule on a batch, use the smallest such number across rows. A visit rule additionally requires a positive visit total per row.
    pub fn validate(self, eligible: usize) -> Result<(), Error> {
        if eligible == 0 {
            return Err(Error::NoDecision);
        }
        if matches!(self, Self::Elite(k) if k > eligible) {
            return Err(Error::InvalidRule);
        }
        self.check_parameters()
    }

    /// Additionally require a representable exploration probability per eligible action before sampling. Validate every row before advancing the first stream. For epsilon-greedy the widest row is the strictest. Deterministic play and training labels use [`Self::validate`].
    ///
    /// # Errors
    ///
    /// As for [`Self::validate`]. Returns [`Error::InvalidRule`] if a positive exploration probability rounds to zero on division.
    pub fn validate_sampling(self, eligible: usize) -> Result<(), Error> {
        self.validate(eligible)?;
        if let Self::EpsilonGreedy(epsilon) = self {
            exploration_mass(epsilon, eligible).ok_or(Error::InvalidRule)?;
        }
        Ok(())
    }

    /// Check just the parameters of a shared rule, before the number of branches is known. Use [`Self::validate`] at each decision to also check support.
    pub fn check_parameters(self) -> Result<(), Error> {
        match self {
            Self::Visits | Self::Argmax => Ok(()),
            Self::EpsilonGreedy(epsilon) if (0.0..=1.0).contains(&epsilon) => Ok(()),
            Self::Boltzmann(t) if t.is_finite() && t > 0. => Ok(()),
            Self::Elite(k) if k > 0 => Ok(()),
            _ => Err(Error::InvalidRule),
        }
    }

    // Excluded slots, when present, have zero counts or scores of negative infinity.
    fn normalize(self, weights: &mut [f64], eligible: usize) -> Result<(), Error> {
        self.validate(eligible)?;
        match self {
            Self::Visits => _visits::normalize_counts(weights, None)?,
            Self::Argmax => {
                let i = first_max(weights.iter().copied())
                    .ok_or(Error::NoDecision)?
                    .0;
                weights.fill(0.);
                *weights.get_mut(i).ok_or(Error::Dimensions)? = 1.;
            }
            Self::EpsilonGreedy(epsilon) => {
                let best = best(weights);
                let ties = weights.iter().filter(|&&x| x == best).count();
                let (low, high) = epsilon_weights(epsilon, eligible, ties);
                for p in weights {
                    *p = if *p == best {
                        high
                    } else if *p == f64::NEG_INFINITY {
                        0.
                    } else {
                        low
                    };
                }
            }
            Self::Boltzmann(t) => {
                boltzmann(weights, best(weights), t, 0.);
            }
            Self::Elite(k) => {
                let elite = Elite::select(weights, k);
                for p in weights {
                    *p = elite.weight(*p) / k as f64;
                }
            }
        }
        Ok(())
    }
}

// All inputs have been checked for NaNs. Four independent lanes reduce the dependency chain on wide action tables.
#[inline]
fn best(values: &[f64]) -> f64 {
    let (chunks, rest) = values.as_chunks::<4>();
    let mut peak = [f64::NEG_INFINITY; 4];
    for chunk in chunks {
        for (high, &x) in peak.iter_mut().zip(chunk) {
            if x > *high {
                *high = x;
            }
        }
    }
    peak.into_iter()
        .chain(rest.iter().copied())
        .fold(f64::NEG_INFINITY, f64::max)
}

// A sampled exploration event must carry a representable likelihood into replay.
pub(crate) fn exploration_mass(epsilon: f64, n: usize) -> Option<f64> {
    let mass = epsilon / n as f64;
    (n != 0 && (epsilon == 0. || mass > 0.)).then_some(mass)
}

fn epsilon_weights(epsilon: f64, n: usize, ties: usize) -> (f64, f64) {
    let low = epsilon / n as f64;
    (low, low + (1. - epsilon) / ties as f64)
}

/// Replace a nonempty row of legal logits with softmax priors for a single-precision tree. Like [`Rule::Boltzmann`] with unit temperature, using `f32` exponentiation and `f64` accumulation. Exclude illegal slots before calling this function.
///
/// # Errors
///
/// Rejects empty input or non-finite logits without changing the input.
pub fn softmax_priors(logits: &mut [f32]) -> Result<(), Error> {
    let mut best = f32::NEG_INFINITY;
    for &x in logits.iter() {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }
        best = best.max(x);
    }
    if logits.is_empty() {
        return Err(Error::NoDecision);
    }
    let mut total = 0.;
    for v in logits.iter_mut() {
        *v = (*v - best).exp();
        total += f64::from(*v);
    }
    for v in logits {
        *v = (f64::from(*v) / total) as f32;
    }
    Ok(())
}

// Work relative to the best action. A caller producing single-precision priors can specify an unnormalized floor to retain support.
// Return the shifted partition sum for log losses before any tiny probabilities disappear during normalization.
pub(crate) fn boltzmann(values: &mut [f64], best: f64, temperature: f64, floor: f64) -> f64 {
    let mut sum = 0.;
    for x in values.iter_mut() {
        if *x == f64::NEG_INFINITY {
            *x = 0.;
            continue;
        }
        let delta = *x - best;
        let logit = if delta.is_finite() {
            delta / temperature
        } else {
            *x / temperature - best / temperature
        };
        *x = logit.exp().max(floor);
        sum += *x;
    }
    for x in values {
        *x /= sum;
    }
    sum
}
