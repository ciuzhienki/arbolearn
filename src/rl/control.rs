//! Discrete control. A policy considers only the actions in the current observation. Q-learning uses a greedy target. Expected SARSA takes the expectation under a specified policy.

use super::{ActionEstimate, Decision, Discrete};
use crate::rng::Rng;
use crate::root::{self, BranchRule, Rule};
use std::collections::HashSet;
use std::hash::Hash;

mod _critic;
mod _streams;
pub use _critic::{CriticError, PolicyWithCritic};
mod _collector;
pub use _collector::{ActionProbability, CollectionError, Collector, Recorded};
mod _guard;
pub use _guard::{Guarded, GuardedDecision};
mod _frozen;
pub use _frozen::{FrozenActions, FrozenPolicy};
mod _table;
mod _values;
pub use _values::{
    ActionPrior, DecisionRule, DoubleError, DoublePolicy, Scorer, Scores, ValueError, ValuePolicy,
};
#[cfg(test)]
mod _tests;
pub use _table::{QTable, TableLearner, TablePolicy, Update};

/// Invalid control inputs. A rejected update leaves the table unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoActions,
    DuplicateAction,
    IllegalAction,
    WrongValueCount,
    MissingValue,
    InvalidProbability,
    NonFinite,
    InvalidEpsilon,
    InvalidDiscount,
    InvalidLearningRate,
    InvalidTemperature,
    InvalidRule,
    InvalidPlayer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoActions => "expected an actionable observation",
            Self::DuplicateAction => "duplicate legal action",
            Self::IllegalAction => "recorded action was unavailable",
            Self::WrongValueCount => {
                "expected a value per legal action or one complete target per row"
            }
            Self::MissingValue => "no estimate for a required action",
            Self::InvalidProbability => "expected a normalized decision policy",
            Self::NonFinite => "non-finite reward, value, or update",
            Self::InvalidEpsilon => "epsilon must be in [0, 1]",
            Self::InvalidDiscount => "discount must be in [0, 1]",
            Self::InvalidLearningRate => "learning rate must be in (0, 1]",
            Self::InvalidPlayer => "acting player has no corresponding utility coordinate",
            Self::InvalidRule => "invalid rule for these legal actions",
            Self::InvalidTemperature => "temperature must be finite and positive",
        })
    }
}

impl std::error::Error for Error {}

impl From<std::convert::Infallible> for Error {
    fn from(never: std::convert::Infallible) -> Self {
        match never {}
    }
}

impl From<root::Error> for Error {
    fn from(error: root::Error) -> Self {
        match error {
            root::Error::NoDecision => Self::NoActions,
            root::Error::NonFinite => Self::NonFinite,
            root::Error::Dimensions => Self::WrongValueCount,
            root::Error::InvalidRule | root::Error::NoVisits => Self::InvalidRule,
        }
    }
}

impl From<EpsilonGreedy> for Rule {
    fn from(policy: EpsilonGreedy) -> Self {
        Self::EpsilonGreedy(policy.epsilon())
    }
}

// Small legal sets use linear scans and a fixed-size stack buffer.
const SMALL_ACTIONS: usize = 16;

impl<S, A: Eq + Hash> Discrete<S, A> {
    /// Draw an action by applying a root rule to one score per legal action in observation order. Report the marginal probability used in replay.
    ///
    /// # Errors
    ///
    /// Checks the legal set, row width, finite values, and rule before drawing.
    pub fn choose_with(
        &self,
        values: &[f64],
        rule: impl DecisionRule<Self, A>,
        rng: &mut Rng,
    ) -> Result<Decision<A, Behavior>, Error>
    where
        A: Clone,
    {
        self.choose_with_cost(values, rule, rng)
            .map(|(decision, _)| decision)
    }

    /// Keep the current policy cost alongside the sampled action. This
    /// consumes the same random draw as [`Self::choose_with`].
    ///
    /// # Errors
    ///
    /// As for [`Self::choose_with`].
    pub fn choose_with_cost(
        &self,
        values: &[f64],
        rule: impl DecisionRule<Self, A>,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<A, Behavior>, Error>
    where
        A: Clone,
    {
        self.check_actions()?;
        if values.len() != self.actions.len() {
            return Err(Error::WrongValueCount);
        }
        let ((i, probability), cost) = match rule.branch_rule() {
            BranchRule::Weighted(r) => (r.sample_scores(values, rng)?, root::PolicyCost::default()),
            branch @ BranchRule::Prior(_) => {
                self.with_policy(&rule, branch, values, None, |_, cost, p| {
                    let draw = root::Selection::Sample
                        .draw(p.iter().copied(), rng)
                        .ok_or(root::Error::NoDecision)?;
                    Ok((draw, cost))
                })?
            }
        };
        Ok((
            Decision {
                action: self.actions.get(i).ok_or(Error::NoActions)?.clone(),
                info: Behavior { probability },
            },
            cost,
        ))
    }

    /// Read a recorded action and its baseline from one score per legal
    /// slot, using the same sweep as [`Self::choose_with`]. Pass `None`
    /// for a bootstrap. A KL price changes only the baseline.
    ///
    /// # Errors
    ///
    /// The legal set must be nonempty and distinct, the requested action
    /// legal, the scores finite and the rule valid on this observation.
    pub fn estimate_with(
        &self,
        values: &[f64],
        action: Option<&A>,
        rule: impl DecisionRule<Self, A>,
    ) -> Result<ActionEstimate, Error> {
        self.estimate_and_cost(values, action, rule).map(|v| v.0)
    }

    /// As [`Self::estimate_with`], retaining the regularization cost
    /// to charge to a sampled reward in a state-return estimator.
    /// The cost describes the state even when no action is requested.
    /// A bootstrap uses the full baseline without another charge.
    ///
    /// # Errors
    ///
    /// As [`Self::estimate_with`].
    pub fn estimate_and_cost(
        &self,
        values: &[f64],
        action: Option<&A>,
        rule: impl DecisionRule<Self, A>,
    ) -> Result<(ActionEstimate, root::PolicyCost), Error> {
        self.check_actions()?;
        if values.len() != self.actions.len() {
            return Err(Error::WrongValueCount);
        }
        let index = action
            .map(|a| {
                self.actions
                    .iter()
                    .position(|x| x == a)
                    .ok_or(Error::IllegalAction)
            })
            .transpose()?;
        match rule.branch_rule() {
            BranchRule::Weighted(r) => Ok((
                match index {
                    Some(i) => r.action_estimate(values, i)?,
                    None => ActionEstimate::bootstrap(r.expected(values)?),
                },
                root::PolicyCost::default(),
            )),
            branch @ BranchRule::Prior(_) => {
                Ok(
                    self.with_policy(&rule, branch, values, None, |value, cost, p| {
                        let estimate = if let Some(i) = index {
                            ActionEstimate {
                                value,
                                q: *values.get(i).ok_or(root::Error::Dimensions)?,
                                probability: root::Selection::Sample
                                    .probability(p.iter().copied(), i)
                                    .ok_or(root::Error::NoDecision)?,
                            }
                        } else {
                            ActionEstimate::bootstrap(value)
                        };
                        Ok((estimate, cost))
                    })?,
                )
            }
        }
    }

    // One visit per legal action in observation order. As for a tree,
    // the root rule only reads the prior iterator when it needs weights.
    fn with_policy<T>(
        &self,
        rule: &impl DecisionRule<Self, A>,
        branch: BranchRule,
        scores: &[f64],
        critic: Option<&[f64]>,
        read: impl FnOnce(f64, root::PolicyCost, &[f64]) -> Result<T, root::Error>,
    ) -> Result<T, root::Error> {
        branch.with_slot_policy(
            (0, scores, critic),
            &mut Vec::new(),
            |q| *q,
            |_| 1,
            self.actions.iter().map(|a| rule.prior(self, a)),
            |p, v, cost| read(v, cost, p),
        )?
    }

    /// Checks that this is a nonempty set of legal actions. Small sets need no allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoActions`] or [`Error::DuplicateAction`].
    pub fn check_actions(&self) -> Result<(), Error> {
        let actions = &self.actions;
        if actions.is_empty() {
            return Err(Error::NoActions);
        }
        let repeated = if actions.len() <= SMALL_ACTIONS {
            actions.iter().enumerate().any(|(i, a)| {
                let (earlier, _) = actions.split_at(i);
                earlier.contains(a)
            })
        } else {
            let mut seen = HashSet::with_capacity(actions.len());
            actions.iter().any(|a| !seen.insert(a))
        };
        if repeated {
            Err(Error::DuplicateAction)
        } else {
            Ok(())
        }
    }
}

/// Convert a row of legal action values to a distribution or to search priors. Temperature has the same units as the returns. Lower temperatures concentrate mass on the larger estimates.
///
/// ```
/// use arbolearn::rl::control::Boltzmann;
/// let mut scores = [2.0, 2.0, 2.0];
/// Boltzmann::new(0.5)?.normalize(&mut scores)?;
/// assert_eq!(scores, [1.0 / 3.0; 3]);
/// # Ok::<(), arbolearn::rl::control::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Boltzmann(f64);

impl Boltzmann {
    /// # Errors
    ///
    /// Requires a finite, positive temperature.
    pub fn new(temperature: f64) -> Result<Self, Error> {
        if temperature > 0. && temperature.is_finite() {
            Ok(Self(temperature))
        } else {
            Err(Error::InvalidTemperature)
        }
    }

    /// Normalize in place. Keep even a very unfavorable legal move in the support after conversion to single precision. The minimum unnormalized weight relative to the best is `f32::MIN_POSITIVE`.
    ///
    /// # Errors
    ///
    /// Rejects an empty or non-finite row without changing it.
    pub fn normalize(self, values: &mut [f64]) -> Result<(), Error> {
        if values.is_empty() {
            return Err(Error::NoActions);
        }
        let mut best = f64::NEG_INFINITY;
        for &x in values.iter() {
            if !x.is_finite() {
                return Err(Error::NonFinite);
            }
            best = best.max(x);
        }
        crate::root::boltzmann(values, best, self.0, f64::from(f32::MIN_POSITIVE));
        Ok(())
    }
}

/// The probability of the sampled action under the behavior policy, including ties and exploration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Behavior {
    pub probability: f64,
}

/// Choose uniformly among the best actions, with probability `epsilon` of sampling from *all* legal actions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpsilonGreedy(f64);

impl EpsilonGreedy {
    pub const GREEDY: Self = Self(0.0);
    pub const UNIFORM: Self = Self(1.0);

    /// # Errors
    ///
    /// Returns [`Error::InvalidEpsilon`] for probabilities outside `[0, 1]`.
    pub fn new(epsilon: f64) -> Result<Self, Error> {
        if (0.0..=1.0).contains(&epsilon) {
            Ok(Self(epsilon))
        } else {
            Err(Error::InvalidEpsilon)
        }
    }

    #[must_use]
    pub fn epsilon(self) -> f64 {
        self.0
    }

    // A positive exploration rate must leave representable mass on every legal action.
    pub(crate) fn uniform_mass(self, n: usize) -> Result<f64, Error> {
        if n == 0 {
            return Err(Error::NoActions);
        }
        root::exploration_mass(self.0, n).ok_or(Error::InvalidProbability)
    }

    /// Sample and report the marginal probability of the chosen action. Supply values in legal action order.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid action set or missing or non-finite values.
    pub fn choose<S, A: Eq + Hash + Clone>(
        self,
        obs: &Discrete<S, A>,
        values: &[f64],
        rng: &mut Rng,
    ) -> Result<Decision<A, Behavior>, Error> {
        obs.choose_with(values, self, rng)
    }

    /// Evaluate a recorded action by its index among the legal values. Tied maxima share the greedy mass as in [`Self::choose`].
    ///
    /// # Errors
    ///
    /// Rejects a missing index, an empty list, or non-finite values.
    pub fn action_estimate(self, values: &[f64], index: usize) -> Result<ActionEstimate, Error> {
        Rule::from(self)
            .action_estimate(values, index)
            .map_err(|e| match e {
                root::Error::Dimensions => Error::IllegalAction,
                _ => e.into(),
            })
    }

    /// Expected value of this policy. The scaled mean keeps the expectation finite at large magnitudes.
    ///
    /// # Errors
    ///
    /// Returns an error for empty or non-finite values.
    pub fn expected(self, values: &[f64]) -> Result<f64, Error> {
        Ok(Rule::from(self).expected(values)?)
    }
}
