//! Policy and completion settings for decisions below a fixed root.

use super::{BranchRule, Error, PriorUpdate, Rule};
use crate::root::Utility;
use std::num::NonZeroU32;

/// How to back up a chance node when a fixed tree covers only part of its outcome distribution. This does not affect which outcomes are visited.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChanceBackup {
    /// Condition on observed outcomes, normalizing their probabilities to sum to one.
    #[default]
    Observed,
    /// Start at the predicted afterstate value. Add each visited branch's change from its initial prediction, weighted by its original probability. This preserves the initial contribution of missing outcomes if the prediction was the full one-step expectation. Once every positive outcome has been visited, use the direct expectation.
    Predicted,
}

/// Rules for revaluing an existing game or model tree. The root still returns its visited branches for a separate policy decision. Converting a [`Rule`] preserves the default behavior at incomplete nodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeRule {
    /// How to combine visited branches at each interior decision.
    pub decision: BranchRule,
    /// How to account for outcomes whose probability is positive but whose visit count is zero.
    pub chance: ChanceBackup,
    /// At a partially explored interior decision, let the actor keep the original prediction if it is strictly better than the backed-up policy. Select the entire value vector, including the other players' coordinates. This can preserve an overestimate until every action has been visited.
    pub keep_prediction: bool,
    /// Scale the trace weight by the fraction of the original prior on
    /// actions with completed visits. Disabled by default. See
    /// [`Self::with_prior_coverage`] for the order of operations.
    pub prior_coverage: bool,
    /// Weight on the deeper return at each expanded interior decision.
    /// Zero uses the original prediction, one (default) the backed-up policy.
    /// Apply this after `keep_prediction`. Chance nodes do not consume a
    /// factor. Proven values and final payoffs remain exact.
    pub trace_decay: f64,
    /// Stop at the original prediction after this many transitions.
    /// See [`Self::with_horizon`]. The default reads the whole tree.
    pub horizon: Option<NonZeroU32>,
    /// Count the node prediction once with the original visit backup.
    /// Use [`Self::empirical`] to set compatible options.
    pub empirical_backup: bool,
}

impl Default for TreeRule {
    fn default() -> Self {
        Rule::default().into()
    }
}

impl TreeRule {
    /// Read the original empirical backup with a shorter return horizon.
    /// A decision combines child visits and one vote for its prediction.
    /// Chance weights come from covered probabilities. If an afterstate has
    /// a prediction, it also gets one vote. Keep the original transition
    /// rewards and discounts. This never reallocates a visit.
    ///
    /// A horizon of one reads the first successor's evaluation. A chance
    /// node with no estimate continues to its next predictions. Terminal
    /// returns and proofs remain exact. Use [`NonZeroU32::MAX`] to replay
    /// the entire stored tree.
    ///
    /// Both roles in a [`super::TreeProfile`] must use the same horizon.
    /// The root choice is independent of the empirical backup.
    #[must_use]
    pub fn empirical(depth: NonZeroU32) -> Self {
        Self {
            horizon: Some(depth),
            empirical_backup: true,
            ..Rule::Visits.into()
        }
    }

    /// Limit a read of an existing tree without changing allocation. The
    /// root action counts as transition one. At the limit, replace the
    /// remaining subtree by its original evaluation, before any tightening
    /// of value bounds. Proven outcomes and terminal payoffs remain exact.
    /// A chance node with no evaluation at or beyond the limit combines
    /// the next available estimates with [observed](ChanceBackup::Observed)
    /// probabilities. This includes outcomes proven before a statistics
    /// reset. Empirical replay requires their original visit evidence.
    ///
    /// Apply the configured backup, completion and trace settings strictly
    /// above this boundary. For example, `Rule::GREEDY` with horizon two
    /// backs up one greedy reply after each root action. Both roles in a
    /// [`super::TreeProfile`] must share the limit.
    #[must_use]
    pub const fn with_horizon(mut self, depth: NonZeroU32) -> Self {
        self.horizon = Some(depth);
        self
    }

    /// Mix each interior decision's original prediction with its deeper
    /// return. Validated at readout along with the decision rule.
    #[must_use]
    pub const fn with_trace_decay(mut self, weight: f64) -> Self {
        self.trace_decay = weight;
        self
    }

    /// Use the prior mass covered by visits to control how much of the
    /// deeper return replaces the prediction. If visits cover 30% of the
    /// prior and trace decay is 0.5, use 15% of the deeper return. The
    /// policy itself still uses visited actions and must be valid there.
    /// [`Self::keep_prediction`] takes precedence. The root policy, chance
    /// nodes, and exact payoffs are unchanged.
    ///
    /// This is a heuristic. A poor prior may assign little probability
    /// to an important refutation.
    #[must_use]
    pub const fn with_prior_coverage(mut self) -> Self {
        self.prior_coverage = true;
        self
    }

    /// Check parameters that are independent of the observed branches.
    ///
    /// # Errors
    ///
    /// Rejects invalid decision rules and trace weights outside `[0, 1]`.
    /// Empirical replay requires the visit rule, observed chance outcomes,
    /// unit trace decay and no additional prediction or coverage switches.
    pub fn check_parameters(self) -> Result<(), Error> {
        if self.empirical_backup {
            let expected = Self {
                horizon: self.horizon,
                empirical_backup: true,
                ..Rule::Visits.into()
            };
            if self != expected {
                return Err(Error::InvalidRule);
            }
        }
        if !(0.0..=1.0).contains(&self.trace_decay) {
            return Err(Error::InvalidRule);
        }
        self.decision.check_parameters()
    }

    /// Check the decision and trace weight even on a shallow tree.
    ///
    /// # Errors
    ///
    /// Rejects incompatible charges as in [`BranchRule::check_for`].
    pub fn check_for<U: Utility>(self) -> Result<(), Error> {
        self.check_parameters()?;
        self.decision.check_charge::<U>()
    }
}

impl From<Rule> for TreeRule {
    fn from(rule: Rule) -> Self {
        BranchRule::Weighted(rule).into()
    }
}

impl From<PriorUpdate> for TreeRule {
    fn from(update: PriorUpdate) -> Self {
        BranchRule::Prior(update).into()
    }
}

impl From<BranchRule> for TreeRule {
    fn from(decision: BranchRule) -> Self {
        Self {
            decision,
            chance: ChanceBackup::Observed,
            keep_prediction: false,
            prior_coverage: false,
            trace_decay: 1.,
            horizon: None,
            empirical_backup: false,
        }
    }
}
