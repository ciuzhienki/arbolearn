//! Choose teaching evidence independently of search allocation and play.
use super::{BranchRule, PriorUpdate, Rule};

/// Evidence to teach after search. Independent of which actions receive visits. `Play::Improved` samples this distribution. `Play::Recommended` always executes the original recommendation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Target {
    /// Use the search engine's improved distribution, including its completion and pruning. A sampled tree uses empirical frequencies.
    #[default]
    Improved,
    /// Imitate the single recommendation and teach its Q. This preserves the search's tie breaking and use of visit counts. Root noise can still change the recommendation across seeds.
    Recommended,
    /// Apply a rule to legal slots with values. This can restore mass to a candidate eliminated by sequential halving.
    Weighted(Rule),
    /// Update the original prior on the valued root slots. A sampled
    /// tree uses its empirical policy. Charges apply only at this root.
    Prior(PriorUpdate),
}

impl Target {
    pub(crate) fn branch_rule(self) -> Option<BranchRule> {
        match self {
            Self::Weighted(rule) => Some(rule.into()),
            Self::Prior(update) => Some(update.into()),
            Self::Improved | Self::Recommended => None,
        }
    }

    /// Validate the rule for a particular utility before invoking a
    /// model. The check is independent of whether the actual charge
    /// would be zero at this root.
    ///
    /// # Errors
    ///
    /// As [`BranchRule::check_for`].
    pub fn check_for<U: crate::utility::Utility>(self) -> Result<(), crate::root::Error> {
        self.branch_rule()
            .map_or(Ok(()), BranchRule::check_for::<U>)
    }

    /// Validate a teaching rule before allocating a tree or calling a model.
    /// Checks that require knowing the available actions run at readout.
    ///
    /// # Errors
    ///
    /// Rejects a weighted rule or prior update with invalid parameters.
    pub fn check_parameters(self) -> Result<(), crate::root::Error> {
        self.branch_rule()
            .map_or(Ok(()), BranchRule::check_parameters)
    }
}

impl From<BranchRule> for Target {
    fn from(rule: BranchRule) -> Self {
        match rule {
            BranchRule::Weighted(r) => Self::Weighted(r),
            BranchRule::Prior(update) => Self::Prior(update),
        }
    }
}

impl From<PriorUpdate> for Target {
    fn from(update: PriorUpdate) -> Self {
        Self::Prior(update)
    }
}

impl From<Rule> for Target {
    fn from(rule: Rule) -> Self {
        Self::Weighted(rule)
    }
}
