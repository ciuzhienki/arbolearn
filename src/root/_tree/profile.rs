use super::{Error, TreeRule};
use crate::root::Utility;

/// A policy profile for re-evaluating decisions below a fixed root.
/// The role depends on the player to act at each node. A pass or a
/// repeated turn does not imply any particular change of role.
///
/// Both rules must agree on the horizon, empirical replay and chance backup. A chance outcome
/// belongs to neither decision maker. Each decision still maximizes
/// or samples in its own player's coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeProfile {
    /// Later decisions made by the original root player.
    pub root_player: TreeRule,
    /// Decisions made by all other players.
    pub others: TreeRule,
}

impl From<TreeRule> for TreeProfile {
    fn from(rule: TreeRule) -> Self {
        Self {
            root_player: rule,
            others: rule,
        }
    }
}

impl TreeProfile {
    /// Use different interior rules for the root player and everyone else.
    #[must_use]
    pub fn new(root_player: impl Into<TreeRule>, others: impl Into<TreeRule>) -> Self {
        Self {
            root_player: root_player.into(),
            others: others.into(),
        }
    }

    /// Plan one backup per distinct profile without allocating. The returned
    /// slice contains the distinct profiles in first-use order. Each index
    /// maps an original column to its entry in that slice. The remaining
    /// array slots are scratch. This only groups rules, so a backend still
    /// needs to check the rules for its utility and representation.
    ///
    /// ```
    /// use arbolearn::root::{Rule, TreeProfile};
    /// let one = TreeProfile::new(Rule::GREEDY, Rule::Visits);
    /// let two = TreeProfile::new(Rule::Visits, Rule::GREEDY);
    /// let mut rules = [one, one, two, one];
    /// let (unique, index) = TreeProfile::compact(&mut rules);
    /// assert_eq!(unique, &[one, two]);
    /// assert_eq!(index, [0, 0, 1, 0]);
    /// ```
    pub fn compact<const N: usize>(profiles: &mut [Self; N]) -> (&[Self], [usize; N]) {
        let mut used = 0;
        let index = std::array::from_fn(|i| {
            // All previous swaps touched only the preceding prefix.
            let (before, current) = profiles.split_at(i);
            let (unique, _) = before.split_at(used);
            if let Some(j) = unique.iter().position(|p| Some(p) == current.first()) {
                return j;
            }
            if used != i {
                profiles.swap(used, i);
            }
            used += 1;
            used - 1
        });
        (profiles.split_at(used).0, index)
    }

    /// Check both sets of decision parameters, even for unobserved roles.
    ///
    /// # Errors
    ///
    /// As for [`TreeRule::check_parameters`]. Also rejects a disagreement
    /// about how to handle chance, empirical replay or the horizon.
    pub fn check_parameters(self) -> Result<(), Error> {
        if self.root_player.chance != self.others.chance
            || self.root_player.horizon != self.others.horizon
            || self.root_player.empirical_backup != self.others.empirical_backup
        {
            return Err(Error::InvalidRule);
        }
        self.root_player.check_parameters()?;
        self.others.check_parameters()
    }

    /// Validate both sets of rules for this utility representation.
    ///
    /// # Errors
    ///
    /// As for [`Self::check_parameters`] and [`TreeRule::check_for`].
    pub fn check_for<U: Utility>(self) -> Result<(), Error> {
        self.check_parameters()?;
        self.root_player.decision.check_charge::<U>()?;
        self.others.decision.check_charge::<U>()
    }
}
