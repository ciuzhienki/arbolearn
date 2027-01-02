//! Revalue an existing tree while preserving its search statistics.

use super::{Error, PriorUpdate, Rule};

mod conditional;
pub(crate) use conditional::Conditional;
mod evaluation;
pub use evaluation::TreeEvaluation;
mod interior;
pub use interior::{ChanceBackup, TreeRule};
mod profile;
pub use profile::TreeProfile;
mod sweep;
mod target;
pub use target::Target;

/// One decision on a retained tree. Prior updates condition the original
/// policy on visited actions before applying the tilt and optional KL cap.
/// The cap applies independently to each decision along a trajectory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BranchRule {
    /// Apply the selected rule to the visited branch values and counts.
    Weighted(Rule),
    /// Update the prior of the acting player with the visited branch values.
    Prior(PriorUpdate),
}

impl From<Rule> for BranchRule {
    fn from(rule: Rule) -> Self {
        Self::Weighted(rule)
    }
}

impl From<PriorUpdate> for BranchRule {
    fn from(update: PriorUpdate) -> Self {
        Self::Prior(update)
    }
}

impl BranchRule {
    /// Whether scores can affect which branches receive probability.
    /// Given a separate critic, a caller can omit a selector-only
    /// inference when this is false. Visit counts, eligibility and
    /// any fixed prior still apply. Validate the rule independently.
    #[must_use]
    pub fn uses_scores(self) -> bool {
        match self {
            Self::Weighted(Rule::Visits | Rule::EpsilonGreedy(1.)) => false,
            Self::Weighted(_) => true,
            Self::Prior(p) => p.inverse_temperature != 0. && p.max_kl != Some(0.),
        }
    }

    // A fixed prior still needs its weights even when it ignores selector scores.
    pub(crate) const fn uses_priors(self) -> bool {
        matches!(self, Self::Prior(_))
    }

    /// Check the rule before inspecting the visited support.
    ///
    /// # Errors
    ///
    /// Rejects invalid weighting parameters, temperatures or KL limits.
    pub fn check_parameters(self) -> Result<(), Error> {
        match self {
            Self::Weighted(rule) => rule.check_parameters(),
            Self::Prior(update) => update.check_parameters(),
        }
    }

    /// Validate parameters and charges before evaluating a model.
    ///
    /// # Errors
    ///
    /// As [`Self::check_parameters`]. A charge on the actor alone
    /// requires variable-sum utilities. Transfers require two players.
    pub fn check_for<U: super::Utility>(self) -> Result<(), Error> {
        self.check_parameters()?;
        self.check_charge::<U>()
    }

    /// Check the branching factor as well as utility compatibility.
    /// Use before evaluating a known set of actions or proposals.
    ///
    /// # Errors
    ///
    /// As [`Self::check_for`]. Reject empty sets and elite counts
    /// larger than the number of eligible branches.
    pub fn validate_for<U: super::Utility>(self, eligible: usize) -> Result<(), Error> {
        if eligible == 0 {
            return Err(Error::NoDecision);
        }
        match self {
            Self::Weighted(r) => r.validate(eligible),
            Self::Prior(_) => self.check_for::<U>(),
        }
    }

    fn check_charge<U: super::Utility>(self) -> Result<(), Error> {
        if let Self::Prior(update) = self {
            update
                .value
                .check(usize::from(U::PLAYERS), U::fixed_sum().is_some())?;
        }
        Ok(())
    }

    /// Read one policy and value from scored branches. A prior update
    /// uses equal prior weight per slot, independent of visit counts.
    /// Use [`super::prior_targets`] for an explicit prior.
    ///
    /// # Errors
    ///
    /// Checks the rule, active player, support, value objective and every
    /// payoff. A visit rule also requires positive total visits.
    pub fn targets<A, U: super::Utility>(
        self,
        player: super::Player,
        branches: impl IntoIterator<Item = super::Branch<A, U>>,
    ) -> Result<super::TrainingTargets<A, U>, Error> {
        self.branch_labels(player, branches, None)
    }

    /// Choose by one scalar score per branch. Evaluate that policy with
    /// the original branch payoffs in every player's coordinate. Scores
    /// may be logits or rankings and need not be in reward units.
    ///
    /// A visit rule uses the original counts. A prior update uses `priors`
    /// (uniform when omitted) and charges the actor at the supplied
    /// inverse temperature. Match the score scale to that charge when
    /// using a regularized value. All branches must already be eligible.
    ///
    /// ```
    /// use arbolearn::root::{Branch, BranchRule, Rule};
    /// let arms = [Branch::new('a', 10.), Branch::new('b', -2.)];
    /// let mut policy = [0.; 2];
    /// let rule = BranchRule::from(Rule::Argmax);
    /// let (v, _) = rule.write_ranked(0, &arms, &[1., 5.], None, &mut policy)?;
    /// assert_eq!((policy, v), ([0., 1.], -2.));
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires matching lengths, valid parameters, finite scores, valid
    /// payoffs and a valid player. A prior update requires nonnegative
    /// finite weights with positive mass. Discard the output on error.
    pub fn write_ranked<A, U: super::Utility>(
        self,
        player: super::Player,
        branches: &[super::Branch<A, U>],
        scores: &[f64],
        priors: Option<&[f64]>,
        policy: &mut [f64],
    ) -> Result<(U, super::PolicyCost), Error> {
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        let n = branches.len();
        if scores.len() != n || policy.len() != n || priors.is_some_and(|p| p.len() != n) {
            return Err(Error::Dimensions);
        }
        if !scores.iter().all(|x| x.is_finite()) || !branches.iter().all(|b| super::finite(b.value))
        {
            return Err(Error::NonFinite);
        }
        let critic = branches.iter().map(|b| b.value);
        match self {
            Self::Weighted(rule) => {
                let mean = if rule == Rule::Visits {
                    rule.write_branches(player, branches, policy)?
                } else {
                    policy.copy_from_slice(scores);
                    rule.normalize_scores(policy)?;
                    super::policy_mean(policy.iter().copied().zip(critic))
                };
                Ok((mean, super::PolicyCost::default()))
            }
            Self::Prior(update) => {
                update.check_parameters()?;
                let read = |weights: &[f64]| {
                    super::_prior::project(
                        player,
                        scores.iter().copied(),
                        critic,
                        weights,
                        update,
                        policy,
                    )
                };
                match priors {
                    Some(p) if p.iter().any(|&x| !x.is_finite() || x < 0.) => {
                        Err(Error::InvalidRule)
                    }
                    Some(p) => read(p),
                    None => super::with_policy(n, |p| {
                        p.fill(1.);
                        read(p)
                    }),
                }
            }
        }
    }

    // A traversal can reuse one scratch row across decisions. A prior
    // update can revisit the original weights during KL search and pricing.
    pub(crate) fn price_with<A, U: super::Utility>(
        self,
        player: super::Player,
        branches: &[super::Branch<A, U>],
        weights: &mut [f64],
        scratch: &mut Vec<f64>,
        guard: impl FnOnce(U, &[f64]) -> U,
    ) -> Result<(U, super::PolicyCost), Error> {
        match self {
            Self::Weighted(rule) => rule
                .write_branches(player, branches, weights)
                .map(|v| (guard(v, weights), super::PolicyCost::default())),
            Self::Prior(update) => update.project_retained(
                player,
                branches.iter().map(|b| b.value),
                weights,
                scratch,
                guard,
            ),
        }
    }
}

/// Read an already searched tree. Interior decisions update all players'
/// returns before the root chooses among visited actions. The two rules
/// never change allocation, exploration noise or the stored visit counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreePolicy {
    /// Back up visited child actions at each interior node.
    pub interior: TreeRule,
    /// Weight the resulting root branches under the root actor's scores.
    pub root: Rule,
}

impl TreePolicy {
    /// Combine arbitrary interior and root rules.
    #[must_use]
    pub fn new(interior: impl Into<TreeRule>, root: Rule) -> Self {
        Self {
            interior: interior.into(),
            root,
        }
    }

    /// Check the root and all interior parameters before search.
    ///
    /// # Errors
    ///
    /// Rejects invalid rules and decay weights outside `[0, 1]`.
    pub fn check_parameters(self) -> Result<(), Error> {
        self.root.check_parameters()?;
        self.interior.check_parameters()
    }

    /// Set the decay for this read of the tree. With a decision edge
    /// already transformed by `LambdaModel`, the two weights multiply.
    #[must_use]
    pub const fn with_trace_decay(mut self, weight: f64) -> Self {
        self.interior = self.interior.with_trace_decay(weight);
        self
    }

    /// Limit the backup depth as in [`TreeRule::with_horizon`].
    #[must_use]
    pub const fn with_horizon(mut self, depth: std::num::NonZeroU32) -> Self {
        self.interior = self.interior.with_horizon(depth);
        self
    }

    /// Apply [`TreeRule::with_prior_coverage`] to interior decisions.
    #[must_use]
    pub const fn with_prior_coverage(mut self) -> Self {
        self.interior = self.interior.with_prior_coverage();
        self
    }

    /// Keep trusted predictions on partial decisions and afterstates.
    /// In deterministic two-player zero-sum games, exact minimax predictions
    /// then give exact values for every visited root action. A best action
    /// must still be visited. A learned overestimate may persist until full
    /// coverage. Compare on held-out episodes before using this for play.
    pub const PREDICTED: Self = Self {
        interior: TreeRule {
            decision: BranchRule::Weighted(Rule::GREEDY),
            chance: ChanceBackup::Predicted,
            keep_prediction: true,
            prior_coverage: false,
            trace_decay: 1.,
            horizon: None,
            empirical_backup: false,
        },
        root: Rule::Argmax,
    };
}

/// Read a completed tree using either ordinary branch statistics or
/// the original search priors. Prior-aware backends can accept both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TreeReadout {
    /// Revalue all visited branches, then apply a root rule.
    Policy(TreePolicy),
    /// Revalue the same branches, then apply [`super::prior_targets`].
    Prior {
        /// Rule below the root, including chance and depth weighting.
        interior: TreeRule,
        /// Strength and optional relative entropy limit for the root update.
        update: super::PriorUpdate,
    },
}

impl From<TreePolicy> for TreeReadout {
    fn from(policy: TreePolicy) -> Self {
        Self::Policy(policy)
    }
}

impl TreeReadout {
    /// Use `prior * exp(inverse_temperature * Q)` on visited root actions.
    /// Zero conditions the search prior on the observed support. Pass
    /// [`super::PriorUpdate`] to limit movement from that conditional prior.
    /// Search uses uniform weights if the root mask removes all positive priors. Otherwise zero priors keep zero mass, and the visited support must include at least one positive prior. All players' payoff coordinates use the resulting policy.
    #[must_use]
    pub fn prior(interior: impl Into<TreeRule>, update: impl Into<super::PriorUpdate>) -> Self {
        Self::Prior {
            interior: interior.into(),
            update: update.into(),
        }
    }

    /// Use the same update at the root and at every expanded decision.
    /// Each actor updates its original conditional prior independently.
    /// An expanded decision with no visited positive prior is an error.
    /// Chance nodes keep their outcome probabilities.
    ///
    /// ```
    /// use arbolearn::root::{BranchRule, PriorUpdate, TreeReadout};
    /// let update = PriorUpdate::new(2.).with_max_kl(0.05);
    /// let policy = TreeReadout::regularized(update);
    /// assert_eq!(policy.interior().decision, BranchRule::Prior(update));
    /// assert_eq!(policy.root(), policy.interior().decision);
    /// ```
    #[must_use]
    pub fn regularized(update: PriorUpdate) -> Self {
        Self::prior(update, update)
    }

    /// How to select among revalued root branches.
    #[must_use]
    pub const fn root(self) -> BranchRule {
        match self {
            Self::Policy(policy) => BranchRule::Weighted(policy.root),
            Self::Prior { update, .. } => BranchRule::Prior(update),
        }
    }

    /// Rule for all interior decisions and afterstates.
    #[must_use]
    pub const fn interior(self) -> TreeRule {
        match self {
            Self::Policy(policy) => policy.interior,
            Self::Prior { interior, .. } => interior,
        }
    }

    /// Check parameters independent of coverage.
    ///
    /// # Errors
    ///
    /// Rejects invalid interior or root parameters.
    pub fn check_parameters(self) -> Result<(), Error> {
        self.root().check_parameters()?;
        self.interior().check_parameters()
    }

    /// Validate both rules before allocating a tree.
    ///
    /// # Errors
    ///
    /// As [`TreeRule::check_for`] and [`BranchRule::check_for`].
    pub fn check_for<U: super::Utility>(self) -> Result<(), Error> {
        self.root().check_for::<U>()?;
        self.interior().check_for::<U>()
    }
}
