//! Fit the population distribution to the measured returns of a sampled root.

use super::{CrossEntropy, Error};
use crate::root::{self, decision_mass};
use crate::sampled::{Finalists, Outcome};

impl CrossEntropy {
    /// Weight the visited root slots with `rule` and fit this diagonal Gaussian to them. Return `true` after a fit. When every mean return is equal, return `false` and keep both moments, as in [`Self::step_batch_with_rule`]. This includes a root with a single slot.
    ///
    /// Each slot keeps its own visit count and repeated proposals stay separate. The rule replaces `config.elite`. A prior update conditions on the empirical probabilities in the outcome. The candidate stream never advances. With returns that differ, the result matches [`Self::distill`] on [`Outcome::targets_with`]. Coordinates are borrowed throughout.
    ///
    /// # Errors
    ///
    /// Rejects an empty root, a slot without visits, an invalid rule, mismatched widths, and non-finite coordinates or returns. These checks also apply when every return is equal. A rejected fit leaves the optimizer unchanged.
    ///
    /// ```
    /// use arbolearn::rl::evolution::{CemConfig, CrossEntropy};
    /// use arbolearn::root::Rule;
    /// use arbolearn::sampled::{Move, Outcome};
    /// let config = CemConfig { population: 16, elite: 4, floor: 0.1 };
    /// let mut model = CrossEntropy::new([0.], 1., config, 2)?;
    /// let mut root = Outcome {
    ///     policy: [(1., 4.), (3., 5.), (8., 1.)].map(|(x, mean)| Move {
    ///         action: [x], mean, visits: 1, probability: 1. / 3.,
    ///     }).to_vec(),
    ///     information_sets: 1,
    ///     edges: 3,
    /// };
    /// assert!(model.fit_outcome(&root, Rule::Elite(2))?);
    /// assert_eq!(model.center(), [2.]);
    /// for slot in &mut root.policy {
    ///     slot.mean = 0.;
    /// }
    /// assert!(!model.fit_outcome(&root, Rule::Elite(2))?);
    /// assert_eq!(model.center(), [2.]);
    /// # Ok::<(), arbolearn::rl::evolution::Error>(())
    /// ```
    pub fn fit_outcome<A: AsRef<[f64]>>(
        &mut self,
        outcome: &Outcome<A>,
        rule: impl Into<root::BranchRule>,
    ) -> Result<bool, Error> {
        self.fit_selected(outcome, outcome, rule.into(), false)
    }

    /// Fit a root rule on the survivors of a sampled search. Evaluate
    /// the rule only within their conditional policy. The fit remains
    /// informative when every finalist ties but earlier candidates did
    /// worse. Skip a fit only when the complete population ties.
    ///
    /// # Errors
    ///
    /// As for [`Self::fit_outcome`]. Validate all proposed vectors,
    /// including eliminated ones, and require enough surviving slots
    /// for the requested rule.
    pub fn fit_finalists<A: AsRef<[f64]> + Clone>(
        &mut self,
        result: &Finalists<A>,
        rule: impl Into<root::BranchRule>,
    ) -> Result<bool, Error> {
        if result.slots().len() == result.root().policy.len() {
            return self.fit_outcome(result.root(), rule);
        }
        let all = result.root();
        let ranked = all
            .policy
            .first()
            .is_some_and(|first| all.policy.iter().any(|slot| slot.mean != first.mean));
        self.fit_selected(all, &result.retained(), rule.into(), ranked)
    }

    /// Fit on [paired estimates](Finalists::paired_estimates). A
    /// difference between an eliminated action and a survivor can come
    /// solely from testing on different scenarios. Require a difference
    /// at an elimination boundary or among the corrected final scores.
    ///
    /// # Errors
    ///
    /// As for [`Self::fit_finalists`]. Requires fresh, shared outcomes.
    pub fn fit_paired<A: AsRef<[f64]> + Clone>(
        &mut self,
        result: &Finalists<A>,
        rule: impl Into<root::BranchRule>,
    ) -> Result<bool, Error> {
        self.fit_shared(result, rule.into())
    }

    pub(super) fn fit_shared<A: AsRef<[f64]> + Clone, E>(
        &mut self,
        result: &Finalists<A>,
        rule: root::BranchRule,
    ) -> Result<bool, Error<E>> {
        let estimates = result.paired_estimates().map_err(Error::Halving)?;
        self.fit_selected(
            result.root(),
            &estimates,
            rule,
            result.ranked_before_final().unwrap_or(false),
        )
    }

    fn fit_selected<A: AsRef<[f64]>, E>(
        &mut self,
        population: &Outcome<A>,
        outcome: &Outcome<A>,
        rule: root::BranchRule,
        ranked: bool,
    ) -> Result<bool, Error<E>> {
        for slot in &population.policy {
            self.check_candidate(slot.action.as_ref())?;
            if slot.visits == 0 {
                return Err(Error::InvalidPolicy);
            }
        }
        root::with_policy(outcome.policy.len(), |weights| {
            outcome
                .write_targets(rule, weights)
                .map_err(|error| match error {
                    root::Error::NonFinite => Error::NonFinite,
                    _ => Error::InvalidPolicy,
                })?;
            let mass = decision_mass(weights.iter().copied()).map_err(|_| Error::InvalidPolicy)?;
            if !ranked
                && outcome
                    .policy
                    .first()
                    .is_some_and(|first| outcome.policy.iter().all(|slot| slot.mean == first.mean))
            {
                return Ok(false);
            }
            let selected = outcome
                .policy
                .iter()
                .zip(weights.iter())
                .filter(|(_, p)| **p > 0.)
                .map(|(slot, &p)| (p, slot.action.as_ref()));
            self.fit_samples(selected, mass).map(|()| true)
        })
    }
}
