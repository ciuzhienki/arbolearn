//! Borrow a planner without changing the simulation configuration.

use super::*;

impl<T, M> SampledPlanner<T, M> {
    /// Use a [frozen mixture](ReturnPlan) for planning and action evaluation.
    /// See [`SampledPolicy::with_return_plan`] for use with halving or pooling.
    pub fn with_return_plan<'a>(&'a mut self, plan: &'a ReturnPlan) -> SampledPolicy<'a, T, M> {
        self.policy().with_return_plan(plan)
    }

    pub(super) fn policy(&mut self) -> SampledPolicy<'_, T, M> {
        SampledPolicy {
            planner: self,
            minimum: None,
            returns: None,
            paired: false,
            readout: (),
        }
    }

    /// Act, teach, and reanalyze from the surviving proposal slots of [`Self::search_halving`]. The original planner remains unchanged. Choose the play and training rules before borrowing the planner. Both recommended play and the recommended label choose the first surviving maximum by mean. The order of a partial last pass carries no information about rank. Empirical targets keep the real counts.
    ///
    /// For replay, an action with zero teaching probability can still have a measured return. Its Q uses all matching visits, including those collected before elimination. Value and cost always use the policy on the retained slots.
    ///
    /// # Errors
    ///
    /// Requires a feasible width, budget, and minimum. The default [`sampled::Widening::Sqrt`] derives the initial width from the visit budget. See [`sampled::TreeConfig::check_halving`].
    ///
    /// ```
    /// use arbolearn::rng::Rng;
    /// use arbolearn::rl::{Policy, Step, planning::{Generator, SampledPlanner}};
    /// use arbolearn::sampled::{RootSchedule, Scenarios};
    /// let schedule = RootSchedule { initial_rounds: 1, scenarios: Scenarios::Shared };
    /// let proposals = Generator::new(|_: &(), rng| rng.open01(), |_| 0.);
    /// let step = |_: &(), a: &f64, rng: &mut Rng| {
    ///     Ok::<_, ()>(Step::terminal((), a + rng.open01()))
    /// };
    /// let mut planner = SampledPlanner::repeated_sweep(step, proposals, 8, schedule)?;
    /// planner.config.simulations = 24;
    /// let decision = planner.halving(2)?.act(&(), &mut Rng::new(7))?;
    /// assert_eq!(decision.info.policy.len(), 2);
    /// assert!(decision.info.policy.iter().all(|&(x, _)| x <= decision.action));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn halving(&mut self, minimum: u32) -> Result<SampledPolicy<'_, T, M>, sampled::Error> {
        self.config.check_halving(minimum)?;
        Ok(SampledPolicy {
            planner: self,
            minimum: Some(minimum),
            returns: None,
            paired: false,
            readout: (),
        })
    }

    /// As [`Self::halving`] with [paired scores](crate::sampled::Finalists::paired_estimates) on a partial last round. Apply any pooling after this correction. Recommendations use the corrected means. Visit frequencies keep the actual counts. Queries for a surviving action use its paired estimate even at zero probability. Only an action absent from the survivors falls back to the raw evidence.
    ///
    /// # Errors
    ///
    /// As for [`Self::halving`]. Requires shared, fresh root scenarios.
    pub fn paired_halving(
        &mut self,
        minimum: u32,
    ) -> Result<SampledPolicy<'_, T, M>, sampled::Error> {
        if !self.config.pairs_outcomes() {
            return Err(sampled::Error::InvalidConfig);
        }
        let mut policy = self.halving(minimum)?;
        policy.paired = true;
        Ok(policy)
    }

    /// Pool estimates before both teaching and playing. The search itself still visits individual slots. [`Pooling::Merge`] also combines counts, so the most visited **action** can differ from the most visited slot. Use [`Pooling::ShareMeans`] to preserve the original visit allocation and proposal metadata.
    ///
    /// The key must identify interchangeable actions. Use the physical action for discrete controls. A greedy sweep over repeated noisy draws can otherwise pick an action for its luckiest individual observation.
    ///
    /// ```
    /// use arbolearn::rl::{Policy, Step, planning::{Generator, SampledPlanner}};
    /// use arbolearn::{rng::Rng, sampled::Pooling};
    /// let proposal = Generator::new(|_: &(), rng| rng.open01() < 0.5, |_| 0.);
    /// let step = |_: &(), &risky: &bool, rng: &mut Rng| {
    ///     let reward = if risky { 10. * f64::from(rng.open01() < 0.5) } else { 6. };
    ///     Ok::<_, ()>(Step::terminal((), reward))
    /// };
    /// let mut planner = SampledPlanner::sweep(step, proposal, 64);
    /// let mut actor = planner.pooled_by(Pooling::Merge, |a| a);
    /// let decision = actor.act(&(), &mut Rng::new(11))?;
    /// assert!(decision.info.policy.len() <= 2);
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    pub fn pooled_by<S, D, K, F>(&mut self, mode: Pooling, key: F) -> PooledPlanner<'_, T, M, F>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
        F: Fn(M::Candidate) -> K,
        K: Eq + Hash,
    {
        self.policy().pooled_by(mode, key)
    }
}

impl<'a, T, M> SampledPolicy<'a, T, M> {
    /// Pool the surviving slots only. Elimination operates on the original proposals. See [`SampledPlanner::pooled_by`] for the key contract.
    pub fn pooled_by<S, D, K, F>(self, mode: Pooling, key: F) -> PooledPlanner<'a, T, M, F>
    where
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
        F: Fn(M::Candidate) -> K,
        K: Eq + Hash,
    {
        SampledPolicy {
            planner: self.planner,
            minimum: self.minimum,
            returns: self.returns,
            paired: self.paired,
            readout: (mode, key),
        }
    }
}

impl<'a, T, M, R> SampledPolicy<'a, T, M, R> {
    /// Apply conditional continuation weights at the requested decision depths.
    /// This multiplies the planner's fixed [`SampledPlanner::lambda`]. Leave it
    /// at one to use the fitted schedule alone. The search budget is unchanged.
    #[must_use]
    pub fn with_return_plan(mut self, plan: &'a ReturnPlan) -> Self {
        self.returns = Some(plan);
        self
    }
}
