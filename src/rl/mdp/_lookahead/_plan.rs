//! Exhaustive evaluation with the same depth schedule as model search.

use super::{DecisionRule, Error, Lookahead, Mdp, Sweep, ValuePolicy, View};
use crate::rl::returns::ReturnPlan;
use std::num::NonZeroUsize;

impl Mdp {
    /// Expand all actions and chance outcomes with a frozen mixture of
    /// bootstrap horizons. The [ordinary lookahead](Self::lookahead)
    /// and the fitted plan share one sweep implementation. Stop after
    /// `steps` decisions or the last positive term, whichever comes first.
    /// A shorter cut moves all remaining mass to the estimate there.
    ///
    /// After decision `d`, mix the supplied successor estimate with the
    /// result of further search using [`ReturnPlan::lambda`]. Chance
    /// outcomes belong to the preceding decision. The model and rule
    /// choose one continuation for each state and depth. Averaging the
    /// scores of separately optimized horizons can give a different
    /// result because it lets those decisions depend on the stopping time.
    ///
    /// The supplied estimates apply at **every** bootstrap, including
    /// an early cut. Use `None` for zero. Calling the returned policy
    /// again starts a fresh plan. Storage is linear in the state count
    /// plus the sweep workspace and the number of distinct horizons.
    ///
    /// # Errors
    ///
    /// The input checks match [`Self::lookahead`].
    pub fn lookahead_with_plan<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        steps: usize,
        rule: R,
        leaf: Option<&[f64]>,
        plan: &ReturnPlan,
    ) -> Result<ValuePolicy<Lookahead, R>, Error> {
        let mut depth = steps.min(plan.active().1);
        let stops = plan
            .weights()
            .take_while(|&(d, _)| d < depth)
            .filter_map(|(d, weight)| NonZeroUsize::new(d).filter(|_| weight > 0.))
            .collect::<Vec<_>>();
        if stops.is_empty() {
            return self.lookahead(gamma, depth, rule, leaf);
        }
        if !(0.0..=1.0).contains(&gamma) {
            return Err(Error::Iteration);
        }
        let estimates = self.start_values(leaf)?;
        let mut values = estimates.clone();
        let mut next = vec![0.; self.states()];
        let mut sweep = Sweep::new(self, rule)?;
        // A fixed point skips only the rest of the current interval.
        // An earlier bootstrap can still move the continuation away from it.
        for stop in stops.into_iter().rev() {
            sweep.advance(depth - stop.get(), gamma, &mut values, &mut next, None)?;
            let trace = plan.lambda(stop);
            for (v, &estimate) in values.iter_mut().zip(&estimates) {
                *v = trace.mix(estimate, *v);
            }
            depth = stop.get();
        }
        sweep.advance(depth - 1, gamma, &mut values, &mut next, None)?;
        Ok(self.policy(gamma, sweep.readout, values))
    }
}
