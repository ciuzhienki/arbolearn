//! Turn draws from a fixed policy into outcomes of chance nodes.

use super::{Branch, Error, Mdp};
use crate::rl::returns::VTrace;
use crate::root::PolicyCost;
use crate::utility::Backup;

impl Mdp {
    /// Freeze a control policy into the transition law. The new model has only action zero at live states. Each outcome combines an action draw with an environment draw. The state indices, terminal states, rewards, and task discounts are unchanged.
    ///
    /// A complete expectation is equivalent to [`Self::evaluate_mixture`], up to rounding. Use this form to simulate the policy, pass it to a finite tree planner, or study partial coverage. It cannot improve the frozen decisions. The product of two positive probabilities can underflow to zero and remove a rare branch. For expected returns, the direct evaluator keeps the two weights separate and can recover contributions from such branches.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// let task = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 1, 4.)], vec![Branch::new(1., 1, 0.)]],
    ///     vec![vec![], vec![]],
    /// ])?;
    /// let pi = [[0.25, 0.75], [0., 0.]];
    /// let tree = task.policy_model(&pi)?;
    /// assert_eq!(tree.legal(0), Some([0].as_slice()));
    /// assert_eq!(tree.evaluate_policy(&[Some(0), None], 1., 1)?, [1., 0.]);
    /// # Ok::<(),arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks policy rows as in [`Self::evaluate_mixture`] and joint outcome probabilities as in [`Self::new`].
    pub fn policy_model(&self, policy: &[impl AsRef<[f64]>]) -> Result<Self, Error> {
        self.policy_menu(&[policy])
    }

    /// Search over complete policies, preserving each policy's action probabilities.
    /// Slot `k` chooses `policies[k]` for **one transition**. Chance then draws
    /// its action and the environment outcome. The next state can choose again.
    /// Terminal states have no slots. To execute a choice on the original model,
    /// sample the selected policy's row at the current state.
    ///
    /// Exact greedy [countdown](Self::countdown) with a zero leaf can match or
    /// improve on following any one policy throughout, up to rounding. It can
    /// switch policies at every remaining horizon. [`Self::mixture_union`]
    /// gives the planner additional freedom to choose individual actions.
    /// The probability products have the same limits as [`Self::policy_model`].
    ///
    /// ```
    /// use arbolearn::{rl::mdp::{Branch, Mdp}, root::Rule};
    /// let end = |r| vec![Branch::new(1., 2, r)];
    /// let task = Mdp::new(0, vec![
    ///     vec![end(4.), vec![Branch::new(1., 1, 0.)]],
    ///     vec![end(-2.), end(10.)],
    ///     vec![vec![], vec![]],
    /// ])?;
    /// let p = [[1., 0.], [0.25, 0.75], [0.; 2]];
    /// let q = [[0.5, 0.5], [1., 0.], [0.; 2]];
    /// let menu = task.policy_menu(&[p, q])?;
    /// let plan = menu.countdown(1., 2, Rule::GREEDY, None)?;
    /// // Choose q now. If it reaches state 1, switch to p for an expected 7.
    /// assert_eq!(plan[1].source.at(0)?.values, [(0, 4.), (1, 5.5)]);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires at least one policy. Checks each as in [`Self::policy_model`].
    pub fn policy_menu<R: AsRef<[f64]>>(
        &self,
        policies: &[impl AsRef<[R]>],
    ) -> Result<Self, Error> {
        self.freeze_policies(policies, None)
    }

    /// Freeze the same chance tree as [`Self::policy_model`], charging
    /// one [`PolicyCost`] per state before the transition. Use the
    /// charges that generated the policy and its baseline. The original
    /// model remains available for unregularized action returns.
    ///
    /// # Errors
    ///
    /// As for [`Self::policy_model`]. Supply a scalar charge per state,
    /// zero at terminals. Each resulting immediate reward must be finite.
    pub fn policy_model_with_costs(
        &self,
        policy: &[impl AsRef<[f64]>],
        costs: &[PolicyCost],
    ) -> Result<Self, Error> {
        self.check_costs(costs)?;
        self.freeze_policies(&[policy], Some(costs))
    }

    fn check_costs(&self, costs: &[PolicyCost]) -> Result<(), Error> {
        if costs.len() != self.states() {
            return Err(Error::Shape);
        }
        for (state, cost) in costs.iter().enumerate() {
            if let Some(actor) = cost.actor()
                && (actor != 0
                    || cost.is_transfer()
                    || self.legal(state).is_none_or(<[usize]>::is_empty))
            {
                return Err(Error::Policy { state });
            }
        }
        Ok(())
    }

    fn freeze_policies<R: AsRef<[f64]>>(
        &self,
        policies: &[impl AsRef<[R]>],
        costs: Option<&[PolicyCost]>,
    ) -> Result<Self, Error> {
        if policies.is_empty() || policies.iter().any(|p| p.as_ref().len() != self.states()) {
            return Err(Error::Shape);
        }
        let mut rows = Vec::with_capacity(self.states());
        for s in 0..self.states() {
            let cost = costs.and_then(|c| c.get(s)).copied().unwrap_or_default();
            let mut choices = Vec::with_capacity(policies.len());
            for policy in policies {
                let row = policy.as_ref().get(s).ok_or(Error::Shape)?;
                choices.push(self.draw_actions(
                    s,
                    row.as_ref(),
                    |_, _| Ok(()),
                    |(), mut branch| {
                        if !cost.is_zero() {
                            branch.reward =
                                cost.apply(branch.reward).map_err(|_| Error::NonFinite)?;
                        }
                        Ok(branch)
                    },
                )?);
            }
            rows.push(choices);
        }
        Self::new(self.start(), rows)
    }

    /// Build a chance tree for the expected [V-trace advantage](crate::rl::returns::vtrace) of a frozen critic. Use **lambda** as the learner discount when planning or evaluating the returned model. Gamma is already in the edges. Add the original baseline once at the start to obtain the state target.
    ///
    /// Each live state has one move, action zero. Its outcomes draw the behavior action and environment successor. Each uses the same [`VTrace::advantage_edge`] as a sampled path. A zero target probability contributes zero and stops the correction. Actions with no behavior probability are never sampled. At a window boundary the final sampled edge still includes its successor baseline.
    ///
    /// Matched policies give generalized advantage estimation. With zero baselines and matched policies, evaluating at lambda one recovers the expected policy return. As in [`Self::policy_model`], the transformation materializes products of probabilities that can round or underflow.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// let task = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 1, 8.)], vec![Branch::new(1., 1, 0.)]],
    ///     vec![vec![], vec![]],
    /// ])?;
    /// let pi = [[0.75,0.25],[0.,0.]];
    /// let mu = [[0.5,0.5],[0.,0.]];
    /// let trace = task.vtrace_model(&pi, &mu, &[2.,0.], 0.97)?;
    /// // Accept all of the first action and half of the second. The expected advantage is 0.5 * 6 + 0.25 * (-2).
    /// assert_eq!(trace.evaluate_policy(&[Some(0),None], 0.85, 1)?, [2.5,0.]);
    /// # Ok::<(),arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks both distributions as in [`Self::policy_model`], gamma in `[0, 1]`, a baseline per state, and finite values on live decisions and transformed edges. Terminal estimates are ignored.
    pub fn vtrace_model(
        &self,
        target: &[impl AsRef<[f64]>],
        behavior: &[impl AsRef<[f64]>],
        values: &[f64],
        gamma: f64,
    ) -> Result<Self, Error> {
        self.correction_model(
            target,
            behavior,
            values,
            gamma,
            None,
            |_, _, value, target, behavior| VTrace {
                value,
                target,
                behavior,
            },
        )
    }

    /// As [`Self::vtrace_model`] with a regularized baseline. Each
    /// behavior branch uses `rho * (r - cost + d * next - V)`. Apply
    /// to the original task, since [`Self::policy_model_with_costs`]
    /// has already charged the reward and collapsed the action slots.
    /// Tree Backup and Retrace use ordinary Q with the priced successor V.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace_model`]. Supply one scalar charge per
    /// state, zero at terminals.
    pub fn vtrace_model_with_costs(
        &self,
        target: &[impl AsRef<[f64]>],
        behavior: &[impl AsRef<[f64]>],
        values: &[f64],
        gamma: f64,
        costs: &[PolicyCost],
    ) -> Result<Self, Error> {
        self.check_costs(costs)?;
        self.correction_model(
            target,
            behavior,
            values,
            gamma,
            Some(costs),
            |_, _, value, target, behavior| VTrace {
                value,
                target,
                behavior,
            },
        )
    }

    /// Build a chance tree for [Tree Backup](crate::rl::returns::Trace::tree_backup) **after** an initial action. The returned model has the same states and only action zero at each decision. Supply a frozen state baseline and a Q estimate per relevant action. A behavior draw selects the branch to update. Its weight is the target probability.
    ///
    /// To evaluate an action over `h + 1` steps, evaluate action zero on this model for `h` steps using lambda as the discount. Let the result be `C`. Pass `values + lambda * C` to the original model's [`Self::action_value`] with the original gamma. The first action has no trace weight. At `h = 0` this gives a single expected step.
    ///
    /// `q` runs once per action with positive probability in both distributions, in state and action order. Leave unavailable slots out of its lookup table. The baseline can differ from the average Q.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch,Mdp};
    /// let task = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1.,1,1.)],vec![]],
    ///     vec![vec![Branch::new(1.,2,6.)],vec![Branch::new(1.,2,2.)]],
    ///     vec![vec![],vec![]],
    /// ])?;
    /// let pi = [[1.,0.],[0.5,0.5],[0.,0.]];
    /// let v = [0.,2.,0.];
    /// let trace = task.tree_backup_model(&pi,&pi,&v,0.5,|_,_|2.)?;
    /// let c = trace.evaluate_policy(&[Some(0),Some(0),None],1.,1)?;
    /// // Half the time we correct the first action by 0.5 * (6 - 2).
    /// assert_eq!(c[1],1.);
    /// assert_eq!(task.action_value(0,0,0.5,&[0.,v[1]+c[1],0.])?,2.5);
    /// # Ok::<(),arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Self::vtrace_model`]. Also checks the Q estimates used by a correction.
    pub fn tree_backup_model(
        &self,
        target: &[impl AsRef<[f64]>],
        behavior: &[impl AsRef<[f64]>],
        values: &[f64],
        gamma: f64,
        mut q: impl FnMut(usize, usize) -> f64,
    ) -> Result<Self, Error> {
        // min(1, pi / 1) = pi. The outcome probabilities still use the actual behavior.
        self.correction_model(
            target,
            behavior,
            values,
            gamma,
            None,
            |s, a, _, target, _| VTrace {
                value: if target == 0. { 0. } else { q(s, a) },
                target,
                behavior: 1.,
            },
        )
    }

    /// As [`Self::tree_backup_model`] with [Retrace](crate::rl::returns::Trace::retrace) weights `min(1, target / behavior)`. The initial action remains unweighted. Replacing each Q by its state baseline produces the [`Self::vtrace_model`] tree, where the caller instead reads the correction at the current decision.
    ///
    /// # Errors
    ///
    /// As [`Self::tree_backup_model`].
    pub fn retrace_model(
        &self,
        target: &[impl AsRef<[f64]>],
        behavior: &[impl AsRef<[f64]>],
        values: &[f64],
        gamma: f64,
        mut q: impl FnMut(usize, usize) -> f64,
    ) -> Result<Self, Error> {
        self.correction_model(
            target,
            behavior,
            values,
            gamma,
            None,
            |s, a, _, target, behavior| VTrace {
                value: if target == 0. { 0. } else { q(s, a) },
                target,
                behavior,
            },
        )
    }

    fn correction_model(
        &self,
        target: &[impl AsRef<[f64]>],
        behavior: &[impl AsRef<[f64]>],
        values: &[f64],
        gamma: f64,
        costs: Option<&[PolicyCost]>,
        mut correction: impl FnMut(usize, usize, f64, f64, f64) -> VTrace,
    ) -> Result<Self, Error> {
        if target.len() != self.states()
            || behavior.len() != self.states()
            || values.len() != self.states()
        {
            return Err(Error::Shape);
        }
        if !(0.0..=1.).contains(&gamma) {
            return Err(Error::Iteration);
        }
        let mut rows = Vec::with_capacity(self.states());
        let mut pi = vec![0.; self.actions()];
        for (s, ((distribution, sampling), &value)) in
            target.iter().zip(behavior).zip(values).enumerate()
        {
            pi.fill(0.);
            self.visit_distribution(s, distribution.as_ref(), |a, p, _| {
                *pi.get_mut(a).ok_or(Error::Shape)? = p;
                Ok(())
            })?;
            let cost = costs.and_then(|c| c.get(s)).copied().unwrap_or_default();
            let outcomes = self.draw_actions(
                s,
                sampling.as_ref(),
                |a, mu| {
                    if !value.is_finite() {
                        return Err(Error::NonFinite);
                    }
                    Ok(correction(s, a, value, *pi.get(a).ok_or(Error::Shape)?, mu))
                },
                |current, b| {
                    let terminal = self.legal(b.next).ok_or(Error::Shape)?.is_empty();
                    let edge = Backup {
                        reward: b.reward,
                        discount: if terminal { 0. } else { b.discount },
                    };
                    let next = *values.get(b.next).ok_or(Error::Shape)?;
                    let correction = current
                        .advantage_edge_with_cost(edge, gamma, next, cost)
                        .map_err(|_| Error::NonFinite)?;
                    Ok(Branch {
                        reward: correction.reward,
                        discount: correction.discount,
                        ..b
                    })
                },
            )?;
            rows.push(vec![outcomes]);
        }
        Self::new(self.start(), rows)
    }

    fn draw_actions<T: Copy>(
        &self,
        state: usize,
        policy: &[f64],
        mut prepare: impl FnMut(usize, f64) -> Result<T, Error>,
        mut transform: impl FnMut(T, Branch) -> Result<Branch, Error>,
    ) -> Result<Vec<Branch>, Error> {
        let mut branches = Vec::new();
        self.visit_distribution(state, policy, |a, p, outcomes| {
            let context = prepare(a, p)?;
            branches.reserve(outcomes.len());
            for &outcome in outcomes {
                let probability = p * outcome.probability;
                if probability > 0. {
                    branches.push(transform(
                        context,
                        Branch {
                            probability,
                            ..outcome
                        },
                    )?);
                }
            }
            Ok(())
        })?;
        Ok(branches)
    }
}

#[cfg(test)]
mod _tests;
