//! Finite-horizon performance differences under the candidate's discounted state distribution.

use super::{Decision, Error, Mdp, Plan};
use crate::utility::Continuation;

/// The effect of changing decisions or outcomes at one state, accumulated over all remaining horizons.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StateContribution {
    /// Expected visits under the candidate, weighted by all preceding learner and task discounts. Terminal states have no decisions and zero visits here.
    pub discounted_visits: f64,
    /// Signed effect on the start return. A negative value identifies a loss under the candidate. An unchanged row always contributes zero.
    pub contribution: f64,
}

/// Compare returns from the same initial distribution. See [`Mdp::compare_policies`] and [`Mdp::compare_dynamics`].
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyComparison {
    /// Start value under the baseline.
    pub baseline: f64,
    /// Start value under the candidate.
    pub candidate: f64,
    /// One entry per state in model order, including zero rows.
    pub states: Vec<StateContribution>,
}

impl PolicyComparison {
    /// Change in expected return from replacing the baseline.
    #[must_use]
    pub fn change(&self) -> f64 {
        self.candidate - self.baseline
    }

    /// Change left over after summing all contributions. Zero in exact arithmetic. This checks consistency. Even a zero residual gives no error bound because rounding in either policy evaluation can hide a small reward. Check each contribution against the scale of the returns.
    #[must_use]
    pub fn residual(&self) -> f64 {
        let explained = self
            .states
            .iter()
            .fold(Continuation::new(0.), |sum, entry| {
                sum.plus(Continuation::new(entry.contribution))
            });
        if explained.value().is_finite() {
            return self.change() - explained.value();
        }
        // Several large effects of the same sign can precede the effects that cancel them.
        let divisor = self.states.len().next_power_of_two() as f64;
        let scaled = self
            .states
            .iter()
            .fold(Continuation::new(0.), |sum, entry| {
                sum.plus(Continuation::new(entry.contribution / divisor))
            });
        (self.change() / divisor - scaled.value()) * divisor
    }
}

impl Mdp {
    /// Explain the return difference between two deterministic policies, for example the moves recommended at two search budgets. Both use [`Self::evaluate_policy`] conventions.
    ///
    /// For every visit under the candidate policy, compare its decision against the baseline with the **baseline continuation** and the actual number of steps left. Weight that advantage by the probability of reaching the visit and all discounts before it. These contributions sum to the start value difference. Reversing the comparison can change the states receiving credit.
    ///
    /// The computation takes a linear number of model sweeps in `steps`. Checkpoints of the forward distribution keep auxiliary storage proportional to `states * (1 + sqrt(steps))`, plus the two sparse policies.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// let task = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 2, 1.)], vec![Branch::new(1., 1, 0.)]],
    ///     vec![vec![Branch::new(1., 2, 4.)], vec![Branch::new(1., 2, 0.)]],
    ///     vec![vec![], vec![]],
    /// ])?;
    /// let report = task.compare_policies(&[Some(0), Some(0), None], &[Some(1), Some(1), None], 0.5, 2)?;
    /// // Entering state 1 would improve the return by one with the old continuation.
    /// // The new decision there costs four, discounted to two at the start.
    /// assert_eq!(report.change(), -1.);
    /// assert_eq!(report.states[0].contribution, 1.);
    /// assert_eq!(report.states[1].contribution, -2.);
    /// assert_eq!(report.residual(), 0.);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks both policies as in [`Self::evaluate_policy`]. Also rejects non-finite policy values, changes, or contributions.
    pub fn compare_policies(
        &self,
        baseline: &[Option<usize>],
        candidate: &[Option<usize>],
        gamma: f64,
        steps: usize,
    ) -> Result<PolicyComparison, Error> {
        compare(
            Starts::Point(self.start()),
            Plan::deterministic(self, baseline)?,
            Plan::deterministic(self, candidate)?,
            gamma,
            steps,
        )
    }

    /// Measure how a different dynamics model changes the value of one frozen policy.
    ///
    /// `self` supplies the baseline values. `candidate` supplies the visit
    /// distribution. Each state contribution measures the local change in
    /// expected reward and discounted baseline continuation, summed over
    /// those visits with the actual remaining horizons. The contributions
    /// sum to the change in start return as in [`Self::compare_policies`].
    ///
    /// For example, compare a simulator to an independent estimate. An
    /// upstream state can change how often a downstream error matters. To
    /// explain an error in a **policy improvement**, subtract the report
    /// for the original policy from the one for the proposed policy.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// let task = |p| Mdp::new(0, vec![
    ///     vec![vec![Branch::new(p, 1, 0.), Branch::new(1. - p, 2, 0.)]],
    ///     vec![vec![Branch::new(1., 2, -8.)]],
    ///     vec![vec![]],
    /// ]);
    /// let policy = [Some(0), Some(0), None];
    /// let report = task(0.25)?.compare_dynamics(&task(0.75)?, &policy, 0.5, 2)?;
    /// assert_eq!(report.change(), -2.);
    /// assert_eq!(report.states[0].contribution, -2.);
    /// assert_eq!(report.states[1].contribution, 0.);
    /// # Ok::<(),arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The models must use the same start and state indices. The policy
    /// must be valid in both, including terminal rows. Unchosen actions
    /// and outcome support can differ. Arithmetic checks match
    /// [`Self::compare_policies`].
    pub fn compare_dynamics(
        &self,
        candidate: &Self,
        policy: &[Option<usize>],
        gamma: f64,
        steps: usize,
    ) -> Result<PolicyComparison, Error> {
        if self.start() != candidate.start() {
            return Err(Error::Start);
        }
        compare(
            Starts::Point(self.start()),
            Plan::deterministic(self, policy)?,
            Plan::deterministic(candidate, policy)?,
            gamma,
            steps,
        )
    }

    /// As [`Self::compare_policies`], taking a distribution over action slots in each live state. Each visit draws independently. Supply all zeros on terminal rows.
    ///
    /// # Errors
    ///
    /// Checks both distributions as in [`Self::evaluate_mixture`] and arithmetic as in [`Self::compare_policies`].
    pub fn compare_mixtures(
        &self,
        baseline: &[impl AsRef<[f64]>],
        candidate: &[impl AsRef<[f64]>],
        gamma: f64,
        steps: usize,
    ) -> Result<PolicyComparison, Error> {
        compare(
            Starts::Point(self.start()),
            Plan::mixture(self, baseline)?,
            Plan::mixture(self, candidate)?,
            gamma,
            steps,
        )
    }

    /// As [`Self::compare_policies`], averaged over a distribution of initial states. Pass one probability per state. Terminal starts take no decisions and contribute zero. The forward pass handles all starts together, with the same number of sweeps as one fixed start.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch,Mdp};
    /// let task=Mdp::new(0,vec![
    ///     vec![vec![Branch::new(1.,2,0.)],vec![Branch::new(1.,2,4.)]],
    ///     vec![vec![Branch::new(1.,2,1.)],vec![Branch::new(1.,2,0.)]],
    ///     vec![vec![],vec![]],
    /// ])?;
    /// let old=[Some(0),Some(0),None];
    /// let new=[Some(1),Some(1),None];
    /// let result=task.compare_policies_from(&[0.25,0.75,0.],&old,&new,1.,1)?;
    /// assert_eq!(result.change(),0.25);
    /// assert_eq!(result.states[0].contribution,1.);
    /// assert_eq!(result.states[1].contribution,-0.75);
    /// # Ok::<(),arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Self::compare_policies`]. Also checks the length and probabilities of `starts` as in [`crate::root::decision_mass`].
    pub fn compare_policies_from(
        &self,
        starts: &[f64],
        baseline: &[Option<usize>],
        candidate: &[Option<usize>],
        gamma: f64,
        steps: usize,
    ) -> Result<PolicyComparison, Error> {
        compare(
            Starts::mixture(starts, self.states())?,
            Plan::deterministic(self, baseline)?,
            Plan::deterministic(self, candidate)?,
            gamma,
            steps,
        )
    }

    /// As [`Self::compare_mixtures`] with an initial distribution as in [`Self::compare_policies_from`]. Draw the initial state once per episode. Each decision then samples independently from its row.
    ///
    /// # Errors
    ///
    /// Checks `starts` as in [`Self::compare_policies_from`] and both policies as in [`Self::compare_mixtures`].
    pub fn compare_mixtures_from(
        &self,
        starts: &[f64],
        baseline: &[impl AsRef<[f64]>],
        candidate: &[impl AsRef<[f64]>],
        gamma: f64,
        steps: usize,
    ) -> Result<PolicyComparison, Error> {
        compare(
            Starts::mixture(starts, self.states())?,
            Plan::mixture(self, baseline)?,
            Plan::mixture(self, candidate)?,
            gamma,
            steps,
        )
    }
}

mod _distribution;
use _distribution::Starts;

fn compare(
    start: Starts<'_>,
    baseline: Plan<'_>,
    candidate: Plan<'_>,
    gamma: f64,
    steps: usize,
) -> Result<PolicyComparison, Error> {
    let n = baseline.ends.len();
    let candidate_value = start.value(&candidate.evaluate(gamma, steps)?)?;
    let history = candidate.forward(start, gamma, steps)?;
    // The baseline can still have rewards after the candidate has stopped.
    let mut values = baseline.evaluate(gamma, history.stopped)?;
    let mut next = vec![0.; n];
    let mut states = vec![StateContribution::default(); n];
    let mut totals = vec![Continuation::new(0.); n];
    let changed: Vec<_> = baseline
        .rows()
        .zip(candidate.rows())
        .map(|(old, new)| {
            old.actions.len() != new.actions.len()
                || old
                    .actions
                    .iter()
                    .zip(new.actions)
                    .any(|(&(p, a), &(q, b))| p != q || (!std::ptr::eq(a, b) && a != b))
        })
        .collect();
    let mut fixed = false;
    history.reverse(&candidate, gamma, |weights, count| {
        if !fixed {
            baseline.sweep(gamma, &values, &mut next)?;
            fixed = values == next;
        }
        for (((((old, new), &different), &mass), state), total) in baseline
            .rows()
            .zip(candidate.rows())
            .zip(&changed)
            .zip(weights)
            .zip(&mut states)
            .zip(&mut totals)
        {
            if mass == 0. {
                continue;
            }
            state.discounted_visits += _distribution::visits(mass) * count as f64;
            if different {
                let effect = difference(old, new, gamma, &values, mass)?;
                *total = total.plus(Continuation::new(effect).scale(count as f64));
            }
        }
        std::mem::swap(&mut next, &mut values);
        Ok(fixed)
    })?;
    for (state, total) in states.iter_mut().zip(totals) {
        state.contribution = total.value();
        if !state.contribution.is_finite() {
            return Err(Error::NonFinite);
        }
    }
    let report = PolicyComparison {
        baseline: start.value(&values)?,
        candidate: candidate_value,
        states,
    };
    if !report.change().is_finite() || !report.residual().is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(report)
}

fn difference(
    old: Decision<'_>,
    new: Decision<'_>,
    gamma: f64,
    values: &[f64],
    mass: f64,
) -> Result<f64, Error> {
    // The new move with the old continuation can overflow even if both real returns and the weighted advantage fit. Retry at 1/8 to leave room for reward, continuation, subtraction, and the rounding of probability sums.
    for scale in [1., 0.125] {
        let rows = new
            .actions
            .iter()
            .copied()
            .chain(old.actions.iter().map(|&(p, b)| (-p, b)));
        if let Some(advantage) =
            super::joint::<true>(rows, gamma, values, scale, (new.mass, old.mass))
        {
            return Ok(_distribution::weight(mass, advantage) / scale);
        }
    }
    Err(Error::NonFinite)
}

#[cfg(test)]
mod _tests;
