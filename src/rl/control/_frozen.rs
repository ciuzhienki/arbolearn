//! Treat search labels as a fixed policy with a baseline for each recorded state.

use super::{Decision, Discrete, Error, Rng, root};
use crate::rl::{ActionQuery, BatchInput, BatchPolicy, Policy, PolicyEstimate, PolicyEvaluator};
use crate::rng::WeightScale;
use crate::root::Selection;
use crate::utility::Utility;
use std::borrow::Cow;
use std::num::NonZeroUsize;

mod _actions;
mod _states;
pub use _actions::FrozenActions;

type Observation = Discrete<usize, usize>;

#[derive(Clone, Copy, Debug)]
struct Row<U> {
    value: U,
    scale: WeightScale,
    support: NonZeroUsize,
}

impl<U: Utility> Row<U> {
    fn new(probabilities: &[f64], value: U) -> Result<Self, Error> {
        if !root::finite(value) {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            value,
            scale: WeightScale::new(probabilities.iter().copied())
                .ok_or(Error::InvalidProbability)?,
            support: NonZeroUsize::new(probabilities.iter().filter(|&&p| p > 0.).count())
                .ok_or(Error::NoActions)?,
        })
    }
}

/// A reusable policy and baseline from completed searches. The state of a [`Discrete`] observation is the row index. The action is a column index. Include the player, history, and time remaining in the choice of row whenever they change a prediction.
///
/// A query never runs a model or samples an action. Use the same labels for [`crate::rl::returns::reanalyze_vtrace`], [`crate::rl::returns::bootstrap_returns`], and sampling. Only positive policy mass must be legal. A legal action outside the support has probability zero. Use [`Self::with_eligibility`] to preserve an explicit mask for recorded actions.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, control::FrozenPolicy};
/// use arbolearn::root::{Branch, Rule};
/// use arbolearn::rng::Rng;
///
/// let targets = Rule::Visits.targets(0, [Branch::new(2, 1.), Branch::new(2, 3.)])?;
/// let mut frozen = FrozenPolicy::from_targets(4, &[targets])?;
/// let choice = frozen.act(&Discrete::new(0, [2, 0]), &mut Rng::new(7))?;
/// assert_eq!(choice.action, 2);
/// assert_eq!(choice.info.value, 2.);
/// assert_eq!(choice.info.probability, 1.);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct FrozenPolicy<'a, U = f64> {
    actions: usize,
    probabilities: Cow<'a, [f64]>,
    eligible: Option<Cow<'a, [bool]>>,
    rows: Vec<Option<Row<U>>>,
    costs: Cow<'a, [root::PolicyCost]>,
    selection: Selection,
}

impl<U: Utility> FrozenPolicy<'static, U> {
    /// Collect one search target per state. Repeated proposals of the same physical action contribute their combined probability.
    /// A [`root::TrainingTargets`] row does not retain a KL cost. For
    /// regularized labels use [`Self::from_batch`] or [`Self::with_costs`]
    /// before evaluating state returns.
    ///
    /// # Errors
    ///
    /// Rejects invalid shapes, action IDs, probabilities, missing baselines, and non-finite payoffs. Supply decisions only.
    pub fn from_targets(
        actions: usize,
        targets: &[root::TrainingTargets<usize, U>],
    ) -> Result<Self, Error> {
        let size = actions
            .checked_mul(targets.len())
            .filter(|&n| n > 0 && n <= isize::MAX as usize / size_of::<f64>())
            .ok_or(Error::WrongValueCount)?;
        let mut policy = vec![0.; size];
        let mut rows = Vec::with_capacity(targets.len());
        for (dst, t) in policy.chunks_exact_mut(actions).zip(targets) {
            if t.policy.is_empty() {
                return Err(Error::NoActions);
            }
            t.write_policy(dst, |_, &a| Some(a)).map_err(|e| match e {
                root::Error::Dimensions => Error::IllegalAction,
                _ => Error::InvalidProbability,
            })?;
            rows.push(Some(Row::new(dst, t.value.ok_or(Error::NoActions)?)?));
        }
        Ok(Self {
            actions,
            probabilities: Cow::Owned(policy),
            eligible: None,
            rows,
            selection: Selection::Sample,
            costs: Cow::Borrowed(&[]),
        })
    }
}

impl<'a, U: Utility> FrozenPolicy<'a, U> {
    /// Borrow a row-major matrix of probabilities and store one baseline per row. This validates the policy once. No copy of the action matrix is needed.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched columns, non-finite payoffs, or a row that fails [`root::TrainingTargets::policy_mass`].
    pub fn from_columns(
        actions: usize,
        policy: &'a [f64],
        values: impl IntoIterator<Item = U>,
    ) -> Result<Self, Error> {
        Self::build(actions, policy, values.into_iter().map(Ok))
    }

    /// Borrow a policy matrix and decode one row of payoffs per state directly into the baseline storage. Each payoff uses [`U::PLAYERS`](Utility::PLAYERS) consecutive coordinates.
    ///
    /// # Errors
    ///
    /// As [`Self::from_columns`]. Each payoff must also satisfy [`root::read_payoff`].
    pub fn from_payoffs(actions: usize, policy: &'a [f64], payoffs: &[f64]) -> Result<Self, Error> {
        let width = usize::from(U::PLAYERS);
        if width == 0 || !payoffs.len().is_multiple_of(width) {
            return Err(Error::WrongValueCount);
        }
        Self::build(
            actions,
            policy,
            payoffs.chunks_exact(width).map(root::read_payoff),
        )
    }

    fn build(
        actions: usize,
        policy: &'a [f64],
        mut values: impl Iterator<Item = Result<U, root::Error>>,
    ) -> Result<Self, Error> {
        if actions == 0 || policy.is_empty() || !policy.len().is_multiple_of(actions) {
            return Err(Error::WrongValueCount);
        }
        let mut rows = Vec::with_capacity(policy.len() / actions);
        for row in policy.chunks_exact(actions) {
            root::decision_mass(row.iter().copied()).map_err(|_| Error::InvalidProbability)?;
            rows.push(Some(Row::new(
                row,
                values.next().ok_or(Error::WrongValueCount)??,
            )?));
        }
        if values.next().is_some() {
            return Err(Error::WrongValueCount);
        }
        Ok(Self {
            actions,
            probabilities: Cow::Borrowed(policy),
            eligible: None,
            rows,
            selection: Selection::Sample,
            costs: Cow::Borrowed(&[]),
        })
    }

    /// Attach a row-major mask with one entry per action slot. A recorded
    /// action must be eligible in its original row and legal in the supplied
    /// observation. Eligible actions can have zero target probability.
    ///
    /// Sampling and bootstrap queries still allow a wider observation menu.
    /// The mask leaves the distribution, baseline and charges unchanged.
    ///
    /// # Errors
    ///
    /// Rejects a mismatched length or a masked slot with positive mass.
    pub fn with_eligibility(mut self, eligible: impl Into<Cow<'a, [bool]>>) -> Result<Self, Error> {
        let eligible = eligible.into();
        if eligible.len() != self.probabilities.len() {
            return Err(Error::WrongValueCount);
        }
        if self
            .probabilities
            .iter()
            .zip(eligible.iter())
            .any(|(&p, &allowed)| p > 0. && !allowed)
        {
            return Err(Error::IllegalAction);
        }
        self.eligible = Some(eligible);
        Ok(self)
    }

    /// Retain one policy cost per decision for [`crate::rl::returns::reanalyze_vtrace`].
    /// The supplied state values must already include these charges. Feed
    /// the evaluator the raw rewards of the recorded transitions.
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths, charges on missing decisions and charges incompatible with `U`.
    pub fn with_costs(
        mut self,
        costs: impl Into<Cow<'a, [root::PolicyCost]>>,
    ) -> Result<Self, Error> {
        let costs = costs.into();
        if costs.len() != self.rows.len() {
            return Err(Error::WrongValueCount);
        }
        for (&cost, row) in costs.iter().zip(&self.rows) {
            if !cost.is_zero() {
                row.as_ref().ok_or(Error::NoActions)?;
                cost.term::<U>()?;
            }
        }
        self.costs = costs;
        Ok(self)
    }

    fn charge(&self, obs: &Observation) -> root::PolicyCost {
        self.costs.get(obs.state).copied().unwrap_or_default()
    }

    fn costs_for<E>(
        &self,
        queries: &[ActionQuery<'_, Observation, usize>],
        estimates: Vec<E>,
    ) -> crate::rl::PolicyBatch<E> {
        let mut batch = crate::rl::PolicyBatch::from(estimates);
        if !self.costs.is_empty() {
            batch.attach(queries.iter().map(|q| self.charge(q.observation)));
        }
        batch
    }

    /// Set the execution rule for both collection and recorded-action queries.
    /// This changes probabilities only. It keeps any charges supplied by
    /// [`Self::with_costs`], even when switching to the mode. Only use those
    /// charges when the same state penalty applies under the new policy.
    /// For a new KL objective, recompute both the baselines and charges.
    /// The original support and critic baselines stay fixed. Dense rows combine duplicate proposals before choosing the mode. Ties go to the lowest column, regardless of the order in the observation. For a baseline equal to the chosen branch Q, use [`FrozenActions::into_mode`] before discarding Q.
    #[must_use]
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    // Duplicate errors precede range and support errors, including for
    // repeated out-of-range actions. A strictly increasing list is distinct.
    fn check_columns(&self, obs: &Observation) -> Result<(), Error> {
        let actions = &obs.actions;
        if actions.is_empty() {
            return Err(Error::NoActions);
        }
        if actions.is_sorted_by(|a, b| a < b) {
            return Ok(());
        }
        if actions.len() <= super::SMALL_ACTIONS {
            return obs.check_actions();
        }
        let mut storage = crate::_slots::SlotStorage::for_actions(self.actions, actions.len());
        let mut marks = storage.marks();
        for &slot in actions {
            match marks.insert(slot) {
                Some(true) => continue,
                Some(false) => return Err(Error::DuplicateAction),
                None if crate::_slots::distinct_unsorted(actions.iter().copied()) => return Ok(()),
                None => return Err(Error::DuplicateAction),
            }
        }
        Ok(())
    }

    fn lookup(&self, obs: &Observation) -> Result<(&[f64], Row<U>), Error> {
        let row = self
            .rows
            .get(obs.state)
            .ok_or(Error::WrongValueCount)?
            .ok_or(Error::NoActions)?;
        let first = obs.state * self.actions;
        let pi = self
            .probabilities
            .get(first..first + self.actions)
            .ok_or(Error::WrongValueCount)?;
        self.check_columns(obs)?;
        let mut allowed = 0;
        for &slot in &obs.actions {
            allowed += usize::from(*pi.get(slot).ok_or(Error::IllegalAction)? > 0.);
        }
        if allowed != row.support.get() {
            // Dropping positive mass would also invalidate the supplied baseline.
            return Err(Error::IllegalAction);
        }
        Ok((pi, row))
    }

    fn probability(&self, pi: &[f64], row: Row<U>, action: usize) -> Option<f64> {
        Some(match self.selection {
            Selection::Sample => row.scale.probability(*pi.get(action)?),
            Selection::Mode => f64::from(action == row.scale.peak.0),
        })
    }

    fn estimate(
        &self,
        query: &ActionQuery<'_, Observation, usize>,
    ) -> Result<PolicyEstimate<U>, Error> {
        let (pi, row) = self.lookup(query.observation)?;
        let probability = if let Some(&a) = query.action {
            if !query.observation.actions.contains(&a)
                || self.eligible.as_ref().is_some_and(|mask| {
                    mask.get(query.observation.state * self.actions + a) != Some(&true)
                })
            {
                return Err(Error::IllegalAction);
            }
            self.probability(pi, row, a).ok_or(Error::IllegalAction)?
        } else {
            0.
        };
        Ok(PolicyEstimate {
            value: row.value,
            probability,
        })
    }

    fn draw(
        &self,
        pi: &[f64],
        row: Row<U>,
        rng: &mut Rng,
    ) -> Result<Decision<usize, PolicyEstimate<U>>, Error> {
        let (action, probability) = match self.selection {
            Selection::Sample => row
                .scale
                .draw(pi.iter().copied(), rng)
                .ok_or(Error::NoActions)?,
            Selection::Mode => (row.scale.peak.0, 1.),
        };
        Ok(Decision {
            action,
            info: PolicyEstimate {
                value: row.value,
                probability,
            },
        })
    }
}

impl<U: Utility> super::ActionProbability<Observation, usize, PolicyEstimate<U>>
    for FrozenPolicy<'_, U>
{
    fn action_probability(
        &self,
        observation: &Observation,
        decision: &Decision<usize, PolicyEstimate<U>>,
        action: &usize,
    ) -> Option<f64> {
        if *action == decision.action {
            return Some(decision.info.probability);
        }
        if !observation.actions.contains(action) {
            return Some(0.);
        }
        // Exploration can select a legal action outside the snapshot mask.
        // Its mass under the original behavior policy is known to be zero.
        let (pi, row) = self.lookup(observation).ok()?;
        self.probability(pi, row, *action)
    }
}

impl<U: Utility> Policy<Observation> for FrozenPolicy<'_, U> {
    type Action = usize;
    type Info = PolicyEstimate<U>;
    type Error = Error;

    fn act(
        &mut self,
        observation: &Observation,
        rng: &mut Rng,
    ) -> Result<Decision<usize, Self::Info>, Error> {
        self.act_with_cost(observation, rng)
            .map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        observation: &Observation,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        let (pi, row) = self.lookup(observation)?;
        self.draw(pi, row, rng)
            .map(|d| (d, self.charge(observation)))
    }
}

impl<U: Utility> BatchPolicy<Observation> for FrozenPolicy<'_, U> {
    type Action = usize;
    type Info = PolicyEstimate<U>;
    type Error = Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Observation>],
    ) -> Result<Vec<Decision<usize, Self::Info>>, Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Observation>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        let requests = inputs
            .iter_mut()
            .map(|input| {
                let (obs, rng) = input.parts();
                self.lookup(obs)
                    .map(|(pi, row)| (pi, row, rng, self.charge(obs)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        requests
            .into_iter()
            .map(|(pi, row, rng, cost)| self.draw(pi, row, rng).map(|d| (d, cost)))
            .collect()
    }
}

impl<U: Utility> PolicyEvaluator<Observation, usize, PolicyEstimate<U>> for FrozenPolicy<'_, U> {
    type Error = Error;

    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<Vec<PolicyEstimate<U>>, Error> {
        (&*self).evaluate_policy(queries)
    }

    fn evaluate_policy_costs(
        &mut self,
        queries: &[ActionQuery<'_, Observation, usize>],
    ) -> Result<crate::rl::PolicyBatch<PolicyEstimate<U>>, Error> {
        (&*self).evaluate_policy_costs(queries)
    }
}

#[cfg(test)]
mod tests;
