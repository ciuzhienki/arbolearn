//! Sparse action values. Stored actions never define the legal set.

use super::{Behavior, DecisionRule, EpsilonGreedy, Error};
use crate::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Decision, Discrete,
    Policy, Transition, training::Learner,
};
use crate::rng::Rng;
use crate::root::{BranchRule, Rule};
use std::collections::HashMap;
use std::hash::Hash;

/// State-action values. Unseen pairs have the initial value, including unseen actions at a known state.
#[derive(Clone, Debug)]
pub struct QTable<S, A> {
    rows: HashMap<S, HashMap<A, f64>>,
    initial: f64,
}

/// Diagnostics for a temporal-difference update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Update {
    pub before: f64,
    pub target: f64,
    pub after: f64,
}

impl<S: Eq + Hash, A: Eq + Hash> PartialEq for QTable<S, A> {
    fn eq(&self, other: &Self) -> bool {
        self.initial == other.initial && self.rows == other.rows
    }
}

impl<S, A> Default for QTable<S, A> {
    fn default() -> Self {
        Self {
            rows: HashMap::new(),
            initial: 0.0,
        }
    }
}

impl<S: Eq + Hash, A: Eq + Hash> QTable<S, A> {
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite initialization.
    pub fn new(initial: f64) -> Result<Self, Error> {
        if !initial.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            initial,
            ..Self::default()
        })
    }

    pub(super) fn lookup(&self, state: &S) -> impl Fn(&A) -> f64 {
        let row = self.rows.get(state);
        let initial = self.initial;
        move |a| row.and_then(|r| r.get(a)).copied().unwrap_or(initial)
    }

    /// Initial estimate for unseen pairs. Persist it with [`Self::entries`] to reconstruct a table with [`Self::new`] and [`Self::set`].
    pub fn initial(&self) -> f64 {
        self.initial
    }

    /// Read a scalar estimate without inserting an entry.
    pub fn value(&self, state: &S, action: &A) -> f64 {
        self.lookup(state)(action)
    }

    /// Values in the order of the legal list.
    pub fn values(&self, obs: &Discrete<S, A>) -> Vec<f64> {
        obs.actions.iter().map(self.lookup(&obs.state)).collect()
    }

    /// Weight legal Q values as a one-level search with one visit per action.
    ///
    /// # Errors
    ///
    /// Returns [`crate::root::Error::NoDecision`] for an empty or repeated legal set. Also checks the rule.
    pub fn targets_with(
        &self,
        obs: &Discrete<S, A>,
        rule: impl DecisionRule<Discrete<S, A>, A>,
    ) -> Result<crate::root::TrainingTargets<A>, crate::root::Error>
    where
        A: Clone,
    {
        obs.check_actions()
            .map_err(|_| crate::root::Error::NoDecision)?;
        // Read each table entry once. A one-visit sweep needs no counted
        // branches, and action labels can stay borrowed until it succeeds.
        with_values(&obs.actions, self.lookup(&obs.state), |scores| {
            obs.with_policy(&rule, rule.branch_rule(), scores, None, |v, _, p| {
                Ok(crate::root::TrainingTargets {
                    policy: obs.actions.iter().cloned().zip(p.iter().copied()).collect(),
                    value: Some(v),
                })
            })
        })
    }

    /// The best legal estimate without allocating an action-value vector. Returns `None` when no action is available.
    pub fn greedy_value(&self, obs: &Discrete<S, A>) -> Option<f64> {
        winner(&obs.actions, self.lookup(&obs.state)).map(|(_, value)| value)
    }

    /// Expected value under a specified behavior policy, including ties.
    /// A leaf evaluated under random play can use [`EpsilonGreedy::UNIFORM`].
    ///
    /// # Errors
    ///
    /// Rejects an empty or repeated legal set.
    pub fn expected_value(
        &self,
        obs: &Discrete<S, A>,
        policy: impl DecisionRule<Discrete<S, A>, A>,
    ) -> Result<f64, Error> {
        self.expected_with(obs, &policy, None, |_| None)
    }

    fn expected_with(
        &self,
        obs: &Discrete<S, A>,
        policy: &impl DecisionRule<Discrete<S, A>, A>,
        critic: Option<&Self>,
        pending: impl Fn(&A) -> Option<f64>,
    ) -> Result<f64, Error> {
        obs.check_actions()?;
        let branch = policy.branch_rule();
        let read = |scores: &[f64], payoffs: Option<&[f64]>| match branch {
            BranchRule::Weighted(r) => match payoffs {
                Some(q) => r.expected_with(scores, q),
                None => r.expected(scores),
            },
            BranchRule::Prior(_) => {
                obs.with_policy(policy, branch, scores, payoffs, |v, _, _| Ok(v))
            }
        };
        if let Some(other) = critic
            && !branch.uses_scores()
        {
            // Fixed distributions need only the payoff row.
            return Ok(with_values(&obs.actions, other.lookup(&obs.state), |q| {
                read(q, None)
            })?);
        }
        let lookup = self.lookup(&obs.state);
        let score = |a: &A| pending(a).unwrap_or_else(|| lookup(a));
        // Table writes and staged updates are finite. A second table needs just one lookup for Argmax. Other greedy rules average tied payoffs.
        if let BranchRule::Weighted(r) = branch
            && r.is_greedy()
            && (critic.is_none() || r == Rule::Argmax)
        {
            let (action, value) = winner(&obs.actions, score).ok_or(Error::NoActions)?;
            return Ok(critic.map_or(value, |other| other.value(&obs.state, action)));
        }
        Ok(with_values(&obs.actions, score, |scores| match critic {
            Some(other) => with_values(&obs.actions, other.lookup(&obs.state), |q| {
                read(scores, Some(q))
            }),
            None => read(scores, None),
        })?)
    }

    /// Read all inputs to Tree Backup or Retrace from this snapshot under the target policy. Use the recorded behavior probability separately for Retrace.
    ///
    /// # Errors
    ///
    /// Rejects a missing action, an empty list, or repeated actions.
    pub fn action_estimate(
        &self,
        obs: &Discrete<S, A>,
        action: &A,
        policy: impl DecisionRule<Discrete<S, A>, A>,
    ) -> Result<crate::rl::ActionEstimate, Error> {
        with_values(&obs.actions, self.lookup(&obs.state), |scores| {
            obs.estimate_with(scores, Some(action), policy)
        })
    }

    /// Iterate over learned pairs, excluding unseen pairs. The iteration order is unspecified.
    pub fn entries(&self) -> impl Iterator<Item = (&S, &A, f64)> {
        self.rows
            .iter()
            .flat_map(|(s, row)| row.iter().map(move |(a, q)| (s, a, *q)))
    }

    /// Insert a known estimate, for example when restoring a saved table.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for a non-finite value.
    pub fn set(&mut self, state: S, action: A, value: f64) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        self.rows.entry(state).or_default().insert(action, value);
        Ok(())
    }

    /// Borrow the table for one collection step or a whole evaluation run.
    pub fn policy<R: DecisionRule<Discrete<S, A>, A>>(
        &self,
        behavior: R,
    ) -> TablePolicy<'_, S, A, R>
    where
        A: Clone,
    {
        TablePolicy {
            table: self,
            behavior,
        }
    }
}

fn winner<A>(actions: &[A], score: impl Fn(&A) -> f64) -> Option<(&A, f64)> {
    let (index, value) = crate::root::first_max(actions.iter().map(score))?;
    Some((actions.get(index)?, value))
}

// Avoid a temporary heap allocation for common action sets. Larger sets still use the same numerical routines.
fn with_values<A, T>(
    actions: &[A],
    lookup: impl Fn(&A) -> f64,
    consume: impl FnOnce(&[f64]) -> T,
) -> T {
    with_values_in(actions, lookup, &mut Vec::new(), consume)
}

// Reuse only the allocation across batch rows. The state, action order and
// staged estimates can change on every call, even with an identical width.
fn with_values_in<A, T>(
    actions: &[A],
    lookup: impl Fn(&A) -> f64,
    overflow: &mut Vec<f64>,
    consume: impl FnOnce(&[f64]) -> T,
) -> T {
    let mut local = [0.0; super::SMALL_ACTIONS];
    if let Some(slice) = local.get_mut(..actions.len()) {
        for (v, action) in slice.iter_mut().zip(actions) {
            *v = lookup(action);
        }
        consume(slice)
    } else {
        overflow.clear();
        overflow.extend(actions.iter().map(lookup));
        consume(overflow)
    }
}

/// Choose an action from a borrowed value table. Batch and scalar decisions use identical tie breaking.
pub struct TablePolicy<'a, S, A, R = Rule> {
    table: &'a QTable<S, A>,
    behavior: R,
}

impl<S: Eq + Hash, A: Eq + Hash, R: DecisionRule<Discrete<S, A>, A>>
    super::ActionProbability<Discrete<S, A>, A, Behavior> for TablePolicy<'_, S, A, R>
{
    fn action_probability(
        &self,
        observation: &Discrete<S, A>,
        decision: &Decision<A, Behavior>,
        action: &A,
    ) -> Option<f64> {
        if *action == decision.action {
            return Some(decision.info.probability);
        }
        // A collector can replace the draw. The borrowed table is the same snapshot that made the decision.
        match self
            .table
            .action_estimate(observation, action, &self.behavior)
        {
            Ok(estimate) => Some(estimate.probability),
            Err(Error::IllegalAction) => Some(0.),
            Err(_) => None,
        }
    }
}

impl<S: Eq + Hash, A: Eq + Hash, R: DecisionRule<Discrete<S, A>, A>>
    ActionEvaluator<Discrete<S, A>, A> for TablePolicy<'_, S, A, R>
{
    type Error = Error;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<Vec<ActionEstimate>, Error> {
        self.evaluate_action_costs(queries)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<crate::rl::PolicyBatch<ActionEstimate>, Error> {
        let mut scratch = Vec::new();
        queries
            .iter()
            .map(|input| {
                let obs = input.observation;
                let lookup = self.table.lookup(&obs.state);
                with_values_in(&obs.actions, lookup, &mut scratch, |scores| {
                    obs.estimate_and_cost(scores, input.action, &self.behavior)
                })
            })
            .collect()
    }
}

impl<S: Eq + Hash, A: Eq + Hash + Clone, R: DecisionRule<Discrete<S, A>, A>>
    TablePolicy<'_, S, A, R>
{
    fn choose_in(
        &self,
        obs: &Discrete<S, A>,
        rng: &mut Rng,
        scratch: &mut Vec<f64>,
    ) -> Result<crate::rl::PricedDecision<A, Behavior>, Error> {
        let lookup = self.table.lookup(&obs.state);
        with_values_in(&obs.actions, lookup, scratch, |values| {
            obs.choose_with_cost(values, &self.behavior, rng)
        })
    }
}

impl<S: Eq + Hash, A: Eq + Hash + Clone, R: DecisionRule<Discrete<S, A>, A>> Policy<Discrete<S, A>>
    for TablePolicy<'_, S, A, R>
{
    type Action = A;
    type Info = Behavior;
    type Error = Error;
    fn act(&mut self, obs: &Discrete<S, A>, rng: &mut Rng) -> Result<Decision<A, Behavior>, Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        self.choose_in(obs, rng, &mut Vec::new())
    }
}

impl<S: Eq + Hash, A: Eq + Hash + Clone, R: DecisionRule<Discrete<S, A>, A>>
    BatchPolicy<Discrete<S, A>> for TablePolicy<'_, S, A, R>
{
    type Action = A;
    type Info = Behavior;
    type Error = Error;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<Vec<Decision<A, Behavior>>, Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        let mut scratch = Vec::new();
        inputs
            .iter_mut()
            .map(|row| {
                let (obs, rng) = row.parts();
                self.choose_in(obs, rng, &mut scratch)
            })
            .collect()
    }
}

mod _learner;
pub use _learner::TableLearner;

#[cfg(test)]
mod _tests;
