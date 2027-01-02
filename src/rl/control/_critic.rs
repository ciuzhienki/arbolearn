//! Evaluate a policy after selection. The critic may have estimates for legal actions that the search never visited.

use super::{
    _values::predict, ActionProbability, Decision, Discrete, Error, Scorer, Scores, ValueError,
};
use crate::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Policy, PolicyBatch,
};
use crate::rng::Rng;
use crate::root::{self, PolicyCost, Selection, TrainingTargets};
use crate::utility::Utility;
use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
};

impl<A: Eq + Hash, U: Utility> Scores<A, U> {
    /// Value a policy by action identity. Each critic score must be unique and finite. Target slots can arrive in any order, repeat an action, or omit actions. A recorded action always needs a critic score even if its probability is zero. Pass `None` for a bootstrap.
    ///
    /// ```
    /// use arbolearn::rl::control::Scores;
    /// use arbolearn::root::TrainingTargets;
    /// let q = Scores {player: 0, values: vec![(0, -4.), (1, 3.), (2, 12.)]};
    /// let plan = TrainingTargets { policy: vec![(2, 0.25), (0, 0.25), (2, 0.5)], value: Some(0.) };
    /// let e = q.evaluate_policy(&plan, Some(&1))?;
    /// assert_eq!((e.value, e.q, e.probability), (8., 3., 0.));
    /// # Ok::<(),arbolearn::rl::control::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects invalid scores, malformed target probabilities, missing predictions for actions with positive probability, and missing recorded actions.
    pub fn evaluate_policy<V>(
        &self,
        targets: &TrainingTargets<A, V>,
        action: Option<&A>,
    ) -> Result<ActionEstimate<U>, Error> {
        self.evaluate_policy_with_cost(targets, action, PolicyCost::default())
    }

    /// Evaluate a policy at new branch values and retain its original root
    /// cost. The target's old value is ignored. Only the new state value
    /// includes the cost. The recorded action Q is the critic's estimate.
    ///
    /// # Errors
    ///
    /// As for [`Self::evaluate_policy`]. Rejects a charge for a different
    /// player, an incompatible objective or a non-finite result.
    pub fn evaluate_policy_with_cost<V>(
        &self,
        targets: &TrainingTargets<A, V>,
        action: Option<&A>,
        cost: PolicyCost,
    ) -> Result<ActionEstimate<U>, Error> {
        if self.player >= U::PLAYERS
            || cost
                .actor()
                .is_some_and(|actor| actor != usize::from(self.player))
        {
            return Err(Error::InvalidPlayer);
        }
        let mut index = (self.values.len() > super::SMALL_ACTIONS)
            .then(|| HashMap::with_capacity(self.values.len()));
        for (i, (a, q)) in self.values.iter().enumerate() {
            if !root::finite(*q) {
                return Err(Error::NonFinite);
            }
            let duplicate = if let Some(index) = &mut index {
                index.insert(a, *q).is_some()
            } else {
                self.values.iter().take(i).any(|(b, _)| b == a)
            };
            if duplicate {
                return Err(Error::DuplicateAction);
            }
        }
        let lookup = |a: &A| {
            if let Some(index) = &index {
                index.get(a).copied()
            } else {
                self.values.iter().find(|(b, _)| b == a).map(|(_, v)| *v)
            }
            .ok_or(Error::MissingValue)
        };
        let value = targets.try_evaluate(lookup).map_err(|error| match error {
            Error::NoActions => Error::InvalidProbability,
            other => other,
        })?;
        let value = cost.apply(value)?;
        let Some(action) = action else {
            return Ok(ActionEstimate::bootstrap(value));
        };
        let q = lookup(action)?;
        let probability = targets
            .probability_of(Selection::Sample, |a| a == action)
            .ok_or(Error::InvalidProbability)?;
        Ok(ActionEstimate {
            value,
            q,
            probability,
        })
    }
}

/// Failure while attaching a separate critic to a selected policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CriticError<P, C> {
    Policy(P),
    Order,
    Critic(ValueError<C>),
    Count { expected: usize, received: usize },
    Invalid { row: usize, error: Error },
}

impl<P: std::fmt::Debug, C: std::fmt::Debug> std::fmt::Display for CriticError<P, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Order => f.write_str("batch policy reordered the input lanes"),
            Self::Policy(e) => write!(f, "policy failed ({e:?})"),
            Self::Critic(e) => write!(f, "critic failed ({e})"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} decisions, received {received}")
            }
            Self::Invalid { row, error } => write!(f, "invalid decision at row {row} ({error})"),
        }
    }
}
impl<P: std::fmt::Debug, C: std::fmt::Debug> std::error::Error for CriticError<P, C> {}

/// Keep the original action and policy slots. Replace only the expected value using an independent scorer, once per batch. The critic must supply one score per legal action in the same player coordinates. Any order is valid. Observation order avoids a separate set comparison.
///
/// A regularized actor reports its root charge through [`Policy::act_with_cost`]
/// and [`BatchPolicy::act_batch_with_costs`]. Replacing the critic preserves
/// this charge exactly once, including during replay. Actions are still
/// selected by the original actor.
///
/// An actor may return [`TrainingTargets`] directly or a report convertible to those targets with [`TryInto`]. Conversion errors must convert to [`Error`]. The wrapper returns the targets and drops the other report fields. Collection requires [`ActionProbability`] on the converted targets.
///
/// A failed decision restores input random streams. As for [`BatchPolicy`], the actor owns recovery of its internal state.
///
/// For recorded transitions, [`ActionEvaluator`] reruns the actor on the query seeds and looks up the observed action in the critic. It uses the target probabilities, including for an actor that executes a deterministic recommendation. For collection [`super::Collector`] still reads the original execution probabilities.
///
/// ```
/// use arbolearn::rl::{Discrete,Policy,control::{PolicyWithCritic,QTable,ValuePolicy}};
/// use arbolearn::{rng::Rng,root::Rule};
/// let mut online=QTable::default();
/// let mut frozen=QTable::default();
/// online.set(0,1,10.)?;
/// frozen.set(0,1,-4.)?;
/// let mut p=PolicyWithCritic::new(ValuePolicy::new(&online,Rule::Argmax), &frozen);
/// let d=p.act(&Discrete::new(0,[1,3]),&mut Rng::new(12))?;
/// assert_eq!((d.action,d.info.value),(1,Some(-4.)));
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PolicyWithCritic<P, C> {
    pub policy: P,
    pub critic: C,
}

impl<P, C> PolicyWithCritic<P, C> {
    pub fn new(policy: P, critic: C) -> Self {
        Self { policy, critic }
    }
}

type Choice<A, U> = Decision<A, TrainingTargets<A, U>>;

fn convert<A, U>(
    choice: Decision<A, impl TryInto<TrainingTargets<A, U>, Error: Into<Error>>>,
) -> Result<Choice<A, U>, Error> {
    Ok(Decision {
        action: choice.action,
        info: choice.info.try_into().map_err(Into::into)?,
    })
}

fn read<S, A: Eq + Hash, U: Utility>(
    obs: &Discrete<S, A>,
    choice: &Choice<A, U>,
    critic: &Scores<A, U>,
    action: Option<&A>,
    cost: PolicyCost,
) -> Result<ActionEstimate<U>, Error> {
    if obs.actions.len() != critic.values.len() {
        return Err(Error::WrongValueCount);
    }
    if !obs.actions.iter().eq(critic.values.iter().map(|(a, _)| a)) {
        obs.check_actions()?;
        let mut actions = HashSet::with_capacity(critic.values.len());
        if critic.values.iter().any(|(a, _)| !actions.insert(a)) {
            return Err(Error::DuplicateAction);
        }
        if obs.actions.iter().any(|a| !actions.contains(a)) {
            return Err(Error::IllegalAction);
        }
    }
    if !obs.actions.contains(&choice.action) {
        return Err(Error::IllegalAction);
    }
    critic.evaluate_policy_with_cost(&choice.info, action, cost)
}

impl<S, A: Eq + Hash, U: Utility, P, C> Policy<Discrete<S, A>> for PolicyWithCritic<P, C>
where
    P: Policy<Discrete<S, A>, Action = A, Info: TryInto<TrainingTargets<A, U>, Error: Into<Error>>>,
    C: Scorer<Discrete<S, A>, Action = A, Utility = U>,
{
    type Action = A;
    type Info = TrainingTargets<A, U>;
    type Error = CriticError<P::Error, C::Error>;

    fn reset(&mut self) {
        self.policy.reset()
    }

    fn act(&mut self, obs: &Discrete<S, A>, rng: &mut Rng) -> Result<Choice<A, U>, Self::Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        super::_streams::scalar(rng, |stream| {
            let (decision, cost) = self
                .policy
                .act_with_cost(obs, stream)
                .map_err(CriticError::Policy)?;
            let mut decision =
                convert(decision).map_err(|error| CriticError::Invalid { row: 0, error })?;
            let rows = predict(&mut self.critic, &[obs]).map_err(CriticError::Critic)?;
            let critic = rows.first().ok_or(CriticError::Critic(ValueError::Count {
                expected: 1,
                received: 0,
            }))?;
            let estimate = read(obs, &decision, critic, None, cost)
                .map_err(|error| CriticError::Invalid { row: 0, error })?;
            decision.info.value = Some(estimate.value);
            Ok((decision, cost))
        })
    }
}

// Collection and replay run the same two batched calls. Only the last step differs.
fn paired<S, A: Eq + Hash, U: Utility, P, C, T>(
    actor: &mut PolicyWithCritic<P, C>,
    inputs: &mut [BatchInput<Discrete<S, A>>],
    order: impl Iterator<Item = usize>,
    mut finish: impl FnMut(
        usize,
        &Discrete<S, A>,
        Choice<A, U>,
        &Scores<A, U>,
        PolicyCost,
    ) -> Result<T, Error>,
) -> Result<PolicyBatch<T>, CriticError<P::Error, C::Error>>
where
    P: BatchPolicy<
            Discrete<S, A>,
            Action = A,
            Info: TryInto<TrainingTargets<A, U>, Error: Into<Error>>,
        >,
    C: Scorer<Discrete<S, A>, Action = A, Utility = U>,
{
    if inputs.is_empty() {
        return Ok(Vec::new().into());
    }
    let result = actor.policy.act_batch_with_costs(inputs);
    if !inputs.iter().map(BatchInput::lane).eq(order) {
        return Err(CriticError::Order);
    }
    let choices = result.map_err(CriticError::Policy)?;
    if choices.len() != inputs.len() {
        return Err(CriticError::Count {
            expected: inputs.len(),
            received: choices.len(),
        });
    }
    let choices = choices.try_map(|row, choice, _| {
        convert(choice).map_err(|error| CriticError::Invalid { row, error })
    })?;
    let observations: Vec<_> = inputs.iter().map(BatchInput::observation).collect();
    let scores = predict(&mut actor.critic, &observations).map_err(CriticError::Critic)?;
    let mut rows = observations.into_iter().zip(&scores);
    choices.try_map(|row, decision, cost| {
        let (obs, q) = rows.next().ok_or(CriticError::Count {
            expected: inputs.len(),
            received: scores.len(),
        })?;
        finish(row, obs, decision, q, cost).map_err(|error| CriticError::Invalid { row, error })
    })
}

impl<S, A: Eq + Hash, U: Utility, P, C> BatchPolicy<Discrete<S, A>> for PolicyWithCritic<P, C>
where
    P: BatchPolicy<
            Discrete<S, A>,
            Action = A,
            Info: TryInto<TrainingTargets<A, U>, Error: Into<Error>>,
        >,
    C: Scorer<Discrete<S, A>, Action = A, Utility = U>,
{
    type Action = A;
    type Info = TrainingTargets<A, U>;
    type Error = CriticError<P::Error, C::Error>;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<Vec<Choice<A, U>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        super::_streams::batch(inputs, |inputs, saved| {
            paired(
                self,
                inputs,
                saved.order(),
                |_, obs, mut decision, q, cost| {
                    decision.info.value = Some(read(obs, &decision, q, None, cost)?.value);
                    Ok(decision)
                },
            )
        })
    }
}

impl<S: Clone, A: Clone + Eq + Hash, U: Utility, P, C> ActionEvaluator<Discrete<S, A>, A, U>
    for PolicyWithCritic<P, C>
where
    P: BatchPolicy<
            Discrete<S, A>,
            Action = A,
            Info: TryInto<TrainingTargets<A, U>, Error: Into<Error>>,
        >,
    C: Scorer<Discrete<S, A>, Action = A, Utility = U>,
{
    type Error = CriticError<P::Error, C::Error>;
    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<Vec<ActionEstimate<U>>, Self::Error> {
        self.evaluate_action_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<PolicyBatch<ActionEstimate<U>>, Self::Error> {
        for (row, query) in queries.iter().enumerate() {
            if query
                .action
                .is_some_and(|a| !query.observation.actions.contains(a))
            {
                return Err(CriticError::Invalid {
                    row,
                    error: Error::IllegalAction,
                });
            }
        }
        let mut inputs =
            BatchInput::for_reanalysis(queries.iter().map(|q| (q.seed, q.observation)));
        paired(
            self,
            &mut inputs,
            0..queries.len(),
            |row, obs, decision, q, cost| {
                read(
                    obs,
                    &decision,
                    q,
                    queries.get(row).and_then(|query| query.action),
                    cost,
                )
            },
        )
    }
}

impl<O, A, I, P: ActionProbability<O, A, I>, C> ActionProbability<O, A, I>
    for PolicyWithCritic<P, C>
{
    fn action_probability(
        &self,
        observation: &O,
        decision: &Decision<A, I>,
        action: &A,
    ) -> Option<f64> {
        self.policy
            .action_probability(observation, decision, action)
    }

    fn action_probabilities(
        &self,
        observation: &O,
        decision: &Decision<A, I>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + Hash,
    {
        self.policy
            .action_probabilities(observation, decision, actions)
    }
}

#[cfg(test)]
mod _tests;
