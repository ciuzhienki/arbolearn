//! Use the same decision rule on a value table, a neural predictor, or the first level of a search.

use super::{Error, QTable};
use crate::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Decision, Discrete,
    Policy, PolicyBatch,
};
use crate::rng::Rng;
use crate::root::{self, Rule, Selection, TrainingTargets};
use crate::utility::{Player, Utility};
use std::hash::Hash;

mod _batch;
use _batch::ScoredRoots;
mod _rule;
mod _targets;
pub use _rule::{ActionPrior, DecisionRule};
use _targets::{choose, choose_batch};
mod _double;
pub use _double::{DoubleError, DoublePolicy};
#[cfg(test)]
mod _tests;

/// One value per legal action in observation order. An action can carry a payoff for each player.
#[derive(Clone, Debug, PartialEq)]
pub struct Scores<A, U = f64> {
    pub player: Player,
    pub values: Vec<(A, U)>,
}

// A sweep can fail before the requested action is read. Distinguish the two
// stages even when a single model supplies both selection and evaluation.
enum ReadError<E> {
    Selector(root::Error),
    Critic(ValueError<E>),
}

impl<E> ReadError<E> {
    fn single(self) -> ValueError<E> {
        match self {
            Self::Selector(error) => ValueError::Target(error),
            Self::Critic(error) => error,
        }
    }
}

impl<A, U: Utility> Scores<A, U> {
    // A separate critic has already passed the batch's alignment and
    // finiteness checks. A single scorer can omit the second row entirely.
    fn payoffs<'a>(&self, critic: &'a Self) -> Option<&'a [(A, U)]> {
        (!std::ptr::eq(self, critic)).then_some(critic.values.as_slice())
    }

    pub(crate) fn sweep_with_cost<O>(
        &self,
        observation: &O,
        rule: &impl DecisionRule<O, A>,
        critic: &Self,
        weights: &mut Vec<f64>,
        policy: &mut [f64],
    ) -> Result<(U, root::PolicyCost), root::Error> {
        let branch = rule.branch_rule();
        let critic = self.payoffs(critic);
        if !branch.uses_priors() {
            return branch.write_sweep(self.player, &self.values, critic, None, policy);
        }
        root::with_policy_in(self.values.len(), weights, |priors| {
            for (w, (a, _)) in priors.iter_mut().zip(&self.values) {
                *w = rule.prior(observation, a);
            }
            branch.write_sweep(self.player, &self.values, critic, Some(priors), policy)
        })
    }

    // Replay needs just one probability from the whole sweep. The critic supplies Q even for an action with zero mass.
    fn estimate<E>(
        &self,
        action: Option<&A>,
        value: U,
        probability_at: impl FnOnce(usize) -> Option<f64>,
    ) -> Result<ActionEstimate<U>, ValueError<E>>
    where
        A: Eq,
    {
        let Some(action) = action else {
            return Ok(ActionEstimate::bootstrap(value));
        };
        let mut matches = self
            .values
            .iter()
            .enumerate()
            .filter(|(_, (a, _))| a == action);
        let (index, &(_, q)) = matches.next().ok_or(ValueError::MissingAction)?;
        if matches.next().is_some() {
            return Err(ValueError::RepeatedAction);
        }
        let probability =
            probability_at(index).ok_or(ValueError::Target(root::Error::Dimensions))?;
        Ok(ActionEstimate {
            value,
            q,
            probability,
        })
    }

    // A deterministic backup needs only the winning branch. Read the
    // complete payoff from the same slot, including on a selector tie.
    fn read_winner<E>(
        &self,
        critic: &Self,
        action: Option<&A>,
    ) -> Result<ActionEstimate<U>, ReadError<E>>
    where
        A: Eq,
    {
        let winner = self.winner().map_err(ReadError::Selector)?;
        let &(_, value) =
            critic
                .values
                .get(winner)
                .ok_or(ReadError::Critic(ValueError::Target(
                    root::Error::Dimensions,
                )))?;
        critic
            .estimate(action, value, |i| Some(f64::from(i == winner)))
            .map_err(ReadError::Critic)
    }

    #[cfg(any(feature = "search", test))]
    pub(crate) fn first_estimate<E>(
        &self,
        action: Option<&A>,
    ) -> Result<ActionEstimate<U>, ValueError<E>>
    where
        A: Eq,
    {
        self.read_winner(self, action).map_err(ReadError::single)
    }

    // As in a sampled tree, take the requested probability before releasing
    // the scratch row. Recorded Q always comes from the aligned critic.
    fn read_query<O, E>(
        &self,
        critic: &Self,
        query: &ActionQuery<'_, O, A>,
        rule: &impl DecisionRule<O, A>,
        scratch: &mut Vec<f64>,
    ) -> Result<(ActionEstimate<U>, root::PolicyCost), ReadError<E>>
    where
        A: Eq,
    {
        let branch = rule.branch_rule();
        if branch == root::BranchRule::Weighted(Rule::Argmax) {
            return self
                .read_winner(critic, query.action)
                .map(|v| (v, root::PolicyCost::default()));
        }
        branch
            .with_slot_policy(
                (self.player, &self.values, self.payoffs(critic)),
                scratch,
                |(_, q)| *q,
                |_| 1,
                self.values
                    .iter()
                    .map(|(a, _)| rule.prior(query.observation, a)),
                |policy, value, cost| {
                    // This actor draws the finished row even for epsilon-greedy.
                    critic
                        .estimate(query.action, value, |i| {
                            Selection::Sample.probability(policy.iter().copied(), i)
                        })
                        .map(|v| (v, cost))
                },
            )
            .map_err(ReadError::Selector)?
            .map_err(ReadError::Critic)
    }

    fn winner(&self) -> Result<usize, root::Error> {
        root::checked_argmax(self.player, self.values.iter().map(|(_, v)| *v)).map(|(i, _)| i)
    }

    /// Maximize the acting player's utility. Ties keep the first observed action.
    /// Returns `None` for an empty row, an invalid player or any non-finite coordinate.
    pub fn greedy(&self) -> Option<A>
    where
        A: Clone,
    {
        self.values.get(self.winner().ok()?).map(|(a, _)| a.clone())
    }
}

/// Predict a complete set of action scores for each input. Supply a fixed model during a batch. Each row should have distinct legal actions and finite scores. A closure with the same signature can implement this interface.
///
/// [`ValuePolicy`] uses the returned actions as its entire menu. A scorer backed by a planner can restrict that menu with root exclusions. Both scorers in [`DoublePolicy`] must agree on the menu and order. A [`super::PolicyWithCritic`] critic must cover every action in the original observation.
pub trait Scorer<O> {
    type Action;
    type Utility: Utility;
    type Error;

    /// Return exactly one row per observation, preserving order.
    fn scores(&mut self, observations: &[&O]) -> Result<Rows<Self, O>, Self::Error>;
}

impl<O, A, U: Utility, E, F> Scorer<O> for F
where
    F: FnMut(&[&O]) -> Result<Vec<Scores<A, U>>, E>,
{
    type Action = A;
    type Utility = U;
    type Error = E;
    fn scores(&mut self, observations: &[&O]) -> Result<Vec<Scores<A, U>>, E> {
        self(observations)
    }
}

impl<S: Eq + Hash, A: Clone + Eq + Hash> Scorer<Discrete<S, A>> for &QTable<S, A> {
    type Action = A;
    type Utility = f64;
    type Error = Error;
    fn scores(&mut self, observations: &[&Discrete<S, A>]) -> Result<Vec<Scores<A>>, Error> {
        observations
            .iter()
            .map(|obs| {
                obs.check_actions()?;
                Ok(Scores {
                    player: 0,
                    values: obs
                        .actions
                        .iter()
                        .cloned()
                        .zip(obs.actions.iter().map(self.lookup(&obs.state)))
                        .collect(),
                })
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueError<E> {
    Source(E),
    Count { expected: usize, received: usize },
    Target(root::Error),
    MissingAction,
    RepeatedAction,
}

impl<E: std::fmt::Debug> std::fmt::Display for ValueError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source(e) => write!(f, "score prediction failed ({e:?})"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} score rows, received {received}")
            }
            Self::Target(e) => e.fmt(f),
            Self::MissingAction => f.write_str("recorded action has no score"),
            Self::RepeatedAction => f.write_str("recorded action has several scores"),
        }
    }
}

impl<E: std::fmt::Debug> std::error::Error for ValueError<E> {}

/// Apply a root rule to all legal actions once. Scores can come from a table, a closure, a DQN snapshot, or `planning::OneStep`. Saved targets and off-policy estimates use the rule's distribution. By default the actor samples this distribution. For a deeper search use `planning::Planner::with_rule`.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, control::{QTable, ValuePolicy}};
/// use arbolearn::root::Rule;
/// use arbolearn::rng::Rng;
/// let mut table = QTable::default();
/// table.set("start", 'b', 4.)?;
/// let mut policy = ValuePolicy::new(&table, Rule::EpsilonGreedy(0.2));
/// let obs = Discrete::new("start", ['a', 'b']);
/// let decision = policy.act(&obs, &mut Rng::new(13))?;
/// assert_eq!(decision.info.policy, [('a', 0.1), ('b', 0.9)]);
/// assert_eq!(decision.info.value, Some(3.6));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ValuePolicy<S, R = Rule> {
    pub source: S,
    pub rule: R,
    /// How to play the distribution produced by the rule.
    pub selection: Selection,
}

type Rows<S, O> = Vec<Scores<<S as Scorer<O>>::Action, <S as Scorer<O>>::Utility>>;
type Roots<S, O> = ScoredRoots<<S as Scorer<O>>::Action, <S as Scorer<O>>::Utility>;
type Label<S, O> = TrainingTargets<<S as Scorer<O>>::Action, <S as Scorer<O>>::Utility>;
type Labels<S, O> = Vec<Label<S, O>>;
type Choice<A, U> = Decision<A, TrainingTargets<A, U>>;

pub(super) fn predict<S: Scorer<O>, O>(
    source: &mut S,
    observations: &[&O],
) -> Result<Rows<S, O>, ValueError<S::Error>> {
    if observations.is_empty() {
        return Ok(Vec::new());
    }
    let scores = source.scores(observations).map_err(ValueError::Source)?;
    if scores.len() != observations.len() {
        return Err(ValueError::Count {
            expected: observations.len(),
            received: scores.len(),
        });
    }
    Ok(scores)
}

impl<S, R> ValuePolicy<S, R> {
    /// Use a [`Rule`], [`root::PriorUpdate`] or [`ActionPrior`] on each decision row.
    pub fn new(source: S, rule: R) -> Self {
        Self {
            source,
            rule,
            selection: Selection::Sample,
        }
    }

    /// Select a behavior action without changing the teaching distribution or its expectation.
    /// Use [`Selection::Mode`] to play the first most probable action without a random draw.
    #[must_use]
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    pub(crate) fn predict<O>(
        &mut self,
        observations: &[&O],
    ) -> Result<Roots<S, O>, ValueError<S::Error>>
    where
        S: Scorer<O>,
        R: DecisionRule<O, S::Action>,
    {
        if !observations.is_empty() {
            self.rule
                .branch_rule()
                .check_for::<S::Utility>()
                .map_err(ValueError::Target)?;
        }
        predict(&mut self.source, observations).map(ScoredRoots::single)
    }

    /// Compute labels without choosing actions or consuming any behavior randomness.
    pub fn targets<O>(&mut self, observations: &[&O]) -> Result<Labels<S, O>, ValueError<S::Error>>
    where
        S: Scorer<O>,
        R: DecisionRule<O, S::Action>,
    {
        self.targets_with_costs(observations)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    /// As [`Self::targets`], retaining each decision's KL charge. Use
    /// these charges with the same baselines on a frozen policy or a
    /// [chance tree](crate::rl::mdp::Mdp::policy_model_with_costs).
    pub fn targets_with_costs<O>(
        &mut self,
        observations: &[&O],
    ) -> Result<crate::rl::PolicyBatch<Label<S, O>>, ValueError<S::Error>>
    where
        S: Scorer<O>,
        R: DecisionRule<O, S::Action>,
    {
        self.predict(observations)?
            .labels(observations, &self.rule)
            .map_err(ValueError::Target)
    }
}

impl<O, S: Scorer<O>, R> Policy<O> for ValuePolicy<S, R>
where
    S::Action: Clone,
    R: DecisionRule<O, S::Action>,
{
    type Action = S::Action;
    type Info = TrainingTargets<S::Action, S::Utility>;
    type Error = ValueError<S::Error>;
    fn act(
        &mut self,
        obs: &O,
        rng: &mut Rng,
    ) -> Result<Decision<Self::Action, Self::Info>, Self::Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &O,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        let labels = self.targets_with_costs(&[obs])?;
        choose(labels, self.rule.branch_rule(), self.selection, rng)
    }
}

impl<O, S: Scorer<O>, R> BatchPolicy<O> for ValuePolicy<S, R>
where
    S::Action: Clone,
    R: DecisionRule<O, S::Action>,
{
    type Action = S::Action;
    type Info = TrainingTargets<S::Action, S::Utility>;
    type Error = ValueError<S::Error>;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<Vec<Decision<Self::Action, Self::Info>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        let observations = inputs
            .iter()
            .map(BatchInput::observation)
            .collect::<Vec<_>>();
        let targets = self.targets_with_costs(&observations)?;
        choose_batch(targets, self.rule.branch_rule(), self.selection, inputs)
    }
}

impl<O, A: Eq, U: Utility, S: Scorer<O, Action = A, Utility = U>, R: DecisionRule<O, A>>
    ActionEvaluator<O, A, U> for ValuePolicy<S, R>
{
    type Error = ValueError<S::Error>;
    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<Vec<ActionEstimate<U>>, Self::Error> {
        self.evaluate_action_costs(queries)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, O, A>],
    ) -> Result<crate::rl::PolicyBatch<ActionEstimate<U>>, Self::Error> {
        let observations = queries.iter().map(|q| q.observation).collect::<Vec<_>>();
        self.predict(&observations)?
            .estimates(queries, &self.rule)
            .map_err(ReadError::single)
    }
}
