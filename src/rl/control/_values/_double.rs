//! Select branches and estimate their payoffs from two frozen sets of scores.

use super::{
    ActionEstimate, ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Decision, Label, Labels,
    Policy, PolicyBatch, ReadError, Rng, Roots, Rule, Scorer, Selection, TrainingTargets, Utility,
    ValueError, ValuePolicy, choose, choose_batch, predict,
};
use crate::rl::control::{ActionProbability, DecisionRule};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoubleError<S, C> {
    Selector(ValueError<S>),
    Critic(ValueError<C>),
    /// The acting player, action count, or action order differs between sources.
    Misaligned {
        row: usize,
    },
}

impl<S: std::fmt::Debug, C: std::fmt::Debug> std::fmt::Display for DoubleError<S, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Selector(e) => write!(f, "selector failed ({e})"),
            Self::Critic(e) => write!(f, "critic failed ({e})"),
            Self::Misaligned { row } => write!(
                f,
                "selector and critic disagree on actions or player at row {row}"
            ),
        }
    }
}

impl<S: std::fmt::Debug, C: std::fmt::Debug> std::error::Error for DoubleError<S, C> {}

/// A frozen pair of [`Scorer`]s. Select with `selector.rule`, evaluate with `critic`. Each source runs once per nonempty batch. Use `selector` directly to sample behavior without running the critic.
///
/// With a prior update, the selector determines the probabilities
/// and any KL penalty. Only the expected payoffs use the critic.
///
/// Recorded actions retain their own critic Q, even if their probability is zero. Greedy ties share probability. A cutoff bootstraps from the same weighted expectation. The selector chooses the behavior action. The critic changes only its label's expected value. With search enabled the pair can also supply the prior and value inside a live tree.
#[derive(Clone, Copy, Debug)]
pub struct DoublePolicy<S, C, R = Rule> {
    pub selector: ValuePolicy<S, R>,
    pub critic: C,
}

impl<S, R> ValuePolicy<S, R> {
    /// Hold the policy fixed and evaluate its legal actions with a second scorer. Both scorers must preserve the player and action order.
    ///
    /// ```
    /// use arbolearn::{rl::{Discrete,control::{QTable, ValuePolicy}}, root::Rule};
    /// let mut online = QTable::default();
    /// let mut target = QTable::default();
    /// online.set(1, 'a', 10.)?;
    /// target.set(1, 'a', 5.)?;
    /// target.set(1, 'b', 6.)?;
    /// let mut double = ValuePolicy::new(&online, Rule::GREEDY).with_critic(&target);
    /// let obs = Discrete::new(1, ['b', 'a']);
    /// let rows = double.targets(&[&obs])?;
    /// assert_eq!(rows[0].policy, [('b', 0.), ('a', 1.)]);
    /// assert_eq!(rows[0].value, Some(5.));
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_critic<C>(self, critic: C) -> DoublePolicy<S, C, R> {
        DoublePolicy {
            selector: self,
            critic,
        }
    }
}

type Failure<S, C, O> = DoubleError<<S as Scorer<O>>::Error, <C as Scorer<O>>::Error>;

impl<S, C, R> DoublePolicy<S, C, R> {
    /// Choose how to play the selector's distribution. Its policy and critic expectation remain fixed.
    #[must_use]
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selector.selection = selection;
        self
    }

    pub(crate) fn predict<O>(
        &mut self,
        observations: &[&O],
    ) -> Result<Roots<S, O>, Failure<S, C, O>>
    where
        S: Scorer<O>,
        S::Action: Eq,
        C: Scorer<O, Action = S::Action, Utility = S::Utility>,
        R: DecisionRule<O, S::Action>,
    {
        let selected = self
            .selector
            .predict(observations)
            .map_err(DoubleError::Selector)?;
        let critics = predict(&mut self.critic, observations).map_err(DoubleError::Critic)?;
        selected.with_critic(critics)
    }

    /// Produce independent labels without sampling a behavior action.
    ///
    /// # Errors
    ///
    /// Both sources must supply the same decisions, with one finite value per legal action in the same order. The selector's rule must be valid for each row.
    pub fn targets<O>(&mut self, observations: &[&O]) -> Result<Labels<S, O>, Failure<S, C, O>>
    where
        S: Scorer<O>,
        S::Action: Eq,
        C: Scorer<O, Action = S::Action, Utility = S::Utility>,
        R: DecisionRule<O, S::Action>,
    {
        self.targets_with_costs(observations)
            .map(PolicyBatch::into_estimates)
    }

    /// Keep the selector's cost alongside each critic label.
    ///
    /// # Errors
    ///
    /// As for [`Self::targets`].
    pub fn targets_with_costs<O>(
        &mut self,
        observations: &[&O],
    ) -> Result<PolicyBatch<Label<S, O>>, Failure<S, C, O>>
    where
        S: Scorer<O>,
        S::Action: Eq,
        C: Scorer<O, Action = S::Action, Utility = S::Utility>,
        R: DecisionRule<O, S::Action>,
    {
        self.predict(observations)?
            .labels(observations, &self.selector.rule)
            .map_err(|e| DoubleError::Selector(ValueError::Target(e)))
    }
}

impl<S, C, O, R> Policy<O> for DoublePolicy<S, C, R>
where
    S: Scorer<O>,
    S::Action: Clone + Eq,
    R: DecisionRule<O, S::Action>,
    C: Scorer<O, Action = S::Action, Utility = S::Utility>,
{
    type Action = S::Action;
    type Info = TrainingTargets<S::Action, S::Utility>;
    type Error = Failure<S, C, O>;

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
        choose(
            labels,
            self.selector.rule.branch_rule(),
            self.selector.selection,
            rng,
        )
        .map_err(DoubleError::Selector)
    }
}

impl<S, C, O, R> BatchPolicy<O> for DoublePolicy<S, C, R>
where
    S: Scorer<O>,
    S::Action: Clone + Eq,
    R: DecisionRule<O, S::Action>,
    C: Scorer<O, Action = S::Action, Utility = S::Utility>,
{
    type Action = S::Action;
    type Info = TrainingTargets<S::Action, S::Utility>;
    type Error = Failure<S, C, O>;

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
        choose_batch(
            targets,
            self.selector.rule.branch_rule(),
            self.selector.selection,
            inputs,
        )
        .map_err(DoubleError::Selector)
    }
}

impl<S, C, O, A: PartialEq, U, R> ActionProbability<O, A, TrainingTargets<A, U>>
    for DoublePolicy<S, C, R>
{
    fn action_probability(
        &self,
        observation: &O,
        decision: &Decision<A, TrainingTargets<A, U>>,
        action: &A,
    ) -> Option<f64> {
        self.selector
            .action_probability(observation, decision, action)
    }

    fn action_probabilities(
        &self,
        observation: &O,
        decision: &Decision<A, TrainingTargets<A, U>>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + std::hash::Hash,
    {
        self.selector
            .action_probabilities(observation, decision, actions)
    }
}

impl<
    O,
    A: Eq,
    U: Utility,
    S: Scorer<O, Action = A, Utility = U>,
    C: Scorer<O, Action = A, Utility = U>,
    R: DecisionRule<O, A>,
> ActionEvaluator<O, A, U> for DoublePolicy<S, C, R>
{
    type Error = DoubleError<S::Error, C::Error>;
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
            .estimates(queries, &self.selector.rule)
            .map_err(|error| match error {
                ReadError::Selector(e) => DoubleError::Selector(ValueError::Target(e)),
                ReadError::Critic(e) => DoubleError::Critic(e),
            })
    }
}
