//! Execute a search recommendation or a stochastic policy with protected probabilities.

use super::{Allocation, BaselineModel};
use crate::rl::wrappers::{MapError, mapped_batch};
use crate::rl::{BatchInput, BatchPolicy, Decision, Policy, control::ActionProbability, mdp::View};
use crate::rng::Rng;
use crate::root::Selection;
use std::borrow::Cow;

/// A controller over the [reduced model](BaselineModel::model) acting on observations from the original environment. See [`BaselineModel::deploy`].
#[derive(Clone, Debug)]
pub struct BaselinePolicy<'a, P> {
    plan: &'a BaselineModel,
    pub policy: P,
}

/// Incompatible observations, controller errors, or malformed replies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeploymentError<E> {
    Observation { state: usize },
    Policy(E),
    Order,
    Count { expected: usize, received: usize },
    Choice { state: usize },
    Estimate { state: usize },
}

impl<E> From<MapError<usize, E>> for DeploymentError<E> {
    fn from(error: MapError<usize, E>) -> Self {
        match error {
            MapError::Observation { error: state, .. } => Self::Observation { state },
            MapError::Policy(e) => Self::Policy(e),
            MapError::Order => Self::Order,
            MapError::Count { expected, received } => Self::Count { expected, received },
        }
    }
}

impl<E: std::fmt::Debug> std::fmt::Display for DeploymentError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Observation { state } => {
                write!(f, "incompatible deployment mask at state {state}")
            }
            Self::Policy(e) => write!(f, "constrained policy failed ({e:?})"),
            Self::Order => f.write_str("constrained policy reordered the input lanes"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} choices, received {received}")
            }
            Self::Estimate { state } => write!(f, "invalid estimate at state {state}"),
            Self::Choice { state } => write!(f, "invalid constrained choice at state {state}"),
        }
    }
}

impl<E: std::fmt::Debug> std::error::Error for DeploymentError<E> {}

impl Allocation {
    pub(super) fn is_free(&self, view: &View, action: &usize) -> bool {
        self.free > 0. && view.actions.binary_search(action).is_ok()
    }

    // Collection and replay must normalize the exact same mixture.
    pub(super) fn probability(
        &self,
        view: &View,
        action: &usize,
        conditional: impl FnOnce() -> Option<f64>,
    ) -> Option<f64> {
        if let Ok(slot) = self.locked.binary_search(action) {
            return Selection::Sample.probability(self.mixture(), slot);
        }
        if !self.is_free(view, action) {
            return Some(0.);
        }
        let mass = Selection::Sample.probability(self.mixture(), self.locked.len())?;
        let inner = conditional()?;
        (0. ..=1.).contains(&inner).then_some(mass * inner)
    }

    // The final slot represents all free probability. Draw the slot independently of how the inner policy chose its action.
    #[allow(clippy::indexing_slicing)]
    fn mixture(&self) -> impl Iterator<Item = f64> + Clone + '_ {
        self.locked
            .iter()
            .map(|&a| self.baseline[a])
            .chain(std::iter::once(self.free))
    }
}

impl BaselineModel {
    /// Run a scalar or batched controller on the legal actions in [`Self::model`]. At each step, execute either a protected action or the controller's choice according to the original mass split.
    ///
    /// `decision.action` is the **executed** action. `decision.info` keeps the original controller decision, including any search targets. Priced calls retain the charge on the reduced decision, even when the executed action is protected, as in [`Self::evaluator`].
    ///
    /// The original observation must include all free choices and all protected actions with positive probability. It may omit any other actions, but cannot include actions outside the original environment's mask. The controller sees the canonical reduced mask, even for a fully fixed state. Its only choice in that state is a placeholder.
    ///
    /// Use [`Collector`](crate::rl::control::Collector) to record the physical action probability when the controller implements [`ActionProbability`]. Apply exploration inside the constraint. A separate uniform exploration step after deployment would change the protected probabilities.
    ///
    /// ```
    /// use arbolearn::rl::{Discrete, Policy, control::Collector, mdp::{Branch, Mdp}};
    /// use arbolearn::rng::Rng;
    /// let arm = |x| vec![Branch::new(1., 1, x)];
    /// let task = Mdp::new(0, vec![
    ///     vec![arm(0.), arm(1.), arm(5.)], vec![vec![]; 3],
    /// ])?;
    /// let plan = task.baseline_model(&[[0.5, 0.25, 0.25], [0.; 3]], 4,
    ///     |_, a| if a == 2 { 1 } else { 12 })?;
    /// let best = plan.model().value_iteration(1., 1e-9, 2)?;
    /// let mut actor = Collector::new(plan.deploy(best));
    /// let choice = actor.act(&Discrete::new(0, [0, 1, 2]), &mut Rng::new(3))?;
    /// assert_eq!(choice.info.targets.action, 1);
    /// let physical = [0., 0.75, 0.25];
    /// assert_eq!(choice.info.probability, physical[choice.action]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn deploy<P>(&self, policy: P) -> BaselinePolicy<'_, P> {
        BaselinePolicy { plan: self, policy }
    }

    pub(super) fn project(&self, observation: &View) -> Option<View> {
        let state = observation.state;
        let row = self.rows.get(state)?;
        let legal = self.model.legal(state)?;
        let mut supplied = Cow::Borrowed(observation.actions.as_slice());
        if !supplied.is_sorted() {
            supplied.to_mut().sort_unstable();
        }
        if legal.is_empty()
            || *supplied.last()? >= row.baseline.len()
            || supplied.windows(2).any(|xs| xs.first() == xs.last())
            || row
                .allowed
                .as_deref()
                .is_some_and(|mask| supplied.iter().any(|&a| mask.get(a) != Some(&true)))
            || legal
                .iter()
                .chain(&row.locked)
                .any(|a| supplied.binary_search(a).is_err())
        {
            return None;
        }
        Some(View::new(state, legal))
    }

    fn execute<I, E>(
        &self,
        view: &View,
        proposal: Decision<usize, I>,
        rng: &mut Rng,
    ) -> Result<Decision<usize, Decision<usize, I>>, DeploymentError<E>> {
        let state = view.state;
        let invalid = DeploymentError::Choice { state };
        if view.actions.binary_search(&proposal.action).is_err() {
            return Err(invalid);
        }
        let row = self
            .rows
            .get(state)
            .ok_or(DeploymentError::Observation { state })?;
        let mut action = proposal.action;
        if !row.locked.is_empty() {
            let (slot, _) = Selection::Sample.draw(row.mixture(), rng).ok_or(invalid)?;
            if let Some(&fixed) = row.locked.get(slot) {
                action = fixed;
            }
        }
        Ok(Decision {
            action,
            info: proposal,
        })
    }
}

impl<P, I> ActionProbability<View, usize, Decision<usize, I>> for BaselinePolicy<'_, P>
where
    P: ActionProbability<View, usize, I>,
{
    fn action_probability(
        &self,
        observation: &View,
        decision: &Decision<usize, Decision<usize, I>>,
        action: &usize,
    ) -> Option<f64> {
        let view = self.plan.project(observation)?;
        let row = self.plan.rows.get(view.state)?;
        row.probability(&view, action, || {
            self.policy
                .action_probability(&view, &decision.info, action)
        })
    }
}

impl<P: Policy<View, Action = usize>> Policy<View> for BaselinePolicy<'_, P> {
    type Action = usize;
    type Info = Decision<usize, P::Info>;
    type Error = DeploymentError<P::Error>;

    fn reset(&mut self) {
        self.policy.reset();
    }

    fn act(
        &mut self,
        observation: &View,
        rng: &mut Rng,
    ) -> Result<Decision<usize, Self::Info>, Self::Error> {
        self.act_with_cost(observation, rng)
            .map(|(choice, _)| choice)
    }

    fn act_with_cost(
        &mut self,
        observation: &View,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<usize, Self::Info>, Self::Error> {
        let view = self
            .plan
            .project(observation)
            .ok_or(DeploymentError::Observation {
                state: observation.state,
            })?;
        let mut trial = rng.clone();
        let (choice, cost) = self
            .policy
            .act_with_cost(&view, &mut trial)
            .map_err(DeploymentError::Policy)?;
        let decision = self.plan.execute(&view, choice, &mut trial)?;
        *rng = trial;
        Ok((decision, cost))
    }
}

impl<P: BatchPolicy<View, Action = usize>> BatchPolicy<View> for BaselinePolicy<'_, P> {
    type Action = usize;
    type Info = Decision<usize, P::Info>;
    type Error = DeploymentError<P::Error>;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View>],
    ) -> Result<Vec<Decision<usize, Self::Info>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<View>],
    ) -> Result<crate::rl::PricedDecisions<usize, Self::Info>, Self::Error> {
        mapped_batch(
            inputs,
            &mut self.policy,
            |obs| self.plan.project(obs).ok_or(obs.state),
            |reduced, choices| {
                let expected = reduced.len();
                choices.try_map(|i, proposal, _| {
                    let input = reduced.get_mut(i).ok_or(DeploymentError::Count {
                        expected,
                        received: i,
                    })?;
                    let (view, rng) = input.parts();
                    self.plan.execute(view, proposal, rng)
                })
            },
        )
    }
}
