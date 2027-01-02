//! Keep the probability of the executed action alongside the original training label.

use super::{Decision, Discrete, EpsilonGreedy, Error, ValuePolicy};
use crate::rl::{BatchInput, BatchPolicy, Policy};
use crate::rng::Rng;
use crate::root::TrainingTargets;
use std::hash::Hash;

/// Probability of an action under the behavior policy, conditional on this realized decision context. Return zero for an unsupported action. Return `None` when the probability cannot be determined.
///
/// Condition on the observation, sampled candidates and completed tree, before any final draw from the teaching distribution. Include all slots for the same physical action. A deterministic recommendation has point mass one even if another seed would change it. This is a probability mass, never a density.
pub trait ActionProbability<O, A, I> {
    fn action_probability(
        &self,
        observation: &O,
        decision: &Decision<A, I>,
        action: &A,
    ) -> Option<f64>;

    /// The same conditional masses as [`Self::action_probability`] in
    /// query order. Override to share work across a complete legal row.
    fn action_probabilities(
        &self,
        observation: &O,
        decision: &Decision<A, I>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + Hash,
    {
        actions
            .iter()
            .map(|a| self.action_probability(observation, decision, a))
            .collect()
    }
}

impl<S, R, O, A: PartialEq, U> ActionProbability<O, A, TrainingTargets<A, U>>
    for ValuePolicy<S, R>
{
    fn action_probability(
        &self,
        _: &O,
        decision: &Decision<A, TrainingTargets<A, U>>,
        action: &A,
    ) -> Option<f64> {
        decision
            .info
            .probability_of(self.selection, |a| a == action)
    }

    fn action_probabilities(
        &self,
        _: &O,
        decision: &Decision<A, TrainingTargets<A, U>>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + std::hash::Hash,
    {
        decision.info.probabilities_for(self.selection, actions)
    }
}

/// The original label and the conditional probability of the action actually sent to the environment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recorded<I> {
    pub targets: I,
    pub probability: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectionError<E> {
    Policy(E),
    /// A batch policy changed the order of the supplied lanes.
    Order,
    Invalid(Error),
    Count {
        expected: usize,
        received: usize,
    },
}

impl<E: std::fmt::Debug> std::fmt::Display for CollectionError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Policy(e) => write!(f, "collection policy failed ({e:?})"),
            Self::Order => f.write_str("batch policy reordered the input lanes"),
            Self::Invalid(e) => e.fmt(f),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} decisions, received {received}")
            }
        }
    }
}
impl<E: std::fmt::Debug> std::error::Error for CollectionError<E> {}

/// Record the behavior probability before a scalar or batched policy moves the environment. Works with [`ValuePolicy`] and search planners. The default uses no additional randomness. The wrapped policy and its targets remain available for reanalysis and supervision.
///
/// A failed call preserves the caller's lane order and action streams. The
/// wrapped policy remains responsible for its own state on failure.
///
/// Pass `|info| Some(info.probability)` to Retrace and `|info| info.probability` to V-trace. A positive recorded probability alone does not establish support for a different target policy. Use [`Self::with_exploration`] on a complete legal set when that target can choose actions missing from the sampled tree.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, control::{Collector, EpsilonGreedy, QTable, ValuePolicy}};
/// use arbolearn::{rng::Rng, root::Rule};
/// let mut q = QTable::default();
/// q.set(0, 'a', 3.)?;
/// let policy = ValuePolicy::new(&q, Rule::GREEDY);
/// let mut actor = Collector::new(policy).with_exploration(EpsilonGreedy::new(0.2)?);
/// let choice = actor.act(&Discrete::new(0, ['a', 'b']), &mut Rng::new(7))?;
/// assert_eq!(choice.info.targets.value, Some(3.));
/// assert_eq!(choice.info.probability, if choice.action == 'a' { 0.9 } else { 0.1 });
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Collector<P, E = ()> {
    pub policy: P,
    exploration: E,
}

impl<P> Collector<P> {
    pub fn new(policy: P) -> Self {
        Self {
            policy,
            exploration: (),
        }
    }

    /// With probability `epsilon` play a uniform legal action after running the original policy. The recorded mass is `(1 - epsilon) * p(action) + epsilon / legal_count` regardless of which branch generated the action. This changes only collection. Even with full exploration the inner policy still generates its original label.
    #[must_use]
    pub fn with_exploration(self, exploration: EpsilonGreedy) -> Collector<P, EpsilonGreedy> {
        Collector {
            policy: self.policy,
            exploration,
        }
    }
}

trait Explore<O, A> {
    fn check(&self, observation: &O) -> Result<(), Error>;
    fn draw(&self, observation: &O, original: &A, rng: &mut Rng) -> Result<Draw<A>, Error>;
}

struct Draw<A> {
    replacement: Option<A>,
    keep: f64,
    uniform: f64,
}

impl<O, A> Explore<O, A> for () {
    fn check(&self, _: &O) -> Result<(), Error> {
        Ok(())
    }
    fn draw(&self, _: &O, _: &A, _: &mut Rng) -> Result<Draw<A>, Error> {
        Ok(Draw {
            replacement: None,
            keep: 1.,
            uniform: 0.,
        })
    }
}

impl<S, A: Clone + Eq + Hash> Explore<Discrete<S, A>, A> for EpsilonGreedy {
    fn check(&self, observation: &Discrete<S, A>) -> Result<(), Error> {
        observation.check_actions()?;
        self.uniform_mass(observation.actions.len()).map(|_| ())
    }

    fn draw(&self, obs: &Discrete<S, A>, original: &A, rng: &mut Rng) -> Result<Draw<A>, Error> {
        if !obs.actions.contains(original) {
            return Err(Error::IllegalAction);
        }
        let e = self.epsilon();
        let n = obs.actions.len();
        let replacement = if rng.bernoulli(e) {
            let i = rng.index(n).ok_or(Error::NoActions)?;
            Some(obs.actions.get(i).ok_or(Error::NoActions)?.clone())
        } else {
            None
        };
        Ok(Draw {
            replacement,
            keep: 1. - e,
            uniform: e / n as f64,
        })
    }
}

fn record<O, A, I>(
    policy: &impl ActionProbability<O, A, I>,
    exploration: &impl Explore<O, A>,
    observation: &O,
    decision: Decision<A, I>,
    rng: &mut Rng,
) -> Result<Decision<A, Recorded<I>>, Error> {
    let draw = exploration.draw(observation, &decision.action, rng)?;
    let probability = if draw.keep == 0. {
        draw.uniform
    } else {
        let action = draw.replacement.as_ref().unwrap_or(&decision.action);
        let mass = policy
            .action_probability(observation, &decision, action)
            .filter(|p| (0.0..=1.0).contains(p))
            .ok_or(Error::InvalidProbability)?;
        // Only the uniform draw can produce an action outside the actor's support.
        if mass == 0. && draw.replacement.is_none() {
            return Err(Error::InvalidProbability);
        }
        draw.keep * mass + draw.uniform
    };
    if !(probability > 0. && probability <= 1.) {
        return Err(Error::InvalidProbability);
    }
    Ok(Decision {
        action: draw.replacement.unwrap_or(decision.action),
        info: Recorded {
            targets: decision.info,
            probability,
        },
    })
}

impl<O, A, I, P, E> Policy<O> for Collector<P, E>
where
    P: Policy<O, Action = A, Info = I> + ActionProbability<O, A, I>,
    E: Explore<O, A>,
{
    type Action = A;
    type Info = Recorded<I>;
    type Error = CollectionError<P::Error>;

    fn reset(&mut self) {
        self.policy.reset();
    }

    fn act(&mut self, obs: &O, rng: &mut Rng) -> Result<Decision<A, Self::Info>, Self::Error> {
        self.act_with_cost(obs, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        obs: &O,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        self.exploration
            .check(obs)
            .map_err(CollectionError::Invalid)?;
        super::_streams::scalar(rng, |stream| {
            let (choice, cost) = self
                .policy
                .act_with_cost(obs, stream)
                .map_err(CollectionError::Policy)?;
            record(&self.policy, &self.exploration, obs, choice, stream)
                .map(|d| (d, cost))
                .map_err(CollectionError::Invalid)
        })
    }
}

impl<O, A, I, P, E> BatchPolicy<O> for Collector<P, E>
where
    P: BatchPolicy<O, Action = A, Info = I> + ActionProbability<O, A, I>,
    E: Explore<O, A>,
{
    type Action = A;
    type Info = Recorded<I>;
    type Error = CollectionError<P::Error>;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<Vec<Decision<A, Self::Info>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<O>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        for row in &*inputs {
            self.exploration
                .check(row.observation())
                .map_err(CollectionError::Invalid)?;
        }
        collect(
            &mut self.policy,
            inputs,
            P::act_batch_with_costs,
            |policy, obs, choice, rng| record(policy, &self.exploration, obs, choice, rng),
        )
    }
}

// Collection and constrained play both attach a new label to each proposal.
// Check lane identity before using a row-specific distribution or constraint.
pub(super) fn collect<O, A, I, T, P: BatchPolicy<O, Action = A, Info = I>>(
    policy: &mut P,
    inputs: &mut [BatchInput<O>],
    act: impl FnOnce(&mut P, &mut [BatchInput<O>]) -> Result<crate::rl::PricedDecisions<A, I>, P::Error>,
    mut finish: impl FnMut(&P, &O, Decision<A, I>, &mut Rng) -> Result<Decision<A, T>, Error>,
) -> Result<crate::rl::PricedDecisions<A, T>, CollectionError<P::Error>> {
    super::_streams::batch(inputs, |inputs, saved| {
        let reply = act(policy, inputs);
        if !inputs.iter().map(BatchInput::lane).eq(saved.order()) {
            return Err(CollectionError::Order);
        }
        let decisions = reply.map_err(CollectionError::Policy)?;
        let expected = inputs.len();
        let received = decisions.len();
        if received != expected {
            return Err(CollectionError::Count { expected, received });
        }
        decisions.try_map(|i, choice, _| {
            let row = inputs
                .get_mut(i)
                .ok_or(CollectionError::Count { expected, received })?;
            let (obs, rng) = row.parts();
            finish(policy, obs, choice, rng).map_err(CollectionError::Invalid)
        })
    })
}

#[cfg(test)]
mod _tests;
