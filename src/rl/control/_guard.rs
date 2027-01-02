//! Apply the same root constraint to learned and planned behavior.

use super::{ActionProbability, CollectionError, Decision, Discrete, Error};
use crate::rl::{BatchInput, BatchPolicy, Policy};
use crate::rng::Rng;
use crate::root::{self, Selection, TrainingTargets};
use std::hash::Hash;

#[cfg(test)]
mod _tests;

/// Keep the original proposal and its label separate from the policy
/// used to execute the final action. The original value estimate need
/// not apply to the guarded policy, so `behavior.value` is always absent.
#[derive(Clone, Debug, PartialEq)]
pub struct GuardedDecision<A, I> {
    pub proposal: Decision<A, I>,
    pub behavior: TrainingTargets<A>,
}

/// Enforce [`root::guard_policy`] on the **play** distribution of a
/// discrete controller. Supply `(baseline_probability, (lower, upper))`
/// for each legal action, including actions missing from the search.
/// Bounds must hold jointly for taking the action and then following
/// the fixed baseline in this state and horizon. Successive applications
/// need valid bounds for every state and remaining horizon. For a finite
/// model [`crate::rl::mdp::Mdp::guarded_countdown`] builds these from
/// the model itself.
///
/// Use [`super::Collector`] around this adapter to record the executed
/// probability. Adding exploration after the guard can violate the
/// constraint. Use a policy whose next internal state can accommodate
/// a replacement move. On errors the adapter restores action streams,
/// but any internal changes to the wrapped policy remain its own.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, control::{Collector, Guarded, QTable}};
/// use arbolearn::{rng::Rng, root::Rule};
/// let mut q = QTable::default();
/// q.set(0, 'b', 5.)?;
/// let guard = Guarded::new(q.policy(Rule::GREEDY),
///     |_: &Discrete<i32, char>, a: &char| match a {
///         'a' => (1., (1., 1.)),
///         _ => (0., (-1., 5.)),
///     });
/// let mut actor = Collector::new(guard);
/// let row = actor.act(&Discrete::new(0, ['b', 'a']), &mut Rng::new(1))?;
/// assert_eq!(row.info.targets.proposal.action, 'b');
/// assert_eq!(row.action, 'a');
/// assert_eq!(row.info.probability, 1.);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Guarded<P, F> {
    pub policy: P,
    pub baseline: F,
}

impl<P, F> Guarded<P, F> {
    pub fn new(policy: P, baseline: F) -> Self {
        Self { policy, baseline }
    }
}

type Evidence = (f64, (f64, f64));

struct Row {
    baseline: Vec<f64>,
    bounds: Vec<(f64, f64)>,
}

impl Row {
    fn prepare<S, A: Eq + Hash>(
        obs: &Discrete<S, A>,
        baseline: &impl Fn(&Discrete<S, A>, &A) -> Evidence,
    ) -> Result<Self, Error> {
        obs.check_actions()?;
        let (baseline, bounds) = obs.actions.iter().map(|a| baseline(obs, a)).unzip();
        Ok(Self { baseline, bounds })
    }

    fn execute<S, A: Eq + Hash + Clone, I>(
        &self,
        policy: &impl ActionProbability<Discrete<S, A>, A, I>,
        obs: &Discrete<S, A>,
        proposal: Decision<A, I>,
        rng: &mut Rng,
    ) -> Result<Decision<A, GuardedDecision<A, I>>, Error> {
        let chosen = obs
            .actions
            .iter()
            .position(|a| a == &proposal.action)
            .ok_or(Error::IllegalAction)?;
        let candidate = policy
            .action_probabilities(obs, &proposal, &obs.actions)
            .ok_or(Error::InvalidProbability)?;
        if candidate.len() != obs.actions.len() || !candidate.get(chosen).is_some_and(|&p| p > 0.) {
            return Err(Error::InvalidProbability);
        }
        let guarded = root::guard_policy(&self.baseline, &candidate, &self.bounds).map_err(
            |err| match err {
                root::Error::NoDecision => Error::InvalidProbability,
                _ => err.into(),
            },
        )?;
        // Preserve the original draw and stream if the play distribution
        // was accepted. A changed row needs a fresh, independent draw.
        let action = if guarded == candidate {
            proposal.action.clone()
        } else {
            let (slot, _) = Selection::Sample
                .draw(guarded.iter().copied(), rng)
                .ok_or(Error::InvalidProbability)?;
            obs.actions.get(slot).ok_or(Error::IllegalAction)?.clone()
        };
        let behavior = TrainingTargets {
            policy: obs.actions.iter().cloned().zip(guarded).collect(),
            value: None,
        };
        Ok(Decision {
            action,
            info: GuardedDecision { proposal, behavior },
        })
    }
}

impl<P, F, O, A: PartialEq, I> ActionProbability<O, A, GuardedDecision<A, I>> for Guarded<P, F> {
    fn action_probability(
        &self,
        _: &O,
        decision: &Decision<A, GuardedDecision<A, I>>,
        action: &A,
    ) -> Option<f64> {
        decision
            .info
            .behavior
            .probability_of(Selection::Sample, |a| a == action)
    }

    fn action_probabilities(
        &self,
        _: &O,
        decision: &Decision<A, GuardedDecision<A, I>>,
        actions: &[A],
    ) -> Option<Vec<f64>>
    where
        A: Eq + Hash,
    {
        decision
            .info
            .behavior
            .probabilities_for(Selection::Sample, actions)
    }
}

impl<S, A: Eq + Hash + Clone, I, P, F> Policy<Discrete<S, A>> for Guarded<P, F>
where
    P: Policy<Discrete<S, A>, Action = A, Info = I> + ActionProbability<Discrete<S, A>, A, I>,
    F: Fn(&Discrete<S, A>, &A) -> Evidence,
{
    type Action = A;
    type Info = GuardedDecision<A, I>;
    type Error = CollectionError<P::Error>;

    fn reset(&mut self) {
        self.policy.reset();
    }

    fn act(
        &mut self,
        obs: &Discrete<S, A>,
        rng: &mut Rng,
    ) -> Result<Decision<A, Self::Info>, Self::Error> {
        let row = Row::prepare(obs, &self.baseline).map_err(CollectionError::Invalid)?;
        super::_streams::scalar(rng, |stream| {
            let proposal = self
                .policy
                .act(obs, stream)
                .map_err(CollectionError::Policy)?;
            row.execute(&self.policy, obs, proposal, stream)
                .map_err(CollectionError::Invalid)
        })
    }
}

impl<S, A: Eq + Hash + Clone, I, P, F> BatchPolicy<Discrete<S, A>> for Guarded<P, F>
where
    P: BatchPolicy<Discrete<S, A>, Action = A, Info = I> + ActionProbability<Discrete<S, A>, A, I>,
    F: Fn(&Discrete<S, A>, &A) -> Evidence,
{
    type Action = A;
    type Info = GuardedDecision<A, I>;
    type Error = CollectionError<P::Error>;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Discrete<S, A>>],
    ) -> Result<Vec<Decision<A, Self::Info>>, Self::Error> {
        let rows = inputs
            .iter()
            .map(|row| Row::prepare(row.observation(), &self.baseline))
            .collect::<Result<Vec<_>, _>>()
            .map_err(CollectionError::Invalid)?;
        let mut rows = rows.into_iter();
        // Match scalar play. The guarded behavior has no state value,
        // so the proposal's charge is unnecessary even for a priced call.
        super::_collector::collect(
            &mut self.policy,
            inputs,
            |policy, inputs| policy.act_batch(inputs).map(Into::into),
            |policy, obs, proposal, rng| {
                let row = rows.next().ok_or(Error::WrongValueCount)?;
                row.execute(policy, obs, proposal, rng)
            },
        )
        .map(crate::rl::PolicyBatch::into_estimates)
    }
}
