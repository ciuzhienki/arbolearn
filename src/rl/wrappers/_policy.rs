//! Project only the decision input. The runner keeps the original experience.

use crate::rl::{BatchInput, BatchPolicy, Decision, Policy, PricedDecision, PricedDecisions};
use crate::rng::Rng;

#[cfg(test)]
mod tests;

/// A policy that acts on a derived observation while collection keeps
/// the original one. A teacher can label a student's visited states even
/// when the student sees fewer features. The projection must preserve
/// the meaning of action IDs.
///
/// The function returns a new view on every call. Use the environment's
/// [memory adapter](super::EnvExt::with_memory) for recurrent features.
/// As with [`BatchPolicy`], a stateful inner policy handles its own
/// recovery after a failed call. The adapter commits random streams only
/// after all stages succeed.
///
/// ```
/// use arbolearn::rl::{Decision, Policy, wrappers::MappedPolicy};
/// use arbolearn::rng::Rng;
/// let actor = |x: &f64, _: &mut Rng| Ok::<_, ()>(Decision::new(*x > 0.));
/// let mut policy = MappedPolicy::new(actor, |row: &[f64; 2]| {
///     let [x, _hidden] = *row;
///     x.is_finite().then_some(x).ok_or("bad sensor")
/// });
/// assert!(policy.act(&[1., -3.], &mut Rng::new(7))?.action);
/// # Ok::<(), arbolearn::rl::wrappers::MapError<&'static str, ()>>(())
/// ```
#[derive(Clone, Debug)]
pub struct MappedPolicy<P, F> {
    /// The policy acting on the derived observations.
    pub policy: P,
    project: F,
}

impl<P, F> MappedPolicy<P, F> {
    pub fn new(policy: P, project: F) -> Self {
        Self { policy, project }
    }
}

/// The projection failed, or the inner policy rejected its input or
/// returned an invalid batch. Row indices are local to the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError<V, P> {
    Observation { row: usize, error: V },
    Policy(P),
    Order,
    Count { expected: usize, received: usize },
}

impl<V: std::fmt::Debug, P: std::fmt::Debug> std::fmt::Display for MapError<V, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Observation { row, error } => {
                write!(f, "projection failed at row {row} ({error:?})")
            }
            Self::Policy(error) => write!(f, "mapped policy failed ({error:?})"),
            Self::Order => f.write_str("mapped policy reordered the input lanes"),
            Self::Count { expected, received } => {
                write!(f, "expected {expected} decisions, received {received}")
            }
        }
    }
}
impl<V: std::fmt::Debug, P: std::fmt::Debug> std::error::Error for MapError<V, P> {}

impl<O, V, E, F: Fn(&O) -> Result<V, E>, P: Policy<V>> Policy<O> for MappedPolicy<P, F> {
    type Action = P::Action;
    type Info = P::Info;
    type Error = MapError<E, P::Error>;

    fn reset(&mut self) {
        self.policy.reset();
    }

    fn act(
        &mut self,
        o: &O,
        rng: &mut Rng,
    ) -> Result<Decision<Self::Action, Self::Info>, Self::Error> {
        self.act_with_cost(o, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        o: &O,
        rng: &mut Rng,
    ) -> Result<PricedDecision<Self::Action, Self::Info>, Self::Error> {
        let view = (self.project)(o).map_err(|error| MapError::Observation { row: 0, error })?;
        let mut trial = rng.clone();
        let action = self
            .policy
            .act_with_cost(&view, &mut trial)
            .map_err(MapError::Policy)?;
        *rng = trial;
        Ok(action)
    }
}

// Baseline deployment also maps decisions back to the live action menu.
// It can reject a choice, so commit all streams after that conversion.
pub(in crate::rl) fn mapped_batch<O, V, P: BatchPolicy<V>, X, E, T>(
    inputs: &mut [BatchInput<O>],
    policy: &mut P,
    project: impl Fn(&O) -> Result<V, X>,
    finish: impl FnOnce(&mut [BatchInput<V>], PricedDecisions<P::Action, P::Info>) -> Result<T, E>,
) -> Result<T, E>
where
    E: From<MapError<X, P::Error>>,
{
    if inputs.is_empty() {
        return finish(&mut [], Vec::new().into());
    }
    let mut mapped = inputs
        .iter()
        .enumerate()
        .map(|(row, input)| {
            project(input.observation())
                .map(|view| input.with_observation(view))
                .map_err(|error| MapError::Observation { row, error })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let reply = policy.act_batch_with_costs(&mut mapped);
    if !inputs
        .iter()
        .map(BatchInput::lane)
        .eq(mapped.iter().map(BatchInput::lane))
    {
        return Err(MapError::Order.into());
    }
    let choices = reply.map_err(MapError::Policy)?;
    if choices.len() != inputs.len() {
        return Err(MapError::Count {
            expected: inputs.len(),
            received: choices.len(),
        }
        .into());
    }
    let result = finish(&mut mapped, choices)?;
    for (row, mut done) in inputs.iter_mut().zip(mapped) {
        *row.parts().1 = done.parts().1.clone();
    }
    Ok(result)
}

impl<O, V, E, F: Fn(&O) -> Result<V, E>, P: BatchPolicy<V>> BatchPolicy<O> for MappedPolicy<P, F> {
    type Action = P::Action;
    type Info = P::Info;
    type Error = MapError<E, P::Error>;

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
    ) -> Result<PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        mapped_batch(inputs, &mut self.policy, &self.project, |_, rows| Ok(rows))
    }
}
