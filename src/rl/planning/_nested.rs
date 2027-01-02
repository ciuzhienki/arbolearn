//! Reuse a batch of search targets as the next model's leaf predictions.

use super::{BatchPolicy, Discrete, Leaf, LeafEvaluator, ScoreError, TrainingTargets};
use crate::rl::{_runner::reanalyze_with_costs, BatchError, Decision, reanalyze};
use crate::root::PolicyCost;
use crate::utility::Utility;
use std::convert::Infallible;

/// Evaluate each batch of live decisions with another policy that returns training targets. For a planner this uses the configured teaching rule, independent of which action it plays. Use with [`super::GameLeaves`], [`super::Scored`], or [`super::LeafProposal`]. A fixed seed per decision keeps the draws independent of the batch layout. Prefer deterministic teachers, or set their root noise to zero. The policy should have no hidden state carried between observations.
///
/// An inner search starts a fresh tree at each evaluated leaf. Its value already includes its own rewards, discounts and policy charges. Only the outer edge is backed up on the way to the parent. When acting through [`super::LeafProposal`], the teacher's current charge is also reported for replay. To extend the horizon at lower cost, use one larger search instead.
///
/// Action order may differ. Omitted moves get zero mass, repeated slots add their mass, and any positive mass on an unavailable action is an error. Both models must agree on the player to move and use the same fixed utility coordinates.
///
/// ```
/// use arbolearn::rl::{Discrete, Step, control::ValuePolicy,
///     planning::{Deterministic, Nested, OneStep, PriorScope, ScoreUse, Scored}};
/// use arbolearn::root::Rule;
/// let step = |s:&i32,a:i32| Ok::<_,()>(Step::new(Discrete::new(s+a,[1,2]),f64::from(*s)));
/// let mut inner = Deterministic::new(0.5, step, |_| 0.)?;
/// let teacher = ValuePolicy::new(OneStep::new(&mut inner), Rule::GREEDY);
/// let outer = Deterministic::new(0.5, step, |_| 0.)?;
/// let mut model = Scored::new(outer, Nested::new(teacher, 0), ScoreUse::Value);
/// model.scope = PriorScope::Interior;
/// let root = Discrete::new(0, [1,2]);
/// let scores = OneStep::new(&mut model).values(&[&root])?;
/// assert_eq!(scores[0].values, [(1,0.5),(2,1.)]);
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Nested<P> {
    pub policy: P,
    pub seed: u64,
}

impl<P> Nested<P> {
    pub fn new(policy: P, seed: u64) -> Self {
        Self { policy, seed }
    }
}

impl<S: Clone, A: Clone + Eq, U: Utility, P> LeafEvaluator<S, A, U> for Nested<P>
where
    P: BatchPolicy<Discrete<S, A>, Action = A>,
    P::Info: TryInto<TrainingTargets<A, U>>,
{
    type Error = BatchError<Infallible, P::Error>;

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, S, A, U>],
    ) -> Result<(), ScoreError<Self::Error>> {
        let roots = batch.iter().map(|leaf| (self.seed, leaf.observation));
        let decisions = reanalyze(&mut self.policy, roots)?;
        write_leaves(batch, decisions)
    }

    fn evaluate_leaf_costs(
        &mut self,
        batch: &mut [Leaf<'_, S, A, U>],
    ) -> Result<Vec<PolicyCost>, ScoreError<Self::Error>> {
        let roots = batch.iter().map(|leaf| (self.seed, leaf.observation));
        let (decisions, mut costs) = reanalyze_with_costs(&mut self.policy, roots)?.into_parts();
        write_leaves(batch, decisions)?;
        if !costs.is_empty() {
            costs.resize(batch.len(), PolicyCost::default());
        }
        Ok(costs)
    }
}

fn write_leaves<S, A: Eq, U: Utility, T: TryInto<TrainingTargets<A, U>>, E>(
    batch: &mut [Leaf<'_, S, A, U>],
    decisions: Vec<Decision<A, T>>,
) -> Result<(), ScoreError<E>> {
    for (row, (leaf, decision)) in batch.iter_mut().zip(decisions).enumerate() {
        let invalid = || ScoreError::Invalid { row };
        let targets = decision.info.try_into().map_err(|_| invalid())?;
        let value = targets
            .value
            .filter(|&v| crate::root::finite(v))
            .ok_or_else(invalid)?;
        let legal = &leaf.observation.actions;
        if leaf.priors.len() != legal.len() {
            return Err(ScoreError::Misaligned { row });
        }
        targets
            .write_policy(leaf.priors, |slot, action| {
                if legal.get(slot) == Some(action) {
                    Some(slot)
                } else {
                    legal.iter().position(|a| a == action)
                }
            })
            .map_err(|e| match e {
                crate::root::Error::Dimensions => ScoreError::Misaligned { row },
                _ => invalid(),
            })?;
        leaf.value = Some(value);
    }
    Ok(())
}

#[cfg(test)]
mod _tests;
