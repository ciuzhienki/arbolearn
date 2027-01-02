//! Translate one set of sampled roots into actions or estimates for recorded actions.

use super::{
    Decision, Error, Outcome, Plans, Proposal, Rng, SampledPlanner, Step, TrainingTargets, root,
    sampled,
};
use crate::rl::planning::Lane;
use crate::rl::returns::ReturnPlan;
use crate::rl::{
    ActionEstimate, ActionEvaluator, ActionQuery, BatchInput, BatchPolicy, Policy, PolicyBatch,
};
use crate::root::Conditional;
use crate::sampled::Pooling;
use std::hash::Hash;

/// A temporary view of a planner for acting and reanalyzing recorded actions. See [`SampledPlanner::halving`] and [`SampledPlanner::pooled_by`].
/// Both paths reject an elite count above the planned survivor count before model inference. Merging can further reduce the support at readout.
pub struct SampledPolicy<'a, T, M, R = ()> {
    planner: &'a mut SampledPlanner<T, M>,
    minimum: Option<u32>,
    paired: bool,
    returns: Option<&'a ReturnPlan>,
    readout: R,
}

/// Apply a domain-specific equivalence key after allocation.
pub type PooledPlanner<'a, T, M, F> = SampledPolicy<'a, T, M, (Pooling, F)>;

trait Summarize<A> {
    fn apply(&self, out: Outcome<A>) -> Result<Outcome<A>, root::Error>;
}

impl<A> Summarize<A> for () {
    fn apply(&self, out: Outcome<A>) -> Result<Outcome<A>, root::Error> {
        Ok(out)
    }
}

impl<A: Copy, K: Eq + Hash, F: Fn(A) -> K> Summarize<A> for (Pooling, F) {
    fn apply(&self, out: Outcome<A>) -> Result<Outcome<A>, root::Error> {
        out.pooled_by(self.0, &self.1)
    }
}

mod _builders;

impl<T, M, R> SampledPolicy<'_, T, M, R> {
    // Use the extra evidence from an unfinished round to update the mean. Argmax and `best_mean_slot` share the root's first maximum.
    fn teaching_target<D, P>(&self, rows: usize) -> Result<root::Target, Error<D, P>> {
        let target = match (self.minimum, self.planner.target) {
            (Some(_), root::Target::Recommended) => root::Rule::Argmax.into(),
            (_, target) => target,
        };
        if rows != 0 {
            match target {
                root::Target::Weighted(rule @ root::Rule::Elite(_)) => {
                    let plan = self.planner.config.prepare(self.minimum)?;
                    rule.validate(plan.retained_slots())
                }
                _ => target.check_for::<f64>(),
            }
            .map_err(Error::Target)?;
        }
        Ok(target)
    }

    // Both acting and replay must use the same conditional prior, teaching distribution, and cost. Supply the full evidence for zero-mass Q.
    fn read<S, D, I, O>(
        &mut self,
        roots: &[(u64, &S)],
        inputs: impl Iterator<Item = I>,
        mut visit: impl FnMut(
            &SampledPlanner<T, M>,
            I,
            Outcome<M::Candidate>,
            Option<&Outcome<M::Candidate>>,
        ) -> Result<(O, root::PolicyCost), root::Error>,
    ) -> Result<PolicyBatch<O>, Error<D, M::Error>>
    where
        M: Proposal<S>,
        R: Summarize<M::Candidate>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        if let Some(k) = self.minimum {
            let results = self.planner.halving_with(roots, k, self.returns)?;
            return inputs
                .zip(results)
                .map(|(row, out)| {
                    let survivors = if self.paired {
                        out.paired_estimates()?
                    } else {
                        out.retained()
                    };
                    let selected = self.readout.apply(survivors).map_err(Error::Target)?;
                    visit(self.planner, row, selected, Some(out.root())).map_err(Error::Target)
                })
                .collect();
        }
        let results = self.planner.search_with(roots, self.returns)?;
        inputs
            .zip(results)
            .map(|(row, out)| {
                let selected = self.readout.apply(out).map_err(Error::Target)?;
                visit(self.planner, row, selected, None).map_err(Error::Target)
            })
            .collect()
    }

    fn plan<S, D>(
        &mut self,
        inputs: &mut [Lane<'_, S>],
    ) -> Plans<M::Action, M::Candidate, D, M::Error>
    where
        R: Summarize<M::Candidate>,
        M: Proposal<S>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let target = self.teaching_target(inputs.len())?;
        let roots = inputs
            .iter_mut()
            .map(|lane| (lane.rng.next_u64(), lane.observation))
            .collect::<Vec<_>>();
        let mut scratch = Vec::new();
        let by_mean = self.minimum.is_some();
        self.read(&roots, inputs.iter_mut(), |planner, lane, out, _| {
            let mut policy = Vec::with_capacity(out.policy.len());
            let (value, cost) = out.visit_target(target, &mut scratch, |m, p| {
                policy.push((m.action, p));
            })?;
            let info = TrainingTargets {
                policy,
                value: Some(value),
            };
            let recommend = || {
                if by_mean {
                    out.best_mean_slot()
                        .and_then(|i| out.policy.get(i))
                        .map(|m| m.action)
                } else {
                    out.best()
                }
            };
            let candidate = planner.play.choose_target(
                Some(planner.target),
                &info,
                &mut lane.rng,
                recommend,
            )?;
            Ok((
                Decision {
                    action: planner.model.action(candidate),
                    info,
                },
                cost,
            ))
        })
    }
}

impl<S, D, M: Proposal<S>, T> Policy<S> for SampledPlanner<T, M>
where
    T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
{
    type Action = M::Action;
    type Info = TrainingTargets<M::Candidate>;
    type Error = Error<D, M::Error>;
    fn act(
        &mut self,
        state: &S,
        rng: &mut Rng,
    ) -> Result<Decision<Self::Action, Self::Info>, Self::Error> {
        self.act_with_cost(state, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        state: &S,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        self.policy().act_with_cost(state, rng)
    }
}

impl<S, D, M: Proposal<S>, T> BatchPolicy<S> for SampledPlanner<T, M>
where
    T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
{
    type Action = M::Action;
    type Info = TrainingTargets<M::Candidate>;
    type Error = Error<D, M::Error>;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<S>],
    ) -> Result<Vec<Decision<Self::Action, Self::Info>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<S>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        self.policy().act_batch_with_costs(inputs)
    }
}

impl<S, D, M: Proposal<S>, T, R> Policy<S> for SampledPolicy<'_, T, M, R>
where
    T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    R: Summarize<M::Candidate>,
{
    type Action = M::Action;
    type Info = TrainingTargets<M::Candidate>;
    type Error = Error<D, M::Error>;

    fn act(
        &mut self,
        state: &S,
        rng: &mut Rng,
    ) -> Result<Decision<Self::Action, Self::Info>, Self::Error> {
        self.act_with_cost(state, rng).map(|(decision, _)| decision)
    }

    fn act_with_cost(
        &mut self,
        state: &S,
        rng: &mut Rng,
    ) -> Result<crate::rl::PricedDecision<Self::Action, Self::Info>, Self::Error> {
        Lane::one(state, rng, sampled::Error::InvalidRoot.into(), |lanes| {
            self.plan(lanes)
        })
    }
}

impl<S, D, M: Proposal<S>, T, R> BatchPolicy<S> for SampledPolicy<'_, T, M, R>
where
    T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    R: Summarize<M::Candidate>,
{
    type Action = M::Action;
    type Info = TrainingTargets<M::Candidate>;
    type Error = Error<D, M::Error>;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<S>],
    ) -> Result<Vec<Decision<Self::Action, Self::Info>>, Self::Error> {
        self.act_batch_with_costs(inputs)
            .map(crate::rl::PolicyBatch::into_estimates)
    }

    fn act_batch_with_costs(
        &mut self,
        inputs: &mut [BatchInput<S>],
    ) -> Result<crate::rl::PricedDecisions<Self::Action, Self::Info>, Self::Error> {
        Lane::batch(inputs, sampled::Error::InvalidRoot.into(), |lanes| {
            self.plan(lanes)
        })
    }
}

impl<T, M, R> SampledPolicy<'_, T, M, R> {
    fn estimates<S, D>(
        &mut self,
        queries: &[ActionQuery<'_, S, M::Action>],
    ) -> Result<PolicyBatch<ActionEstimate>, Error<D, M::Error>>
    where
        M: Proposal<S>,
        M::Action: PartialEq,
        R: Summarize<M::Candidate>,
        T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    {
        let target = self.teaching_target(queries.len())?;
        let roots = queries
            .iter()
            .map(|q| (Rng::new(q.seed).next_u64(), q.observation))
            .collect::<Vec<_>>();
        let mut scratch = Vec::new();
        let paired = self.paired;
        self.read(&roots, queries.iter(), |planner, q, out, original| {
            let mut matches = Conditional::default();
            let (value, cost) = out.visit_target_weights(
                target,
                &mut scratch,
                q.action.is_some(),
                |m, p, peak| {
                    if let Some(action) = q.action {
                        let slot = (planner.model.action(m.action) == *action)
                            .then_some((u64::from(m.visits), m.mean));
                        matches.add(p, peak, slot);
                    }
                },
            )?;
            let Some(action) = q.action else {
                return Ok((ActionEstimate::bootstrap(value), cost));
            };
            let mut estimate = matches.estimate(value);
            // In paired mode the common scenario adjustment applies to every survivor. Mixing a raw Q with a paired baseline can reverse the sign of a recorded action's advantage.
            if let Some(full) = original
                && estimate
                    .as_ref()
                    .is_none_or(|e| !paired && e.probability == 0.)
            {
                let mut all = Conditional::default();
                for m in &full.policy {
                    if planner.model.action(m.action) == *action {
                        all.add(0., 1., Some((u64::from(m.visits), m.mean)));
                    }
                }
                estimate = all.estimate(value);
            }
            Ok((estimate.ok_or(root::Error::NoDecision)?, cost))
        })
    }
}

/// Use the same stream as [`Policy::act`] with `Rng::new(query.seed)`. Its first word seeds the tree in [`SampledPlanner::search`]. Probabilities sum over matching slots. Q is the conditional mean given the physical action under the teaching distribution. At zero mass Q uses the observed visit mean. A recorded action missing from every slot has no Q and returns [`root::Error::NoDecision`]. This is a discrete probability, not a continuous density.
impl<S, D, M: Proposal<S>, T> ActionEvaluator<S, M::Action> for SampledPlanner<T, M>
where
    T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    M::Action: PartialEq,
{
    type Error = Error<D, M::Error>;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, S, M::Action>],
    ) -> Result<Vec<ActionEstimate>, Self::Error> {
        self.evaluate_action_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, S, M::Action>],
    ) -> Result<PolicyBatch<ActionEstimate>, Self::Error> {
        self.policy().estimates(queries)
    }
}

/// Reanalyze the recorded physical action with the same elimination, pooling and teaching rules as [`Policy::act`].
impl<S, D, M: Proposal<S>, T, R> ActionEvaluator<S, M::Action> for SampledPolicy<'_, T, M, R>
where
    T: FnMut(&S, &M::Action, &mut Rng) -> Result<Step<S>, D>,
    M::Action: PartialEq,
    R: Summarize<M::Candidate>,
{
    type Error = Error<D, M::Error>;
    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, S, M::Action>],
    ) -> Result<Vec<ActionEstimate>, Self::Error> {
        self.evaluate_action_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, S, M::Action>],
    ) -> Result<PolicyBatch<ActionEstimate>, Self::Error> {
        self.estimates(queries)
    }
}

impl<S, M: Proposal<S>, T, R>
    crate::rl::control::ActionProbability<S, M::Action, TrainingTargets<M::Candidate>>
    for SampledPolicy<'_, T, M, R>
where
    M::Action: PartialEq,
{
    fn action_probability(
        &self,
        obs: &S,
        decision: &Decision<M::Action, TrainingTargets<M::Candidate>>,
        action: &M::Action,
    ) -> Option<f64> {
        self.planner.action_probability(obs, decision, action)
    }

    fn action_probabilities(
        &self,
        obs: &S,
        decision: &Decision<M::Action, TrainingTargets<M::Candidate>>,
        actions: &[M::Action],
    ) -> Option<Vec<f64>>
    where
        M::Action: Eq + Hash,
    {
        self.planner.action_probabilities(obs, decision, actions)
    }
}

#[cfg(test)]
mod tests;
