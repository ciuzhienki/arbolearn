//! Read the physical action behind one or more local slots.
use super::super::physical_action;
use super::{Lane, PlanError, Proposal, ProposedPlanner, Step};
use crate::rl::{ActionEstimate, ActionEvaluator, ActionQuery, Decision, PolicyBatch};
use crate::root::TrainingTargets;

/// Reconstruct a fixed menu with the same random stream as calling [`crate::rl::Policy::act`] with `Rng::new(query.seed)`. The teaching rule sets the probability regardless of the play rule.
///
/// Matching slots contribute their combined mass and conditional mean Q. A zero-mass action gets the visit mean or the search completion when no visit exists. An explicit weighting rule considers only valued, available slots. Missing actions return [`PlanError::NoAction`]. Use discrete probability masses here, including for a finite menu of real-valued controls.
impl<S, T, M, D, P> ActionEvaluator<S, M::Action> for ProposedPlanner<'_, T, M, D, P>
where
    M: Proposal<S, Error = P>,
    M::Action: PartialEq,
    T: FnMut(&S, &M::Action) -> Result<Step<S>, D>,
{
    type Error = PlanError;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, S, M::Action>],
    ) -> Result<Vec<ActionEstimate>, PlanError> {
        self.evaluate_action_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, S, M::Action>],
    ) -> Result<PolicyBatch<ActionEstimate>, PlanError> {
        let mut inputs: Vec<_> = queries
            .iter()
            .map(|q| Lane::seeded(q.observation, q.seed))
            .collect();
        let target = self.target;
        self.inspect(&mut inputs, |i, model, menu, out, _, _| {
            let query = queries.get(i).ok_or(PlanError::NoAction)?;
            let row = out
                .evaluate_tree(target)
                .map_err(super::super::super::_target::read_error)?;
            let (value, cost) = (row.value(), row.cost());
            let Some(action) = query.action else {
                return Ok((ActionEstimate::bootstrap(value), cost));
            };
            row.try_estimate_matching(|&i| {
                Ok::<_, PlanError>(model.action(menu.candidate(i)?) == *action)
            })?
            .map(|v| (v, cost))
            .ok_or(PlanError::NoAction)
        })
    }
}

impl<S, M: Proposal<S>, T, D, P>
    crate::rl::control::ActionProbability<S, M::Action, TrainingTargets<M::Candidate>>
    for ProposedPlanner<'_, T, M, D, P>
where
    M::Action: PartialEq,
{
    fn action_probability(
        &self,
        _: &S,
        decision: &Decision<M::Action, TrainingTargets<M::Candidate>>,
        action: &M::Action,
    ) -> Option<f64> {
        self.planner.play.probability(
            decision,
            action,
            physical_action::<S, M>(&self.planner.evaluator.model),
        )
    }

    fn action_probabilities(
        &self,
        _: &S,
        decision: &Decision<M::Action, TrainingTargets<M::Candidate>>,
        actions: &[M::Action],
    ) -> Option<Vec<f64>>
    where
        M::Action: Eq + std::hash::Hash,
    {
        self.planner.play.projected(
            decision,
            actions,
            physical_action::<S, M>(&self.planner.evaluator.model),
        )
    }
}
