//! Label recorded actions directly from a fresh plan. Keep the full distribution inside the search.

use super::{Lane, Model, ModelPlanner, OneStep, PlanError, Planner, Position, Target};
use crate::driver::Evaluator;
use crate::game::Game;
use crate::rl::{ActionEstimate, ActionEvaluator, ActionQuery, Discrete, PolicyBatch};
use crate::root::{PolicyCost, TreeReadout};
use crate::search::{Environment, Error, Outcome};
use std::fmt::Debug;

fn validate<S, A: Eq>(inputs: &[ActionQuery<'_, Discrete<S, A>, A>]) -> Result<(), PlanError> {
    if inputs
        .iter()
        .any(|q| q.action.is_some_and(|a| !q.observation.actions.contains(a)))
    {
        return Err(PlanError::Search(Error::InvalidActions));
    }
    Ok(())
}

pub(super) fn estimate<G: Environment>(
    out: Outcome<'_, G>,
    action: Option<&G::Action>,
    mode: Target,
) -> Result<(ActionEstimate<G::Utility>, PolicyCost), PlanError> {
    if mode != Target::Improved {
        let row = out
            .evaluate_tree(mode)
            .map_err(super::_target::read_error)?;
        let estimate = row
            .estimate(action.copied())
            .map_err(super::_target::read_error)?;
        return Ok((estimate, row.cost()));
    }
    match action {
        Some(&a) => out.action_estimate(a),
        None => out.policy_value().map(ActionEstimate::bootstrap),
    }
    .map(|v| (v, PolicyCost::default()))
    .ok_or(PlanError::NoAction)
}

/// Use the same targets as the planner. The default includes completion for unvisited actions. An explicit root rule requires a valued legal edge for the recorded action.
impl<G: Game, E: Evaluator<G>> ActionEvaluator<Position<G>, G::Action, G::Utility>
    for Planner<E, G::Action>
{
    type Error = PlanError;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Position<G>, G::Action>],
    ) -> Result<Vec<ActionEstimate<G::Utility>>, PlanError> {
        self.game_estimates(queries, None::<TreeReadout>)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Position<G>, G::Action>],
    ) -> Result<PolicyBatch<ActionEstimate<G::Utility>>, PlanError> {
        self.game_estimates(queries, None::<TreeReadout>)
    }
}

impl<E, A: Copy + Eq> Planner<E, A> {
    pub(super) fn game_estimates<G: Game<Action = A>>(
        &mut self,
        queries: &[ActionQuery<'_, Position<G>, A>],
        policy: Option<impl crate::search::TreeReader + Copy>,
    ) -> Result<PolicyBatch<ActionEstimate<G::Utility>>, PlanError>
    where
        E: Evaluator<G>,
    {
        if queries.is_empty() {
            return Ok(PolicyBatch::from(Vec::new()));
        }
        validate(queries)?;
        let readout = self.readout::<G::Utility, _>(policy)?;
        let mut trees = self.start_batch(queries.iter().map(|q| (q.seed, q.observation)))?;
        readout.run_games(self, &mut trees)?;
        readout.estimates(queries, trees.iter().map(|t| t.outcome()))
    }
}

/// Reuse the live planner's masks, horizon, and batched recurrent inference. The play rule has no effect on the estimates.
impl<S, A: Copy + Eq + Debug, M: Model<S, A>> ActionEvaluator<Discrete<S, A>, A, M::Utility>
    for ModelPlanner<'_, M, A>
{
    type Error = PlanError;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<Vec<ActionEstimate<M::Utility>>, PlanError> {
        self.model_estimates(queries, None::<TreeReadout>)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_action_costs(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<PolicyBatch<ActionEstimate<M::Utility>>, PlanError> {
        self.model_estimates(queries, None::<TreeReadout>)
    }
}

impl<M, A: Copy + Eq + Debug> ModelPlanner<'_, M, A> {
    pub(super) fn model_estimates<S>(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
        policy: Option<impl crate::search::TreeReader + Copy>,
    ) -> Result<PolicyBatch<ActionEstimate<M::Utility>>, PlanError>
    where
        M: Model<S, A>,
    {
        if queries.is_empty() {
            return Ok(PolicyBatch::from(Vec::new()));
        }
        validate(queries)?;
        let readout = self.planner.readout::<M::Utility, _>(policy)?;
        let mut inputs: Vec<_> = queries
            .iter()
            .map(|q| Lane::seeded(q.observation, q.seed))
            .collect();
        let session = self.search_with(
            &mut inputs,
            crate::model::ModelSearch::new,
            readout.first_checkpoint(),
        )?;
        readout.estimates(queries, session.trees.iter().map(|t| t.outcome()))
    }
}

/// The one-step policy is deterministic. The first maximum gets probability one, including on a tie.
impl<S, A: Copy + Eq, M: Model<S, A>, X: AsRef<[A]>> ActionEvaluator<Discrete<S, A>, A, M::Utility>
    for OneStep<'_, M, X>
{
    type Error = PlanError;

    fn evaluate_actions(
        &mut self,
        queries: &[ActionQuery<'_, Discrete<S, A>, A>],
    ) -> Result<Vec<ActionEstimate<M::Utility>>, PlanError> {
        validate(queries)?;
        let observations = queries.iter().map(|q| q.observation).collect::<Vec<_>>();
        self.values(&observations)?
            .into_iter()
            .zip(queries)
            .map(|(row, query)| {
                row.first_estimate::<PlanError>(query.action)
                    .map_err(|_| PlanError::NoAction)
            })
            .collect()
    }
}
