//! Reanalyze a physical trajectory with a policy over free allocations.

use super::{BaselineModel, DeploymentError, Error};
use crate::rl::{
    ActionQuery, PolicyBatch, PolicyEstimate, PolicyEvaluator,
    mdp::{Solution, View, recommendation},
};
use std::marker::PhantomData;

impl PolicyEvaluator<View, usize> for Solution {
    type Error = Error;

    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, View, usize>],
    ) -> Result<Vec<PolicyEstimate>, Error> {
        queries
            .iter()
            .map(|q| {
                let obs = q.observation;
                obs.check_actions().map_err(|_| Error::Action)?;
                let chosen = recommendation(self, obs)?;
                let value = *self.values.get(obs.state).ok_or(Error::Shape)?;
                if !value.is_finite() {
                    return Err(Error::NonFinite);
                }
                if q.action.is_some_and(|a| !obs.actions.contains(a)) {
                    return Err(Error::Action);
                }
                Ok(PolicyEstimate {
                    value,
                    probability: f64::from(q.action == Some(&chosen)),
                })
            })
            .collect()
    }
}

struct Replay<'a, P: ?Sized, E> {
    plan: &'a BaselineModel,
    teacher: &'a mut P,
    estimate: PhantomData<fn() -> E>,
}

impl BaselineModel {
    /// Evaluate the target policy of a reduced-model teacher on recorded
    /// **physical** actions. Use this with [`reanalyze_vtrace`](crate::rl::returns::reanalyze_vtrace).
    /// The teacher receives the same reduced observation as in [`Self::deploy`].
    /// Its seed, state value, and state cost are preserved. Execution and learning must use the same conditional policy for on-policy replay.
    ///
    /// A free action is queried on the reduced policy. If a frozen search has no Q for some free actions, borrow its
    /// [state policy](crate::rl::control::FrozenActions::as_policy) to recover their zero probability without asking for those Q values.
    /// For a protected action the teacher supplies a state estimate and any charge included in that value. The original baseline supplies the action probability.
    /// The charge is for the decision on **free allocations**. A penalty defined on the expanded policy may have a different scale.
    ///
    /// Each Q on the reduced model already mixes in the protected outcomes.
    /// It cannot serve as the Q of an individual recorded action. Thus this adapter supplies [`PolicyEstimate`] even for an action evaluator.
    ///
    /// ```
    /// use arbolearn::rl::{ActionQuery, Discrete, PolicyEvaluator, mdp::{Branch, Mdp}};
    /// let arm = |v| vec![Branch::new(1., 1, v)];
    /// let task = Mdp::new(0, vec![
    ///     vec![arm(0.), arm(1.), arm(5.)], vec![vec![]; 3],
    /// ])?;
    /// let plan = task.baseline_model(&[[0.5,0.25,0.25],[0.;3]], 4,
    ///     |_, a| if a == 2 { 1 } else { 12 })?;
    /// let mut best = plan.model().value_iteration(1., 1e-9, 2)?;
    /// let obs = Discrete::new(0, [0, 1, 2]);
    /// let actions = [0, 1, 2];
    /// let queries = actions.each_ref().map(|a| ActionQuery {
    ///     observation: &obs, action: Some(a), seed: 1,
    /// });
    /// let estimates = plan.evaluator(&mut best).evaluate_policy(&queries)?;
    /// assert_eq!(estimates[2].value, 2.);
    /// assert_eq!(estimates[2].probability, 0.25);
    /// assert_eq!(estimates[1].probability, 0.75);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluator<'a, E, P>(
        &'a self,
        teacher: &'a mut P,
    ) -> impl PolicyEvaluator<View, usize, Error = DeploymentError<P::Error>> + 'a
    where
        P: PolicyEvaluator<View, usize, E> + ?Sized,
        E: Into<PolicyEstimate> + 'a,
    {
        Replay {
            plan: self,
            teacher,
            estimate: PhantomData::<fn() -> E>,
        }
    }
}

impl<P, E> PolicyEvaluator<View, usize> for Replay<'_, P, E>
where
    P: PolicyEvaluator<View, usize, E> + ?Sized,
    E: Into<PolicyEstimate>,
{
    type Error = DeploymentError<P::Error>;

    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, View, usize>],
    ) -> Result<Vec<PolicyEstimate>, Self::Error> {
        self.evaluate_policy_costs(queries)
            .map(PolicyBatch::into_estimates)
    }

    fn evaluate_policy_costs(
        &mut self,
        queries: &[ActionQuery<'_, View, usize>],
    ) -> Result<PolicyBatch<PolicyEstimate>, Self::Error> {
        if queries.is_empty() {
            return Ok(PolicyBatch::from(Vec::new()));
        }
        let mut views = Vec::with_capacity(queries.len());
        for q in queries {
            let obs = q.observation;
            let state = obs.state;
            let invalid = DeploymentError::Observation { state };
            let view = self.plan.project(obs).ok_or(invalid)?;
            if q.action.is_some_and(|a| !obs.actions.contains(a)) {
                return Err(DeploymentError::Choice { state });
            }
            let row = self
                .plan
                .rows
                .get(state)
                .ok_or(DeploymentError::Observation { state })?;
            views.push((view, row));
        }
        let projected = queries
            .iter()
            .zip(&views)
            .map(|(q, (view, row))| ActionQuery {
                seed: q.seed,
                observation: view,
                action: q.action.filter(|a| row.is_free(view, a)),
            })
            .collect::<Vec<_>>();
        let estimates = self
            .teacher
            .evaluate_policy_costs(&projected)
            .map_err(DeploymentError::Policy)?;
        if estimates.len() != queries.len() {
            return Err(DeploymentError::Count {
                expected: queries.len(),
                received: estimates.len(),
            });
        }
        estimates
            .into_rows()
            .zip(queries)
            .zip(&views)
            .map(|(((estimate, cost), q), (view, row))| {
                let estimate = estimate.into();
                let state = view.state;
                if !estimate.value.is_finite() {
                    return Err(DeploymentError::Estimate { state });
                }
                let probability = match q.action {
                    Some(a) => row
                        .probability(view, a, || Some(estimate.probability))
                        .ok_or(DeploymentError::Estimate { state })?,
                    None => 0.,
                };
                Ok((
                    PolicyEstimate {
                        value: estimate.value,
                        probability,
                    },
                    cost,
                ))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
