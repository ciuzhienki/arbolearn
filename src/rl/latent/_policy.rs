//! Act directly on the predictions that would initialize a latent tree.

use super::{Discrete, Error, Policy, Rng, State, Utility};
use crate::rl::{
    ActionQuery, BatchInput, BatchPolicy, Decision, PolicyEstimate, PolicyEvaluator,
    control::ActionProbability,
};
use crate::root::Selection;

type View<U> = Discrete<State<U>, usize>;

/// Take the largest legal logit before softmax rounding. Ties keep legal order.
#[derive(Default, Clone, Copy, Debug)]
pub struct Greedy;

/// Sample the root prior before search. Keep both the critic baseline and the probability used to collect the action. This snapshot can also be used for [`crate::rl::returns::reanalyze_vtrace`].
#[derive(Default, Clone, Copy, Debug)]
pub struct Prior;

impl<U: Utility> Policy<View<U>> for Greedy {
    type Action = usize;
    type Info = ();
    type Error = Error;

    fn act(&mut self, obs: &View<U>, _: &mut Rng) -> Result<Decision<usize>, Error> {
        let slot = obs.state.greedy_slot(&obs.actions)?;
        Ok(Decision::new(*obs.actions.get(slot).ok_or(Error::Action)?))
    }
}

impl<U: Utility> Policy<View<U>> for Prior {
    type Action = usize;
    type Info = PolicyEstimate<U>;
    type Error = Error;

    fn act(
        &mut self,
        obs: &View<U>,
        rng: &mut Rng,
    ) -> Result<Decision<usize, PolicyEstimate<U>>, Error> {
        let p = obs.state.policy(&obs.actions)?;
        let (slot, probability) = Selection::Sample
            .draw(p.iter().copied().map(f64::from), rng)
            .ok_or(Error::Action)?;
        Ok(Decision {
            action: *obs.actions.get(slot).ok_or(Error::Action)?,
            info: PolicyEstimate {
                value: obs.state.value(),
                probability,
            },
        })
    }
}

impl<U: Utility> BatchPolicy<View<U>> for Greedy {
    type Action = usize;
    type Info = ();
    type Error = Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View<U>>],
    ) -> Result<Vec<Decision<usize, ()>>, Error> {
        crate::rl::act_rows(self, inputs)
    }
}

impl<U: Utility> ActionProbability<View<U>, usize, ()> for Greedy {
    fn action_probability(
        &self,
        _: &View<U>,
        decision: &Decision<usize>,
        action: &usize,
    ) -> Option<f64> {
        Some(f64::from(decision.action == *action))
    }
}

impl<U: Utility> BatchPolicy<View<U>> for Prior {
    type Action = usize;
    type Info = PolicyEstimate<U>;
    type Error = Error;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View<U>>],
    ) -> Result<Vec<Decision<usize, PolicyEstimate<U>>>, Error> {
        crate::rl::act_rows(self, inputs)
    }
}

impl<U: Utility> ActionProbability<View<U>, usize, PolicyEstimate<U>> for Prior {
    fn action_probability(
        &self,
        obs: &View<U>,
        decision: &Decision<usize, PolicyEstimate<U>>,
        action: &usize,
    ) -> Option<f64> {
        if *action == decision.action {
            return Some(decision.info.probability);
        }
        match probability(obs, action, Selection::Sample) {
            Ok(p) => Some(p),
            Err(_) if !obs.actions.contains(action) => Some(0.),
            Err(_) => None,
        }
    }
}

fn probability<U: Utility>(
    obs: &View<U>,
    action: &usize,
    selection: Selection,
) -> Result<f64, Error> {
    let i = obs
        .actions
        .iter()
        .position(|x| x == action)
        .ok_or(Error::Action)?;
    if selection == Selection::Mode {
        return Ok(f64::from(i == obs.state.greedy_slot(&obs.actions)?));
    }
    let p = obs.state.policy(&obs.actions)?;
    selection
        .probability(p.iter().copied().map(f64::from), i)
        .ok_or(Error::Action)
}

fn estimates<U: Utility>(
    queries: &[ActionQuery<'_, View<U>, usize>],
    selection: Selection,
) -> Result<Vec<PolicyEstimate<U>>, Error> {
    queries
        .iter()
        .map(|query| {
            let obs = query.observation;
            let probability = match query.action {
                Some(a) => probability(obs, a, selection)?,
                None => 0.,
            };
            Ok(PolicyEstimate {
                value: obs.state.value(),
                probability,
            })
        })
        .collect()
}

impl<U: Utility> PolicyEvaluator<View<U>, usize, PolicyEstimate<U>> for Greedy {
    type Error = Error;
    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, View<U>, usize>],
    ) -> Result<Vec<PolicyEstimate<U>>, Error> {
        estimates(queries, Selection::Mode)
    }
}

impl<U: Utility> PolicyEvaluator<View<U>, usize, PolicyEstimate<U>> for Prior {
    type Error = Error;
    fn evaluate_policy(
        &mut self,
        queries: &[ActionQuery<'_, View<U>, usize>],
    ) -> Result<Vec<PolicyEstimate<U>>, Error> {
        estimates(queries, Selection::Sample)
    }
}
