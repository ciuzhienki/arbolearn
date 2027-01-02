//! Use a categorical proposal without drawing a reduced action set.

use super::{_inference::Batch, Error, Prediction, Proposal, check_step, predict};
use crate::model::{Evaluator, Input, Prediction as Node, Transition};
use crate::rl::{
    Discrete, Step,
    planning::{Model, PlanError},
    returns::Lambda,
};
use crate::sampled;

/// A deterministic simulator guided by a batched actor and critic. Use with [`crate::rl::planning::Planner::recurrent`].
///
/// Each legal action appears once. [`Proposal::predict`] supplies nonnegative weights in the order of [`Discrete::actions`] and one state value. The search uses the weights as priors. It never calls [`Proposal::draw`]. A frozen categorical actor can thus guide either a complete decision or a sampled [`super::Candidates`] menu.
///
/// Use an exact step function returning the same observation and list of legal actions as the task. A live time limit still needs the final estimate. Terminals and zero discounts skip prediction altogether.
pub struct Enumerated<T, M, D, P> {
    pub step: T,
    pub model: M,
    pub gamma: f64,
    pub lambda: f64,
    error: Option<Error<D, P>>,
}

impl<T, M, D, P> Enumerated<T, M, D, P> {
    /// Start with undiscounted returns and full backups. The simulator receives the state and the physical action.
    pub fn new<S, A>(step: T, model: M) -> Self
    where
        M: Proposal<Discrete<S, A>, Action = A, Parameters = Vec<f64>, Error = P>,
        T: FnMut(&S, A) -> Result<Step<Discrete<S, A>>, D>,
    {
        Self {
            step,
            model,
            gamma: 1.,
            lambda: 1.,
            error: None,
        }
    }

    /// The original cause when the planner returns [`PlanError::Model`]. A new initial inference clears it.
    pub fn last_error(&self) -> Option<&Error<D, P>> {
        self.error.as_ref()
    }

    fn decision<S, A>(
        obs: Discrete<S, A>,
        prediction: Prediction<Vec<f64>>,
    ) -> Result<Node<S, A, f64>, Error<D, P>> {
        let Prediction { policy, value } = prediction;
        if policy.len() != obs.actions.len() {
            return Err(sampled::Error::InconsistentInformation.into());
        }
        let max = crate::rl::planning::_scored::peak(&policy).ok_or(Error::InvalidWeight)?;
        // Rescale before narrowing, including when all masses are much smaller than an f32.
        let priors = policy.into_iter().map(|p| (p / max) as f32).collect();
        Ok(Node::Decision {
            value,
            player: 0,
            handle: obs.state,
            actions: obs.actions,
            priors,
        })
    }

    fn trace(&self) -> Result<Lambda, Error<D, P>> {
        if !(0.0..=1.).contains(&self.gamma) {
            return Err(sampled::Error::InvalidDiscount.into());
        }
        Lambda::new(self.lambda).map_err(|_| Error::InvalidLambda)
    }
}

impl<S: Clone, A: Copy, T, M, D, P> Model<S, A> for Enumerated<T, M, D, P>
where
    M: Proposal<Discrete<S, A>, Action = A, Parameters = Vec<f64>, Error = P>,
    T: FnMut(&S, A) -> Result<Step<Discrete<S, A>>, D>,
{
    type Handle = S;
    type Utility = f64;

    fn initial(&mut self, observations: &[&Discrete<S, A>], out: &mut Vec<Node<S, A, f64>>) {
        self.error = (|| {
            self.trace()?;
            let mut batch = Vec::with_capacity(observations.len());
            predict(&mut self.model, observations, &mut batch)?;
            for (&obs, prediction) in observations.iter().zip(batch) {
                out.push(Self::decision(obs.clone(), prediction)?);
            }
            Ok(())
        })()
        .err();
    }

    fn incomplete_batch(&self) -> PlanError {
        PlanError::Model
    }
}

impl<S, A: Copy, T, M, D, P> Evaluator<S, A, f64> for Enumerated<T, M, D, P>
where
    M: Proposal<Discrete<S, A>, Action = A, Parameters = Vec<f64>, Error = P>,
    T: FnMut(&S, A) -> Result<Step<Discrete<S, A>>, D>,
{
    fn evaluate(&mut self, inputs: &[&Input<S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        self.expand(inputs.iter().map(|i| (&i.parent, i.action)), out);
    }

    fn evaluate_borrowed(&mut self, inputs: &[Input<&S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        self.expand(inputs.iter().map(|i| (i.parent, i.action)), out);
    }
}

impl<T, M, D, P> Enumerated<T, M, D, P> {
    fn expand<'a, S: 'a, A>(
        &mut self,
        inputs: impl ExactSizeIterator<Item = (&'a S, A)>,
        out: &mut Vec<Transition<S, A, f64>>,
    ) where
        M: Proposal<Discrete<S, A>, Action = A, Parameters = Vec<f64>, Error = P>,
        T: FnMut(&S, A) -> Result<Step<Discrete<S, A>>, D>,
    {
        let result = (|| {
            let trace = self.trace()?;
            let mut steps = Vec::with_capacity(inputs.len());
            for (parent, action) in inputs {
                let step = (self.step)(parent, action).map_err(Error::Dynamics)?;
                check_step(&step)?;
                steps.push((step, ()));
            }
            Batch::new(steps, self.gamma, &mut self.model)?.resolve(
                trace,
                out,
                |s, (), prediction| Self::decision(s, prediction),
            )
        })();
        if let Err(error) = result {
            self.error = Some(error);
        }
    }
}

#[cfg(test)]
mod _tests;
