//! Use the same potential-based reward transformation as a real trajectory.

use super::{Discrete, Model, PlanError};
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::utility::Utility;

/// Recenter a model's rewards and predictions without changing a backed-up path except for the potential at its start. This includes chance afterstates. A terminal with no handle keeps its payoff and has potential zero.
///
/// Use a fixed finite function of a handle, in the same player coordinates as the predictions. At each decision all action values shift by the same amount, up to rounding. A search rule that uses absolute scores, or a close numerical tie, can still allocate visits differently. For real interactions see [`crate::rl::EnvExt::shape_reward`].
#[derive(Clone, Debug)]
pub struct PotentialModel<M, F> {
    pub inner: M,
    potential: F,
}

impl<M, F> PotentialModel<M, F> {
    pub fn new<H, A, U: Utility>(inner: M, potential: F) -> Self
    where
        M: Evaluator<H, A, U>,
        F: Fn(&H) -> U,
    {
        Self { inner, potential }
    }

    fn shift<H, A, U: Utility>(&self, child: &mut Prediction<H, A, U>) -> U
    where
        F: Fn(&H) -> U,
    {
        match child {
            Prediction::Decision { handle, value, .. }
            | Prediction::Chance { handle, value, .. } => {
                let phi = (self.potential)(handle);
                *value = value.plus_scaled(phi, -1.);
                phi
            }
            Prediction::Terminal(_) => U::zero(),
        }
    }

    fn adjust<'a, H: 'a, A, U: Utility>(
        &self,
        parents: impl Iterator<Item = &'a H>,
        out: &mut [Transition<H, A, U>],
    ) where
        F: Fn(&H) -> U,
    {
        for (parent, step) in parents.zip(out) {
            let current = (self.potential)(parent);
            let next = self.shift(&mut step.child);
            step.reward = step.backup().td_error(current, next);
        }
    }
}

impl<H, A, U: Utility, M: Evaluator<H, A, U>, F: Fn(&H) -> U> Evaluator<H, A, U>
    for PotentialModel<M, F>
{
    fn evaluate(&mut self, batch: &[&Input<H, A>], out: &mut Vec<Transition<H, A, U>>) {
        self.inner.evaluate(batch, out);
        self.adjust(batch.iter().map(|i| &i.parent), out);
    }

    fn evaluate_borrowed(&mut self, batch: &[Input<&H, A>], out: &mut Vec<Transition<H, A, U>>)
    where
        H: Clone,
        A: Copy,
    {
        self.inner.evaluate_borrowed(batch, out);
        self.adjust(batch.iter().map(|i| i.parent), out);
    }
}

impl<S, A, M: Model<S, A>, F: Fn(&M::Handle) -> M::Utility> Model<S, A> for PotentialModel<M, F> {
    type Handle = M::Handle;
    type Utility = M::Utility;

    fn initial(
        &mut self,
        observations: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Self::Handle, A, Self::Utility>>,
    ) {
        self.inner.initial(observations, out);
        for root in out {
            self.shift(root);
        }
    }

    fn incomplete_batch(&self) -> PlanError {
        self.inner.incomplete_batch()
    }

    fn release(&mut self, handle: Self::Handle) {
        self.inner.release(handle);
    }
}

#[cfg(test)]
mod _tests;
