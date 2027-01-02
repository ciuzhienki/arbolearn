//! Turn frozen forward-view lambda returns into ordinary search edges.

use super::{Discrete, Model, PlanError};
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::rl::returns::{self, Lambda};
use crate::utility::Utility;

/// Use a frozen model's estimates to bootstrap at every decision on a search path. Every first-visit action value is unchanged up to rounding. Deeper returns retain a factor of lambda per intervening decision, in addition to the task discounts.
///
/// Applies [`Lambda::edge`] only on arrival at a decision. Chance afterstates do not consume a step. Terminal payoffs are final. The transformation preserves all model handles and actions. A search can still expand below edges with zero weight and update its allocation statistics. Use [`super::OneStep`] for just the first backup of each action.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, Step, planning::{Deterministic, LambdaModel, Planner}};
/// use arbolearn::rng::Rng;
/// use arbolearn::search::Noise;
/// let model = Deterministic::new(
///     0.9,
///     |s: &i32, a| Ok::<_, ()>(Step::new(Discrete::new(s + a, [-1, 1]), 0.)),
///     |obs| f64::from(obs.state),
/// )?;
/// let mut planner = Planner::new(LambdaModel::new(model, 0.5)?, 8);
/// planner.spec.noise = Noise::Zero;
/// let obs = Discrete::new(0, [-1, 1]);
/// assert_eq!(planner.recurrent().act(&obs, &mut Rng::new(5))?.action, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct LambdaModel<M> {
    pub inner: M,
    trace: Lambda,
}

impl<M> LambdaModel<M> {
    /// # Errors
    ///
    /// Requires a finite weight between zero and one.
    pub fn new(inner: M, lambda: f64) -> Result<Self, returns::Error> {
        Ok(Self {
            inner,
            trace: Lambda::new(lambda)?,
        })
    }
}

impl<H, A, U: Utility, M: Evaluator<H, A, U>> Evaluator<H, A, U> for LambdaModel<M> {
    fn evaluate(&mut self, batch: &[&Input<H, A>], out: &mut Vec<Transition<H, A, U>>) {
        self.inner.evaluate(batch, out);
        self.adjust(out);
    }

    fn evaluate_borrowed(&mut self, batch: &[Input<&H, A>], out: &mut Vec<Transition<H, A, U>>)
    where
        H: Clone,
        A: Copy,
    {
        self.inner.evaluate_borrowed(batch, out);
        self.adjust(out);
    }
}

impl<M> LambdaModel<M> {
    fn adjust<H, A, U: Utility>(&self, out: &mut [Transition<H, A, U>]) {
        if self.trace.weight() == 1. {
            return;
        }
        for step in out {
            adjust(step, || Some(self.trace));
        }
    }
}

// Never let a smaller discount mask a malformed prediction. Look
// up the path only for a new decision that can use a bootstrap.
pub(super) fn adjust<H, A, U: Utility>(
    step: &mut Transition<H, A, U>,
    trace: impl FnOnce() -> Option<Lambda>,
) {
    if let Prediction::Decision { value, .. } = &step.child
        && (0.0..=1.).contains(&step.discount)
        && let Some(trace) = trace()
    {
        let edge = trace.edge(step.backup(), *value);
        step.reward = edge.reward;
        step.discount = edge.discount;
    }
}

impl<S, A, M: Model<S, A>> Model<S, A> for LambdaModel<M> {
    type Handle = M::Handle;
    type Utility = M::Utility;

    fn initial(
        &mut self,
        observations: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Self::Handle, A, Self::Utility>>,
    ) {
        self.inner.initial(observations, out);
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
