//! Measure model work independently of the visit budget.

use super::{Model, PlanError};
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::rl::Discrete;

/// Requests submitted to a model, including calls that fail. A cached leaf revisited by search costs a visit but requires no new model prediction.
#[derive(Default, Debug, Copy, Clone, PartialEq, Eq)]
pub struct InferenceCounts {
    pub initial_batches: usize,
    pub initial_rows: usize,
    pub recurrent_batches: usize,
    pub recurrent_rows: usize,
}

/// Wrap any recurrent model or evaluator to count submitted batches and rows.
/// Handles and validation errors are passed through to the underlying model.
#[derive(Debug, Clone, Default)]
pub struct Measured<M> {
    pub inner: M,
    counts: InferenceCounts,
}

impl<M> Measured<M> {
    pub fn new(inner: M) -> Self {
        Self {
            inner,
            counts: InferenceCounts::default(),
        }
    }

    fn recurrent(&mut self, n: usize) {
        self.counts.recurrent_batches = self.counts.recurrent_batches.saturating_add(1);
        self.counts.recurrent_rows = self.counts.recurrent_rows.saturating_add(n);
    }

    pub fn counts(&self) -> InferenceCounts {
        self.counts
    }

    /// Read the current counts and start a fresh measurement.
    pub fn take_counts(&mut self) -> InferenceCounts {
        std::mem::take(&mut self.counts)
    }
}

impl<M: Evaluator<H, A, U>, H, A, U> Evaluator<H, A, U> for Measured<M> {
    fn evaluate(&mut self, batch: &[&Input<H, A>], out: &mut Vec<Transition<H, A, U>>) {
        self.recurrent(batch.len());
        self.inner.evaluate(batch, out);
    }

    fn evaluate_borrowed(&mut self, batch: &[Input<&H, A>], out: &mut Vec<Transition<H, A, U>>)
    where
        H: Clone,
        A: Copy,
    {
        self.recurrent(batch.len());
        self.inner.evaluate_borrowed(batch, out);
    }
}

impl<S, A, M: Model<S, A>> Model<S, A> for Measured<M> {
    type Handle = M::Handle;
    type Utility = M::Utility;

    fn initial(
        &mut self,
        observations: &[&Discrete<S, A>],
        out: &mut Vec<Prediction<Self::Handle, A, Self::Utility>>,
    ) {
        self.counts.initial_batches = self.counts.initial_batches.saturating_add(1);
        self.counts.initial_rows = self.counts.initial_rows.saturating_add(observations.len());
        self.inner.initial(observations, out);
    }

    fn incomplete_batch(&self) -> PlanError {
        self.inner.incomplete_batch()
    }

    fn release(&mut self, handle: Self::Handle) {
        self.inner.release(handle);
    }
}

#[test]
fn count_model_work_separately_from_visits() -> Result<(), PlanError> {
    use crate::rl::Policy;
    use crate::rl::planning::{ActionValues, OneStep, Planner};
    use crate::rng::Rng;
    use crate::search::Noise;

    let mut model = Measured::new(ActionValues::new(|s: &i32, a| f64::from(s + a)));
    let obs = Discrete::new(12, [1, 2]);
    let rows = OneStep::new(&mut model)
        .with_batch_limit(3)
        .values(&[&obs, &obs])?;
    assert_eq!(rows[0].greedy(), Some(2));
    assert_eq!(
        model.take_counts(),
        InferenceCounts {
            initial_batches: 1,
            initial_rows: 2,
            recurrent_batches: 2,
            recurrent_rows: 4,
        }
    );
    assert_eq!(model.counts(), InferenceCounts::default());
    let mut planner = Planner::new(model, 32);
    planner.spec.noise = Noise::Zero;
    assert_eq!(planner.recurrent().act(&obs, &mut Rng::new(42))?.action, 2);
    assert_eq!(planner.evaluator.counts().initial_rows, 1);
    assert_eq!(planner.evaluator.counts().recurrent_rows, 2);
    Ok(())
}
