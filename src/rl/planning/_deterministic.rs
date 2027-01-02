//! Plan with a pure one-step simulator and an estimate at each leaf.

use super::{Model, PlanError};
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::rl::{Discrete, End, Step};
use crate::search::Error;

/// Single-agent planning from a state, a deterministic transition, and a value estimate.
///
/// The simulator must return the same result for the same state and action. If an action has multiple possible outcomes, use [`super::FiniteModel`] or supply a chance prediction in a [`Model`]. Every decision starts with uniform priors. The root uses the observed legal actions, and deeper nodes use the simulator's actions.
///
/// A terminal reward is final. A zero effective discount cuts the simulated branch, even if the real task continues. A truncation with a positive discount uses the final estimate once.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, Step, planning::{Deterministic, Planner}};
/// use arbolearn::rng::Rng;
/// use arbolearn::search::Noise;
///
/// let step = |s: &u32, gain: u32| -> Result<_, &'static str> {
///     let total = s.checked_add(gain).ok_or("overflow")?;
///     Ok(Step::terminal(Discrete::new(total, []), f64::from(total)))
/// };
/// let model = Deterministic::new(0.95, step, |_| 0.0)?;
/// let mut planner = Planner::new(model, 16);
/// planner.spec.noise = Noise::Zero;
/// let start = Discrete::new(5, [1, 3]);
/// let choice = planner.recurrent().act(&start, &mut Rng::new(7))?;
/// assert_eq!(choice.action, 3);
/// # Ok::<(), arbolearn::rl::planning::PlanError>(())
/// ```
pub struct Deterministic<T, V, E, const BATCHED: bool = false> {
    gamma: f64,
    step: T,
    estimate: V,
    error: Option<E>,
}

impl<T, V, E> Deterministic<T, V, E> {
    /// Multiply the task discount by `gamma` once on each simulated step.
    ///
    /// # Errors
    ///
    /// Requires a finite discount in `[0, 1]`.
    pub fn new<S, A>(gamma: f64, step: T, estimate: V) -> Result<Self, PlanError>
    where
        T: FnMut(&S, A) -> Result<Step<Discrete<S, A>>, E>,
        V: FnMut(&Discrete<S, A>) -> f64,
    {
        Self::build(gamma, step, estimate)
    }

    /// Simulate one batch of legal state-action pairs at a time. Return one
    /// step per input in the same order. Inputs borrow their parent handles.
    /// A [batch limit](super::Planner::with_batch_limit) can split these
    /// requests. Results must depend only on the state and action.
    ///
    /// For [options](crate::rl::options::Options::run_batch), use a fixed
    /// seed or derive one from each state and action. Include any remaining
    /// primitive horizon in the state. Return the collapsed step with the
    /// successor menu and use the same per-primitive `gamma` here.
    ///
    /// ```
    /// use arbolearn::model::Input;
    /// use arbolearn::rl::{Discrete, Step, planning::{Deterministic, OneStep}};
    /// let mut model = Deterministic::batched(0.5, |batch: &[Input<&u8, u8>]| {
    ///     Ok::<_, ()>(batch.iter().map(|row| {
    ///         Step::new(Discrete::new(*row.parent + row.action, [1, 2]), 1.)
    ///     }).collect())
    /// }, |obs| f64::from(obs.state))?;
    /// let root = Discrete::new(3, [1, 2]);
    /// let values = OneStep::new(&mut model).values(&[&root])?;
    /// assert_eq!(values[0].values, [(1, 3.), (2, 3.5)]);
    /// # Ok::<(), arbolearn::rl::planning::PlanError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires a finite discount in `[0, 1]`. During inference, a failed
    /// callback returns [`PlanError::Model`] and keeps its cause for
    /// [`Self::last_error`]. A wrong count returns [`Error::EvaluationCount`]
    /// before estimating any successors in that batch.
    pub fn batched<S, A>(
        gamma: f64,
        step: T,
        estimate: V,
    ) -> Result<Deterministic<T, V, E, true>, PlanError>
    where
        T: FnMut(&[Input<&S, A>]) -> Result<Vec<Step<Discrete<S, A>>>, E>,
        V: FnMut(&Discrete<S, A>) -> f64,
    {
        Deterministic::build(gamma, step, estimate)
    }
}

impl<T, V, E, const BATCHED: bool> Deterministic<T, V, E, BATCHED> {
    fn build(gamma: f64, step: T, estimate: V) -> Result<Self, PlanError> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(PlanError::Search(Error::InvalidDiscount));
        }
        Ok(Self {
            gamma,
            step,
            estimate,
            error: None,
        })
    }

    /// The simulator's cause after [`PlanError::Model`]. Cleared on the next initial inference.
    pub fn last_error(&self) -> Option<&E> {
        self.error.as_ref()
    }

    fn predict<S, A>(&mut self, obs: Discrete<S, A>) -> Prediction<S, A, f64>
    where
        V: FnMut(&Discrete<S, A>) -> f64,
    {
        Prediction::Decision {
            value: (self.estimate)(&obs),
            player: 0,
            handle: obs.state,
            priors: vec![1.0; obs.actions.len()],
            actions: obs.actions,
        }
    }

    fn transition<S, A>(&mut self, step: Step<Discrete<S, A>>) -> Transition<S, A, f64>
    where
        V: FnMut(&Discrete<S, A>) -> f64,
    {
        // Preserve malformed inputs for the engine's validation before estimating their successors.
        if step.raw_edge().check_edge((), ()).is_err() {
            return Transition {
                reward: step.reward,
                discount: step.discount,
                child: Prediction::Terminal(0.0),
            };
        }
        let edge = step.backup(self.gamma);
        Transition {
            reward: edge.reward,
            discount: edge.discount,
            child: if edge.discount == 0.0 {
                // In this fresh tree the remainder cannot affect any ancestor.
                Prediction::Terminal(0.0)
            } else if step.end == End::Truncated {
                Prediction::Terminal((self.estimate)(&step.observation))
            } else {
                self.predict(step.observation)
            },
        }
    }
}

impl<S: Clone, A: Copy, T, V, E, const BATCHED: bool> Model<S, A>
    for Deterministic<T, V, E, BATCHED>
where
    Self: Evaluator<S, A, f64>,
    V: FnMut(&Discrete<S, A>) -> f64,
{
    type Handle = S;
    type Utility = f64;

    fn initial(&mut self, observations: &[&Discrete<S, A>], out: &mut Vec<Prediction<S, A, f64>>) {
        self.error = None;
        out.extend(observations.iter().map(|&obs| self.predict(obs.clone())));
    }

    fn incomplete_batch(&self) -> PlanError {
        if BATCHED && self.error.is_none() {
            PlanError::Search(Error::EvaluationCount)
        } else {
            PlanError::Model
        }
    }
}

impl<S, A: Copy, T, V, E> Evaluator<S, A, f64> for Deterministic<T, V, E>
where
    T: FnMut(&S, A) -> Result<Step<Discrete<S, A>>, E>,
    V: FnMut(&Discrete<S, A>) -> f64,
{
    fn evaluate(&mut self, batch: &[&Input<S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        self.expand(batch.iter().map(|i| (&i.parent, i.action)), out);
    }

    fn evaluate_borrowed(&mut self, batch: &[Input<&S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        self.expand(batch.iter().map(|i| (i.parent, i.action)), out);
    }
}

impl<T, V, E> Deterministic<T, V, E> {
    fn expand<'a, S: 'a, A>(
        &mut self,
        inputs: impl Iterator<Item = (&'a S, A)>,
        out: &mut Vec<Transition<S, A, f64>>,
    ) where
        T: FnMut(&S, A) -> Result<Step<Discrete<S, A>>, E>,
        V: FnMut(&Discrete<S, A>) -> f64,
    {
        for (parent, action) in inputs {
            let step = match (self.step)(parent, action) {
                Ok(step) => step,
                Err(error) => {
                    self.error = Some(error);
                    return;
                }
            };
            out.push(self.transition(step));
        }
    }
}

impl<S: Clone, A: Copy, T, V, E> Evaluator<S, A, f64> for Deterministic<T, V, E, true>
where
    T: FnMut(&[Input<&S, A>]) -> Result<Vec<Step<Discrete<S, A>>>, E>,
    V: FnMut(&Discrete<S, A>) -> f64,
{
    fn evaluate(&mut self, batch: &[&Input<S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        let mut inputs = batch.iter().map(|item| Input {
            parent: &item.parent,
            action: item.action,
        });
        if batch.len() == 1 {
            self.evaluate_borrowed(inputs.next().as_slice(), out);
        } else {
            self.evaluate_borrowed(&inputs.collect::<Vec<_>>(), out);
        }
    }

    fn evaluate_borrowed(&mut self, batch: &[Input<&S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        if batch.is_empty() {
            return;
        }
        let rows = match (self.step)(batch) {
            Ok(rows) if rows.len() == batch.len() => rows,
            Ok(_) => return,
            Err(error) => {
                self.error = Some(error);
                return;
            }
        };
        out.extend(rows.into_iter().map(|step| self.transition(step)));
    }
}

#[cfg(test)]
mod _batch;
#[cfg(test)]
mod _tests;
