//! A bandit or fixed action-value predictor as a one-level model.

use super::Model;
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::rl::Discrete;

/// Plan over the scalar scores of available actions. An action pays its full predicted return once and ends that branch. The estimate at the root is zero and the prior is uniform. No environment is copied or advanced.
///
/// With zero root noise, equal positive visit counts on every action and the default transform, the recommendation maximizes the scores up to rounding.
/// Ties follow search order. The improved policy still uses all the scores.
/// For an ordinary greedy decision alone, a direct scan is cheaper.
///
/// ```
/// use arbolearn::rl::{Discrete, Policy, control::QTable, planning::{ActionValues, Planner}};
/// use arbolearn::{rng::Rng, search::Noise};
///
/// let mut q = QTable::default();
/// q.set(3, 1, 2.0)?;
/// let model = ActionValues::new(|s: &u8, a: u8| q.value(s, &a));
/// let mut planner = Planner::new(model, 2);
/// planner.spec.noise = Noise::Zero;
/// let choice = planner.recurrent().act(&Discrete::new(3, [0, 1]), &mut Rng::new(42))?;
/// assert_eq!(choice.action, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ActionValues<F>(F);

impl<F> ActionValues<F> {
    pub fn new<S, A>(value: F) -> Self
    where
        F: FnMut(&S, A) -> f64,
    {
        Self(value)
    }
}

impl<S: Clone, A: Copy, F: FnMut(&S, A) -> f64> Model<S, A> for ActionValues<F> {
    type Handle = S;
    type Utility = f64;

    fn initial(&mut self, observations: &[&Discrete<S, A>], out: &mut Vec<Prediction<S, A, f64>>) {
        out.extend(observations.iter().map(|obs| Prediction::Decision {
            value: 0.0,
            handle: obs.state.clone(),
            player: 0,
            priors: vec![1.0; obs.actions.len()],
            actions: obs.actions.clone(),
        }));
    }
}

impl<S, A: Copy, F: FnMut(&S, A) -> f64> Evaluator<S, A, f64> for ActionValues<F> {
    fn evaluate(&mut self, batch: &[&Input<S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        out.extend(batch.iter().map(|i| self.branch(&i.parent, i.action)));
    }

    fn evaluate_borrowed(&mut self, batch: &[Input<&S, A>], out: &mut Vec<Transition<S, A, f64>>) {
        out.extend(batch.iter().map(|i| self.branch(i.parent, i.action)));
    }
}

impl<F> ActionValues<F> {
    fn branch<S, A>(&mut self, parent: &S, action: A) -> Transition<S, A, f64>
    where
        F: FnMut(&S, A) -> f64,
    {
        Transition {
            reward: (self.0)(parent, action),
            discount: 0.,
            child: Prediction::Terminal(0.),
        }
    }
}
