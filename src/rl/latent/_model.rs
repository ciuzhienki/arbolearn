//! Adapt the frozen model to the standard recurrent interface.

use super::{Discrete, Error, State, Utility, Weights};
use crate::model::{Evaluator, Input, Prediction, Transition};
use crate::rl::planning::{Leaf, LeafEvaluator, Model, PlanError, ScoreError};

/// MCTS with a learned reward, continuation and utility vector.
/// Real actors and action masks override predictions. Imagined states
/// in scalar models have one actor and all actions. Multiplayer models
/// predict their own action set and actor. Limit the search depth when
/// their errors accumulate.
#[derive(Clone, Debug)]
pub struct Dynamics<U = f64> {
    weights: Weights<U>,
    gamma: f64,
    error: Option<Error>,
}

impl<U: Utility> Weights<U> {
    /// Use the same state with `OneStep` or `Planner::recurrent`.
    ///
    /// # Errors
    ///
    /// Requires a finite discount from zero to one.
    pub fn model(&self, gamma: f64) -> Result<Dynamics<U>, Error> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(Error::Discount);
        }
        Ok(Dynamics {
            weights: self.clone(),
            gamma,
            error: None,
        })
    }
}

impl<U: Utility> Dynamics<U> {
    pub fn last_error(&self) -> Option<Error> {
        self.error
    }

    fn prediction(
        &self,
        state: State<U>,
        actions: Vec<usize>,
    ) -> Result<Prediction<State<U>, usize, U>, Error> {
        if !self.weights.owns(&state) {
            return Err(Error::Snapshot);
        }
        Ok(Prediction::Decision {
            player: state.player(),
            priors: state.policy(&actions)?,
            value: state.value(),
            handle: state,
            actions,
        })
    }

    fn step(
        &self,
        input: &Input<State<U>, usize>,
    ) -> Result<Transition<State<U>, usize, U>, Error> {
        if !self.weights.owns(&input.parent) {
            return Err(Error::Snapshot);
        }
        let (reward, continuation) = input.parent.outcome(input.action)?;
        let discount = self.gamma * continuation;
        let child = if discount == 0. {
            Prediction::Terminal(U::zero())
        } else {
            let next = self.weights.imagine(&input.parent, input.action)?;
            let actions = next.predicted_actions();
            self.prediction(next, actions)?
        };
        Ok(Transition {
            reward,
            discount,
            child,
        })
    }
}

impl<U: Utility> Model<State<U>, usize> for Dynamics<U> {
    type Handle = State<U>;
    type Utility = U;

    fn initial(
        &mut self,
        observations: &[&Discrete<State<U>, usize>],
        out: &mut Vec<Prediction<State<U>, usize, U>>,
    ) {
        self.error = None;
        for obs in observations {
            match self.prediction(obs.state.clone(), obs.actions.clone()) {
                Ok(row) => out.push(row),
                Err(e) => {
                    self.error = Some(e);
                    break;
                }
            }
        }
    }

    fn incomplete_batch(&self) -> PlanError {
        PlanError::Model
    }
}

impl<U: Utility> Evaluator<State<U>, usize, U> for Dynamics<U> {
    fn evaluate(
        &mut self,
        batch: &[&Input<State<U>, usize>],
        out: &mut Vec<Transition<State<U>, usize, U>>,
    ) {
        for input in batch {
            match self.step(input) {
                Ok(row) => out.push(row),
                Err(e) => {
                    self.error = Some(e);
                    break;
                }
            }
        }
    }
}

fn leaves<U: Utility>(
    batch: &mut [Leaf<'_, State<U>, usize, U>],
    greedy: bool,
) -> Result<(), ScoreError<Error>> {
    for leaf in batch {
        let state = &leaf.observation.state;
        let legal = &leaf.observation.actions;
        if legal.len() != leaf.priors.len() {
            return Err(Error::Dimensions.into());
        }
        if greedy {
            let best = state.greedy_slot(legal)?;
            leaf.priors.fill(0.);
            *leaf.priors.get_mut(best).ok_or(Error::Action)? = 1.;
        } else {
            for (out, probability) in leaf.priors.iter_mut().zip(state.policy(legal)?) {
                *out = f64::from(probability);
            }
        }
        leaf.value = Some(state.value());
    }
    Ok(())
}

impl<U: Utility> LeafEvaluator<State<U>, usize, U> for super::Prior {
    type Error = Error;

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, State<U>, usize, U>],
    ) -> Result<(), ScoreError<Error>> {
        leaves(batch, false)
    }
}

impl<U: Utility> LeafEvaluator<State<U>, usize, U> for super::Greedy {
    type Error = Error;

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, State<U>, usize, U>],
    ) -> Result<(), ScoreError<Error>> {
        leaves(batch, true)
    }
}
