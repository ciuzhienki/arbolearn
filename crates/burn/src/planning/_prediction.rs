//! Map neural outputs back to game actions and fixed player coordinates.

use super::{Encoding, Error, Prediction};
use crate::_network::append;
use arbolearn::driver::{Evaluated, Evaluator};
use arbolearn::game::{Game, Utility};
use arbolearn::rl::planning::{Leaf, LeafEvaluator, ScoreError};

type Evaluation<G> = Evaluated<<G as Game>::Action, <G as Game>::Utility>;

fn utility<U: Utility>(scores: &[f32]) -> Result<U, Error> {
    if scores.len() != usize::from(U::PLAYERS) || scores.is_empty() {
        return Err(Error::Output);
    }
    Ok(U::from_estimates(|p| {
        scores.get(usize::from(p)).copied().map_or(0., f64::from)
    }))
}

fn priors<C: Encoding>(
    state: &C::State,
    actions: &[<C::State as Game>::Action],
    encoding: &C,
    logits: &[f32],
) -> Result<Vec<f32>, Error> {
    let mut used = vec![false; logits.len()];
    let mut scores = Vec::with_capacity(actions.len());
    for &action in actions {
        let slot = encoding.slot(state, action);
        let available = used.get_mut(slot).ok_or(Error::ActionSlot)?;
        if std::mem::replace(available, true) {
            return Err(Error::DuplicateSlot);
        }
        scores.push(*logits.get(slot).ok_or(Error::ActionSlot)?);
    }
    arbolearn::root::softmax_priors(&mut scores).map_err(arbolearn::rl::control::Error::from)?;
    Ok(scores)
}

/// Use an indexed policy and value network directly in a recurrent tree. The model supplies feature handles and legal slots. The value head supplies one coordinate per player, using the same fixed-sum projection as game inference.
impl<S: AsRef<[f32]>, M, U: Utility> LeafEvaluator<S, usize, U> for Prediction<M, ()> {
    type Error = Error;

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, S, usize, U>],
    ) -> Result<(), ScoreError<Error>> {
        if batch.is_empty() {
            return Ok(());
        }
        if self.head.outputs != self.actions + usize::from(U::PLAYERS) {
            return Err(Error::Output.into());
        }
        let scores = self
            .head
            .features(batch.iter().map(|leaf| Ok(&leaf.observation.state)))?;
        for (leaf, row) in batch.iter_mut().zip(scores.chunks_exact(self.head.outputs)) {
            let (logits, values) = row.split_at_checked(self.actions).ok_or(Error::Output)?;
            crate::_network::write_probabilities(logits, &leaf.observation.actions, leaf.priors)?;
            leaf.value = Some(utility(values)?);
        }
        Ok(())
    }
}

impl<M, C: Encoding> Prediction<M, C> {
    /// Error from the last call through [`Evaluator`]. A successful call clears it. On failure the evaluator emits no rows, so the driver reports [`arbolearn::search::Error::EvaluationCount`]. Use [`Self::predict`] to get the error directly.
    pub fn last_error(&self) -> Option<Error> {
        self.error
    }

    /// Evaluate all states in order, optionally using [fixed batches](Self::with_batch_size). Priors use the legal order. A terminal bypasses the encoder and gets its exact payoff, and a chance state gets the weights from the game's chance distribution.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed features, model output, or action slots.
    pub fn predict(&self, states: &[&C::State]) -> Result<Vec<Evaluation<C::State>>, Error> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let inputs = self.head.inputs;
        let mut data = Vec::new();
        let mut outcomes = Vec::with_capacity(states.len());
        for state in states {
            let outcome = state.outcome();
            if outcome.is_none() {
                append(&self.encoding.features(state), inputs, &mut data)?;
            }
            outcomes.push(outcome);
        }
        let scores = if data.is_empty() {
            Vec::new()
        } else {
            self.head.scores(data)?
        };
        let mut scores = scores.chunks_exact(self.head.outputs);
        let mut result = Vec::with_capacity(states.len());
        let mut chance = Vec::new();
        for (&state, outcome) in states.iter().zip(outcomes) {
            if let Some(value) = outcome {
                result.push(Evaluated {
                    value,
                    actions: Vec::new(),
                    priors: Vec::new(),
                });
                continue;
            }
            let row = scores.next().ok_or(Error::Output)?;
            let (logits, values) = row.split_at_checked(self.actions).ok_or(Error::Output)?;
            let mut actions = Vec::new();
            chance.clear();
            let stochastic = state.chance_outcomes(&mut chance);
            let value = if self.mover {
                let [score] = values else {
                    return Err(Error::Output);
                };
                let player = if stochastic { 0 } else { state.to_move() };
                if player >= 2 {
                    return Err(Error::Observation);
                }
                <<C::State as Game>::Utility as Utility>::from_coordinates(|p| {
                    if p == player {
                        f64::from(*score)
                    } else {
                        -f64::from(*score)
                    }
                })
            } else {
                utility(values)?
            };
            let priors = if stochastic {
                let max = chance.iter().map(|&(_, p)| p).fold(0.0, f64::max);
                if max <= 0.0 || chance.iter().any(|&(_, p)| !p.is_finite() || p < 0.0) {
                    return Err(Error::Chance);
                }
                let total = chance.iter().map(|&(_, p)| p / max).sum::<f64>();
                actions.extend(chance.iter().map(|&(a, _)| a));
                chance
                    .iter()
                    .map(|&(_, p)| (p / max / total) as f32)
                    .collect()
            } else {
                state.legal_actions(&mut actions);
                priors(state, &actions, &self.encoding, logits)?
            };
            result.push(Evaluated {
                value,
                actions,
                priors,
            });
        }
        Ok(result)
    }
}

impl<G: Game, M, C: Encoding<State = G>> Evaluator<G> for Prediction<M, C> {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluation<G>>) {
        match self.predict(batch) {
            Ok(rows) => {
                self.error = None;
                out.extend(rows);
            }
            Err(error) => {
                self.error = Some(error);
            }
        }
    }
}
