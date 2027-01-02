//! Use rules as recurrent dynamics with the same real transition as GameEnv.

use super::{_game, GameError, Model, PlanError, Position};
use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, Step};
use crate::model::{self, Input, Prediction, Transition};
use crate::search::Error;

#[cfg(test)]
mod _tests;

/// Expose a [`Game`] and its batched state evaluator as a recurrent [`Model`].
///
/// Use this for a [`super::OneStep`] sweep, a model horizon, or a controlled comparison with learned transitions from the same observations. Each handle stores the actual successor game, including any path history. Terminal utilities come from the game and never reach the evaluator. The evaluator supplies a value at every live state, including chance afterstates. Their probabilities come from the rules. Predictions are estimates, even when a solver supplies a proof. The recurrent tree does not merge equal keys.
///
/// For a like-for-like comparison with [`super::Planner`], use an unbounded utility range, no shared keys and [`crate::search::Config::afterstates`].
/// For packets larger than one enable [`crate::search::Config::limit_new_terminals`] on the rules search. A fresh recurrent prediction takes a single visit even when it discovers a terminal, so the surplus can change the next allocation.
/// Path-dependent exclusions are resolved before building each prediction, which can change the schedule compared with discovering them during routing.
#[derive(Clone, Debug)]
pub struct GameModel<E> {
    /// The same batched predictor used by the rules driver.
    pub evaluator: E,
    error: Option<PlanError>,
}

enum Child<G: Game> {
    Live(G),
    Terminal(G::Utility),
}

type Row<G> = Prediction<G, <G as Game>::Action, <G as Game>::Utility>;

impl<E> GameModel<E> {
    /// Keep ownership of the state evaluator across batches.
    pub fn new(evaluator: E) -> Self {
        Self {
            evaluator,
            error: None,
        }
    }

    fn predict<G: Game>(
        &mut self,
        states: Vec<Child<G>>,
        out: &mut Vec<Row<G>>,
    ) -> Result<(), PlanError>
    where
        E: Evaluator<G>,
    {
        let live = states
            .iter()
            .filter_map(|state| match state {
                Child::Live(s) => Some(s),
                Child::Terminal(_) => None,
            })
            .collect::<Vec<_>>();
        let mut replies = Vec::with_capacity(live.len());
        if !live.is_empty() {
            self.evaluator.evaluate(&live, &mut replies);
            if replies.len() != live.len() {
                return Err(PlanError::Search(Error::EvaluationCount));
            }
        }
        let mut predictions = replies.into_iter().enumerate();
        let mut legal = Vec::new();
        for state in states {
            let child = match state {
                Child::Terminal(value) => Prediction::Terminal(value),
                Child::Live(game) => {
                    let (index, row) = predictions
                        .next()
                        .ok_or(PlanError::Search(Error::EvaluationCount))?;
                    let _ = self.evaluator.take_proof(index);
                    make_row(game, row, &mut legal)?
                }
            };
            out.push(child);
        }
        Ok(())
    }
}

fn make_row<G: Game>(
    game: G,
    row: Evaluated<G::Action, G::Utility>,
    legal: &mut Vec<G::Action>,
) -> Result<Row<G>, PlanError> {
    let mut outcomes = Vec::new();
    if game.chance_outcomes(&mut outcomes) {
        outcomes.retain(|&(a, _)| !matches!(game.check_play(a), Step::Illegal));
        return Ok(Prediction::Chance {
            handle: game,
            value: row.value,
            outcomes,
        });
    }
    legal.clear();
    game.legal_actions(legal);
    let Evaluated {
        value,
        mut actions,
        mut priors,
    } = row;
    if actions.len() != priors.len() {
        return Err(PlanError::Search(Error::PriorCount));
    }
    if actions.len() != legal.len()
        || (actions != *legal && !legal.iter().all(|a| actions.contains(a)))
    {
        return Err(PlanError::Search(Error::InvalidActions));
    }
    // A path terminal remains a legal choice. Preserve the tie order from the evaluator.
    let mut kept = 0;
    for i in 0..actions.len() {
        let a = *actions.get(i).ok_or(PlanError::NoAction)?;
        if !matches!(game.check_play(a), Step::Illegal) {
            if kept != i {
                actions.swap(i, kept);
                priors.swap(i, kept);
            }
            kept += 1;
        }
    }
    if kept == 0 {
        return Err(PlanError::NoAction);
    }
    actions.truncate(kept);
    priors.truncate(kept);
    Ok(Prediction::Decision {
        value,
        player: game.to_move(),
        handle: game,
        actions,
        priors,
    })
}

impl<G: Game, E: Evaluator<G>> Model<G, G::Action> for GameModel<E> {
    type Handle = G;
    type Utility = G::Utility;
    fn initial(&mut self, observations: &[&Position<G>], out: &mut Vec<Row<G>>) {
        let states = observations
            .iter()
            .map(|obs| {
                let game = &obs.state;
                game.outcome()
                    .map_or_else(|| Child::Live(game.clone()), Child::Terminal)
            })
            .collect();
        self.error = self.predict(states, out).err();
    }

    fn incomplete_batch(&self) -> PlanError {
        self.error
            .unwrap_or(PlanError::Search(Error::EvaluationCount))
    }
}

impl<G: Game, E: Evaluator<G>> model::Evaluator<G, G::Action, G::Utility> for GameModel<E> {
    fn evaluate(
        &mut self,
        batch: &[&Input<G, G::Action>],
        out: &mut Vec<Transition<G, G::Action, G::Utility>>,
    ) {
        self.expand(batch.iter().map(|i| (&i.parent, i.action)), out);
    }

    fn evaluate_borrowed(
        &mut self,
        batch: &[Input<&G, G::Action>],
        out: &mut Vec<Transition<G, G::Action, G::Utility>>,
    ) {
        self.expand(batch.iter().map(|i| (i.parent, i.action)), out);
    }
}

impl<E> GameModel<E> {
    fn expand<'a, G: Game + 'a>(
        &mut self,
        batch: impl ExactSizeIterator<Item = (&'a G, G::Action)>,
        out: &mut Vec<Transition<G, G::Action, G::Utility>>,
    ) where
        E: Evaluator<G>,
    {
        let mut states = Vec::with_capacity(batch.len());
        let mut payments = Vec::with_capacity(batch.len());
        for (parent, action) in batch {
            let mut state = parent.clone();
            match _game::play(&mut state, action, false) {
                Ok((step, result)) => {
                    payments.push(step);
                    states.push(result.map_or(Child::Live(state), Child::Terminal));
                }
                Err(error) => {
                    self.error = Some(PlanError::Search(match error {
                        GameError::InvalidDiscount => Error::InvalidDiscount,
                        GameError::NonFinite => Error::NonFiniteValue,
                        _ => Error::IllegalAction,
                    }));
                    return;
                }
            }
        }
        let mut children = Vec::with_capacity(states.len());
        self.error = self.predict(states, &mut children).err();
        if self.error.is_none() {
            out.extend(
                payments
                    .into_iter()
                    .zip(children)
                    .map(|(step, child)| Transition {
                        reward: step.reward,
                        discount: step.discount,
                        child,
                    }),
            );
        }
    }
}
