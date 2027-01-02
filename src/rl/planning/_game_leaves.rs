//! Use a control policy, a critic or a second planner directly in a rules tree.

use super::{_scored, LeafEvaluator, Position, ScoreError, ScoreUse, Uniform};
use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, Utility};

#[cfg(test)]
mod _tests;

/// Adapt the same [`LeafEvaluator`] used by [`super::Scored`] to an ordinary [`Evaluator`]. Use it with [`super::Planner`] or the search drivers. A batch contains only live decisions. Fields the evaluator skips keep a uniform prior or zero value. [`Self::with_afterstates`] supplies a separate estimate at chance nodes. These predictions never certify a proof.
///
/// As for other state evaluators, the scorer sees [`Game::legal_actions`] in full, even when the caller later excludes some moves at the root. Predictions on a shared node must be valid on every path. Use [`crate::game::HistoryTree`] to filter forbidden actions before scoring a history-sensitive game. To condition on an observation mask at the initial root, use [`super::Scored`] around [`super::GameModel`].
///
/// ```
/// use arbolearn::game::Game;
/// use arbolearn::rl::planning::{GameLeaves, Nested, Planner, ScoreUse, Uniform};
///
/// fn nested<G: Game>() -> impl arbolearn::driver::Evaluator<G> {
///     let teacher = Planner::new(Uniform, 8);
///     GameLeaves::new(Nested::new(teacher, 17), ScoreUse::Both)
/// }
/// ```
pub struct GameLeaves<
    G: Game,
    C: LeafEvaluator<G, G::Action, G::Utility>,
    F = fn(&G) -> <G as Game>::Utility,
> {
    pub policy: C,
    pub fields: ScoreUse,
    afterstate: F,
    error: Option<ScoreError<C::Error>>,
    probabilities: Vec<f64>,
}

impl<G: Game, C: LeafEvaluator<G, G::Action, G::Utility>> GameLeaves<G, C> {
    pub fn new(policy: C, fields: ScoreUse) -> Self {
        Self {
            policy,
            fields,
            afterstate: |_| G::Utility::zero(),
            error: None,
            probabilities: Vec::new(),
        }
    }
}

impl<G, C, F> GameLeaves<G, C, F>
where
    G: Game,
    C: LeafEvaluator<G, G::Action, G::Utility>,
    F: FnMut(&G) -> G::Utility,
{
    /// Use the given value at chance states when the driver requests them. Outcome probabilities always come from the rules.
    pub fn with_afterstates<V: FnMut(&G) -> G::Utility>(self, value: V) -> GameLeaves<G, C, V> {
        GameLeaves {
            policy: self.policy,
            fields: self.fields,
            afterstate: value,
            error: self.error,
            probabilities: self.probabilities,
        }
    }

    /// The driver reports an evaluation count error for a failed decision batch. Inspect the original error before the next call. Row numbers refer to the compact batch of decisions.
    pub fn last_error(&self) -> Option<&ScoreError<C::Error>> {
        self.error.as_ref()
    }
}

impl<G, C, F> Evaluator<G> for GameLeaves<G, C, F>
where
    G: Game,
    C: LeafEvaluator<G, G::Action, G::Utility>,
    F: FnMut(&G) -> G::Utility,
{
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, G::Utility>>) {
        self.error = None;
        Uniform.evaluate(batch, out);
        let mut views = Vec::with_capacity(batch.len());
        let mut rows = Vec::with_capacity(batch.len());
        let mut outcomes = Vec::new();
        for (&state, row) in batch.iter().zip(out.iter_mut()) {
            outcomes.clear();
            if let Some(value) = state.outcome() {
                row.value = value;
            } else if state.chance_outcomes(&mut outcomes) {
                row.value = (self.afterstate)(state);
            } else {
                views.push(Position::<G>::new(
                    state.clone(),
                    std::mem::take(&mut row.actions),
                ));
                rows.push(row);
            }
        }
        let inputs = views.iter().map(|view| (view, view.state.to_move()));
        match _scored::evaluate(
            &mut self.policy,
            inputs,
            self.fields,
            &mut self.probabilities,
        ) {
            Ok(leaves) => {
                for (row, leaf) in rows.iter_mut().zip(leaves) {
                    if self.fields != ScoreUse::Prior
                        && let Some(value) = leaf.value
                    {
                        row.value = value;
                    }
                    if self.fields != ScoreUse::Value {
                        for (p, &weight) in row.priors.iter_mut().zip(leaf.priors.iter()) {
                            *p = weight as f32;
                        }
                    }
                }
                for (row, view) in rows.into_iter().zip(views) {
                    row.actions = view.actions;
                }
            }
            Err(error) => {
                self.error = Some(error);
                out.clear();
            }
        }
    }
}
