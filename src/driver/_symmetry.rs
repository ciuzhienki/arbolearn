//! Average estimates in the original decision's coordinates before expansion.

use super::{Evaluated, Evaluator};
use crate::game::{Game, Utility};
use crate::rng::WeightScale;
use crate::root::{self, Error};

/// A change of representation preserving the rules, player coordinates, outcomes, and rewards of a game. The caller must ensure that each legal action in the original state maps to a distinct legal action in the transformed state.
pub trait Symmetry<G: Game> {
    /// Transform the complete state, including any history needed for play.
    fn transform(&self, state: &G) -> G;

    /// Map an action from the original state into the transformed state.
    fn transform_action(&self, state: &G, action: G::Action) -> G::Action;
}

type Row<G> = Evaluated<<G as Game>::Action, <G as Game>::Utility>;

/// Evaluate several representations of each state in one batch. Supply views in the desired order, including the identity if appropriate. The callback receives all views of the first state, then all views of the next. It may split the work into smaller device batches.
///
/// For each decision, align priors by action, normalize each distribution separately, and average probabilities in the original legal order. All-zero weights represent a uniform prior.
///
/// Each player's mean value rounds once, so reordering the same predictions preserves that value. The original game supplies chance probabilities and terminal payoffs. The search counts all views together as one leaf evaluation. Averaging creates no proof.
///
/// # Errors
///
/// Propagates prediction errors. Rejects an empty set of views, mismatched row counts, missing or repeated decision actions, invalid weights, and non-finite estimates for live states. Returns no partial output.
pub fn evaluate_symmetries<G, S, E>(
    states: &[&G],
    views: &[S],
    predict: impl FnOnce(&[&G]) -> Result<Vec<Row<G>>, E>,
) -> Result<Vec<Row<G>>, E>
where
    G: Game,
    S: Symmetry<G>,
    E: From<Error>,
{
    if views.is_empty() {
        return Err(Error::Dimensions.into());
    }
    if states.is_empty() {
        return Ok(Vec::new());
    }
    let count = states
        .len()
        .checked_mul(views.len())
        .ok_or(Error::Dimensions)?;
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(count)
        .map_err(|_| Error::Dimensions)?;
    for &state in states {
        inputs.extend(views.iter().map(|view| view.transform(state)));
    }
    let rows = predict(&inputs.iter().collect::<Vec<_>>())?;
    if rows.len() != count {
        return Err(Error::Dimensions.into());
    }
    let mut scratch = Scratch::default();
    states
        .iter()
        .zip(rows.chunks_exact(views.len()))
        .map(|(&state, group)| scratch.merge(state, views, group).map_err(E::from))
        .collect()
}

#[derive(Default)]
struct Scratch {
    sums: Vec<f64>,
    used: Vec<bool>,
}

impl Scratch {
    fn merge<G: Game>(
        &mut self,
        state: &G,
        views: &[impl Symmetry<G>],
        rows: &[Row<G>],
    ) -> Result<Row<G>, Error> {
        if let Some(value) = state.outcome() {
            if !root::finite(value) {
                return Err(Error::NonFinite);
            }
            return Ok(Evaluated {
                value,
                actions: Vec::new(),
                priors: Vec::new(),
            });
        }
        if rows.iter().any(|r| !root::finite(r.value)) {
            return Err(Error::NonFinite);
        }
        let value = G::Utility::from_coordinates(|p| root::Samples::mean(rows, |r| r.value.of(p)));
        let mut chance = Vec::new();
        if state.chance_outcomes(&mut chance) {
            let (actions, weights): (Vec<_>, Vec<_>) = chance.into_iter().unzip();
            return Ok(Evaluated {
                value,
                actions,
                priors: probabilities(&weights)?,
            });
        }
        let mut actions = Vec::new();
        state.legal_actions(&mut actions);
        let n = actions.len();
        if n == 0 {
            return Err(Error::NoDecision);
        }
        self.sums.clear();
        self.sums.resize(n, 0.);
        self.used.resize(n, false);
        for (view, row) in views.iter().zip(rows) {
            if row.actions.len() != n || row.priors.len() != n {
                return Err(Error::Dimensions);
            }
            self.used.fill(false);
            let total = row.priors.iter().copied().map(f64::from).sum::<f64>();
            for (&action, sum) in actions.iter().zip(&mut self.sums) {
                let target = view.transform_action(state, action);
                let i = row
                    .actions
                    .iter()
                    .position(|&a| a == target)
                    .ok_or(Error::Dimensions)?;
                let used = self.used.get_mut(i).ok_or(Error::Dimensions)?;
                if std::mem::replace(used, true) {
                    return Err(Error::Dimensions);
                }
                let weight = f64::from(*row.priors.get(i).ok_or(Error::Dimensions)?);
                if !weight.is_finite() || weight < 0. {
                    return Err(Error::InvalidRule);
                }
                *sum += if total == 0. {
                    1. / n as f64
                } else {
                    weight / total
                };
            }
        }
        let count = views.len() as f64;
        let priors = self.sums.iter().map(|&w| (w / count) as f32).collect();
        Ok(Evaluated {
            value,
            actions,
            priors,
        })
    }
}

fn probabilities(weights: &[f64]) -> Result<Vec<f32>, Error> {
    if let Some(scale) = WeightScale::new(weights.iter().copied()) {
        return Ok(weights
            .iter()
            .map(|&w| scale.probability(w) as f32)
            .collect());
    }
    if !weights.is_empty() && weights.iter().all(|&w| w == 0.) {
        return Ok(vec![1. / weights.len() as f32; weights.len()]);
    }
    Err(Error::InvalidRule)
}

/// Apply [symmetry averaging](evaluate_symmetries) inside any search driver. The wrapper discards proofs from the inner evaluator because an averaged prediction cannot certify a move.
///
/// Call [`Self::predict`] to get a specific error. Through [`Evaluator`], an invalid batch produces no estimates, so the driver reports an [evaluation count error](crate::search::Error::EvaluationCount).
#[derive(Clone, Debug)]
pub struct SymmetryEvaluator<E, S> {
    pub evaluator: E,
    pub views: Vec<S>,
}

impl<E, S> SymmetryEvaluator<E, S> {
    pub fn new(evaluator: E, views: impl Into<Vec<S>>) -> Self {
        Self {
            evaluator,
            views: views.into(),
        }
    }

    /// Run one batch and return estimates in the original legal action order.
    ///
    /// # Errors
    ///
    /// See [`evaluate_symmetries`]. The inner evaluator must return one estimate for every transformed state.
    pub fn predict<G: Game>(&mut self, states: &[&G]) -> Result<Vec<Row<G>>, Error>
    where
        E: Evaluator<G>,
        S: Symmetry<G>,
    {
        evaluate_symmetries(states, &self.views, |batch| {
            let mut rows = Vec::with_capacity(batch.len());
            self.evaluator.evaluate(batch, &mut rows);
            if rows.len() == batch.len() {
                for i in 0..batch.len() {
                    let _ = self.evaluator.take_proof(i);
                }
            }
            Ok(rows)
        })
    }
}

impl<G: Game, E: Evaluator<G>, S: Symmetry<G>> Evaluator<G> for SymmetryEvaluator<E, S> {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Row<G>>) {
        if let Ok(rows) = self.predict(batch) {
            out.extend(rows);
        }
    }
}

#[cfg(test)]
mod tests;
