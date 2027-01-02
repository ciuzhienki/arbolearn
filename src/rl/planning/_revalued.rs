//! Reuse a finished search as a batched scorer for the same legal menu.

use super::{ModelPlanner, PlanError, Planner, Position};
use crate::driver::Evaluator;
use crate::game::Game;
use crate::rl::control::{PolicyWithCritic, Scorer, Scores};
use crate::root::TreeRule;
use crate::search::{Environment, Outcome};

pub(super) fn scores<G: Environment>(
    actions: &[G::Action],
    out: Outcome<'_, G>,
    interior: TreeRule,
) -> Result<Scores<G::Action, G::Utility>, PlanError> {
    let crate::search::NodeKind::Decision(player) = out.root_node().kind() else {
        return Err(PlanError::NoAction);
    };
    let branches = out.revalue(interior).map_err(super::_target::read_error)?;
    let mut values = Vec::with_capacity(branches.len());
    for &a in actions {
        // Match in order when possible. A missing visit is acceptable only
        // for an action that the search excluded at this root.
        let branch = branches
            .get(values.len())
            .filter(|b| b.action == a)
            .or_else(|| branches.iter().find(|b| b.action == a));
        if let Some(b) = branch {
            values.push((a, b.value));
        } else if out.allows(a) {
            return Err(PlanError::NoAction);
        }
    }
    if values.len() != branches.len() {
        return Err(PlanError::NoAction);
    }
    Ok(Scores { player, values })
}

impl<E, A: Copy + Eq> Planner<E, A> {
    /// Read each finished game tree without applying the planner's target or play rule. The observation and the outcome belong to the same input row. The callback runs in input order only after every tree has completed. See
    /// [`super::ModelPlanner::inspect`] for learned transitions.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_batch`].
    pub fn inspect<'a, G: Game<Action = A> + 'a, R>(
        &mut self,
        inputs: impl IntoIterator<Item = (u64, &'a Position<G>)>,
        mut read: impl FnMut(&'a Position<G>, Outcome<'_, G>) -> R,
    ) -> Result<Vec<R>, PlanError>
    where
        A: 'a,
        E: Evaluator<G>,
    {
        let rows: Vec<_> = inputs.into_iter().collect();
        let trees = self.search_batch(rows.iter().copied())?;
        Ok(rows
            .into_iter()
            .zip(&trees)
            .map(|((_, obs), tree)| read(obs, tree.outcome()))
            .collect())
    }

    /// Recompute values on a fixed game tree with a policy at every interior decision. The resulting scorer uses observation order. Pair it with
    /// [`crate::rl::control::ValuePolicy`] for action selection or recorded-action estimates under a separate root rule. The same seed initializes each search.
    ///
    /// Every action still allowed at the root needs a visit and the reached graph must be a tree.
    /// Excluded actions have no scores. Recorded queries for them through [`crate::rl::control::ValuePolicy`] return [`crate::rl::control::ValueError::MissingAction`].
    /// Enable [`crate::search::Config::search_single_action`] for forced moves.
    /// For incomplete roots, read [`Outcome::revalue`] directly in [`Self::inspect`] to retain the original visits. See [`super::ModelPlanner::revalued`] for learned transitions.
    pub fn revalued<G: Game<Action = A>>(
        mut self,
        interior: impl Into<TreeRule>,
        seed: u64,
    ) -> impl Scorer<Position<G>, Action = A, Utility = G::Utility, Error = PlanError>
    where
        E: Evaluator<G>,
    {
        let interior = interior.into();
        move |observations: &[&Position<G>]| {
            interior
                .check_for::<G::Utility>()
                .map_err(|_| PlanError::InvalidPolicy)?;
            let trees = self.search_batch(observations.iter().map(|&x| (seed, x)))?;
            observations
                .iter()
                .zip(&trees)
                .map(|(obs, tree)| scores(&obs.actions, tree.outcome(), interior))
                .collect::<Result<Vec<_>, _>>()
        }
    }
}

impl<E, A> Planner<E, A> {
    /// Value the final search policy with an independent scorer while keeping the search and behavior action unchanged. See [`PolicyWithCritic`] and [`super::GameLeaves`] for scoring at the root and inside the search respectively.
    pub fn with_critic<C>(self, critic: C) -> PolicyWithCritic<Self, C> {
        PolicyWithCritic::new(self, critic)
    }
}

impl<M, A> ModelPlanner<'_, M, A> {
    /// Evaluate the final policy after releasing the model handles. Unlike [`Self::revalued`], this supports partial coverage and can supply a Q for a legal action with no visits.
    pub fn with_critic<C>(self, critic: C) -> PolicyWithCritic<Self, C> {
        PolicyWithCritic::new(self, critic)
    }
}
