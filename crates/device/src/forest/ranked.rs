//! Only root columns cross the backend boundary. Every distinct interior
//! rule reads the same frozen search and retains the full payoff vector.

use super::{Error, Forest, Utility};
use crate::targets::{row_error, tree_parameters};
use arbolearn::{
    root::{TreeProfile, TreeRule, read_payoff},
    search::{RevaluedAction, TreeEvaluation, TreeEvidence, TreeSelector},
    utility::Player,
};

/// A decision of a fixed-width forest. The original slot numbers are
/// preserved even if most of the action space was masked or unvisited.
/// [`RevaluedAction::evidence`] turns each branch into input for a scorer.
#[derive(Debug, Clone, PartialEq)]
pub struct RevaluedRoot<U, const N: usize> {
    pub player: Player,
    pub played: usize,
    pub branches: Vec<RevaluedAction<usize, U, N>>,
}

impl Forest {
    /// Re-evaluate the visited branches of each root under `N` rules.
    /// Supply one prior per original action in row-major order. Only
    /// visited entries are read. Use the priors seen by search, including
    /// any uniform fallback. Each distinct rule needs one pass on deep
    /// trees. All rules share the original Q on one-step trees.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue_parallel`]. Each utility must represent
    /// all player coordinates. Requires at least one rule and finite
    /// nonnegative prior weights on the visited actions.
    pub fn revalue_many<U: Utility, const N: usize>(
        &mut self,
        rules: [TreeRule; N],
        priors: &[f64],
        workers: usize,
    ) -> Result<Vec<RevaluedRoot<U, N>>, Error> {
        self.revalue_profiles(rules.map(TreeProfile::from), priors, workers)
    }

    /// As [`Self::revalue_many`], with separate rules for decisions by
    /// the root player and by all other players.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue_many`]. All profiles must also agree on
    /// the chance backup within each pair of rules. After validating
    /// inputs and the original search, interior failures are reported
    /// in profile order, then by root index within a profile.
    pub fn revalue_profiles<U: Utility, const N: usize>(
        &mut self,
        rules: [TreeProfile; N],
        priors: &[f64],
        workers: usize,
    ) -> Result<Vec<RevaluedRoot<U, N>>, Error> {
        if workers == 0 {
            return Err(Error::Config);
        }
        let report = self.shared_columns();
        let plan = Passes::new::<U>(rules, report.players, report.visits.len(), priors)?;
        report.check_decisions(0)?;
        let mut values = Vec::new();
        if self.actors.is_empty() {
            for &rule in &plan.distinct {
                values.push(self.pass_profile(None, rule, workers)?);
            }
        }
        plan.decode(
            self.decision_actors().zip(report.action.iter().copied()),
            report.actions,
            &report.visits,
            &report.qvalues,
            priors,
            &values,
        )
    }
}

// Each column points to a distinct pass. An empty output list on shallow
// trees means that the original Q is valid for all columns.
pub(crate) struct Passes<const N: usize> {
    pub distinct: Vec<TreeProfile>,
    index: [usize; N],
}

impl<const N: usize> Passes<N> {
    pub fn new<U: Utility>(
        mut rules: [TreeProfile; N],
        players: usize,
        slots: usize,
        priors: &[f64],
    ) -> Result<Self, Error> {
        if N == 0 || players == 0 || players != usize::from(U::PLAYERS) || slots != priors.len() {
            return Err(Error::Dimensions);
        }
        let (distinct, index) = TreeProfile::compact(&mut rules);
        for rule in distinct {
            rule.check_for::<U>().map_err(|_| Error::Config)?;
            tree_parameters(rule.root_player, players)?;
            tree_parameters(rule.others, players)?;
        }
        Ok(Self {
            distinct: distinct.to_vec(),
            index,
        })
    }

    pub fn decode<U: Utility>(
        self,
        roots: impl Iterator<Item = (u32, i64)>,
        actions: usize,
        visits: &[u32],
        original: &[f64],
        priors: &[f64],
        passes: &[impl AsRef<[f64]>],
    ) -> Result<Vec<RevaluedRoot<U, N>>, Error> {
        let players = usize::from(U::PLAYERS);
        if actions == 0
            || !visits.len().is_multiple_of(actions)
            || visits.len() != priors.len()
            || visits.len().checked_mul(players) != Some(original.len())
            || (!passes.is_empty() && passes.len() != self.distinct.len())
        {
            return Err(Error::Dimensions);
        }
        let rows = visits.len() / actions;
        let mut output = Vec::with_capacity(rows);
        for (row, (actor, choice)) in roots.enumerate() {
            let invalid = || Error::Root { row };
            let player = Player::try_from(actor)
                .ok()
                .filter(|&p| p < U::PLAYERS)
                .ok_or_else(invalid)?;
            let played = usize::try_from(choice)
                .ok()
                .filter(|&a| a < actions)
                .ok_or_else(invalid)?;
            let mut branches = Vec::new();
            let offset = row * actions;
            let counts = visits
                .get(offset..offset + actions)
                .ok_or(Error::Dimensions)?;
            for (action, &count) in counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let slot = offset + action;
                let prior = *priors.get(slot).ok_or(Error::Dimensions)?;
                if !prior.is_finite() || prior < 0. {
                    return Err(invalid());
                }
                let payoff = |data: &[f64]| {
                    let begin = slot * players;
                    read_payoff::<U>(data.get(begin..begin + players).ok_or(Error::Dimensions)?)
                        .map_err(|e| row_error(row, e))
                };
                let estimate = payoff(original)?;
                let mut values = [estimate; N];
                if !passes.is_empty() {
                    for (value, &i) in values.iter_mut().zip(&self.index) {
                        *value = payoff(passes.get(i).ok_or(Error::Dimensions)?.as_ref())?;
                    }
                }
                branches.push(RevaluedAction {
                    action,
                    visits: u64::from(count),
                    prior,
                    estimate,
                    values,
                });
            }
            if branches.is_empty() {
                return Err(invalid());
            }
            output.push(RevaluedRoot {
                player,
                played,
                branches,
            });
        }
        if output.len() != rows {
            return Err(Error::Dimensions);
        }
        Ok(output)
    }
}

pub(crate) struct Ranked<U> {
    pub played: usize,
    pub evaluation: TreeEvaluation<usize, U>,
}

pub(crate) fn evaluate<U: Utility, F: Fn(TreeEvidence<N>) -> f64, const N: usize>(
    roots: Vec<RevaluedRoot<U, N>>,
    selector: TreeSelector<F, N>,
) -> Result<Vec<Ranked<U>>, Error> {
    roots
        .into_iter()
        .enumerate()
        .map(|(row, root)| {
            let played = root.played;
            let evaluation = selector
                .evaluate_slots(root.player, Some(played), root.branches)
                .map_err(|e| row_error(row, e))?;
            Ok(Ranked { played, evaluation })
        })
        .collect()
}
