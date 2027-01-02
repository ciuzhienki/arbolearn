//! Move the protected part of the baseline policy into the chance law.

use super::{Branch, Error, Mdp};
use crate::root::TrainingTargets;
use std::sync::Arc;

mod _deploy;
mod _replay;
pub use _deploy::{BaselinePolicy, DeploymentError};

#[derive(Debug)]
struct Allocation {
    baseline: Vec<f64>,
    // Physical mask before choosing protected slots or removing actions with no data. A full row needs no storage.
    allowed: Option<Box<[bool]>>,
    // Nonzero protected slots, in ascending action order.
    locked: Vec<usize>,
    free: f64,
}

/// A [baseline-constrained decision process](Mdp::baseline_model). Every choice in [the search model](Self::model) specifies where to assign the free probability. Before acting on the original environment,
/// [expand](Self::expand) the recommendation and sample from it, or
/// [wrap the controller](Self::deploy) to do this at each real step.
#[derive(Clone, Debug)]
pub struct BaselineModel {
    model: Mdp,
    rows: Arc<[Allocation]>,
}

impl Mdp {
    /// Fix the baseline probability of actions observed fewer than `minimum`
    /// times and search over allocations of the remaining mass. Supply the baseline in [slot order](Self::evaluate_mixture). Use counts from
    /// **data** such as [an empirical model](crate::rl::mdp::Empirical::visits).
    /// Search visits to a fitted model do not give more observations of the task.
    ///
    /// The compiled model retains state and action indices. Choosing `a`
    /// mixes its outcomes with all protected outcomes, keeping their rewards, successors, and discounts. Each decision still costs one step. A fully fixed live state has one placeholder choice, the first action of positive baseline mass. Terminal rows stay empty.
    /// An action meeting the threshold can receive free mass even if it has zero baseline probability.
    ///
    /// This implements the fixed-probability constraint of
    /// [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html).
    /// It does not establish a safety guarantee for the supplied counts, transition estimates, or a finite search. As in [`Self::policy_model`], products of probabilities may round or underflow. Each available choice stores a copy of the protected outcomes.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// let task = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1.,1,1.)], vec![Branch::new(1.,1,2.)], vec![Branch::new(1.,1,8.)]],
    ///     vec![vec![],vec![],vec![]],
    /// ])?;
    /// let baseline = [[0.5,0.25,0.25], [0.;3]];
    /// // Only one observation of the tempting third action.
    /// let plan = task.baseline_model(&baseline, 10, |_, a| [50,25,1][a])?;
    /// let best = plan.model().value_iteration(1., 1e-9, 2)?;
    /// let policy = plan.expand_policy(&best.actions)?;
    /// assert_eq!(policy[0], [0., 0.75, 0.25]);
    /// assert_eq!(task.evaluate_mixture(&policy, 1., 1)?, [3.5,0.]);
    /// # Ok::<(),arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checks the baseline on every state as in [`Self::evaluate_mixture`] and validates the compiled transitions as in [`Self::new`].
    pub fn baseline_model(
        &self,
        baseline: &[impl AsRef<[f64]>],
        minimum: u64,
        observations: impl FnMut(usize, usize) -> u64,
    ) -> Result<BaselineModel, Error> {
        self.constrain(baseline, minimum, observations, |s| self.legal(s))
    }

    // The empirical model can omit unseen actions whose baseline mass is zero.
    // The physical environment may still offer them during deployment.
    pub(in crate::rl::mdp) fn constrain<'a>(
        &self,
        baseline: &[impl AsRef<[f64]>],
        minimum: u64,
        mut observations: impl FnMut(usize, usize) -> u64,
        physical: impl Fn(usize) -> Option<&'a [usize]>,
    ) -> Result<BaselineModel, Error> {
        if baseline.len() != self.states() {
            return Err(Error::Shape);
        }
        let mut rows = Vec::with_capacity(self.states());
        let mut model = Vec::with_capacity(self.states());
        for (s, policy) in baseline.iter().enumerate() {
            let mut baseline = vec![0.; self.actions()];
            self.visit_distribution(s, policy.as_ref(), |a, p, _| {
                *baseline.get_mut(a).ok_or(Error::Shape)? = p;
                Ok(())
            })?;
            let mut choices = Vec::new();
            let mut free = 0.0_f64;
            let mut protected = Vec::new();
            let mut locked = Vec::new();
            for &a in self.legal(s).ok_or(Error::Shape)? {
                let mass = baseline.get(a).ok_or(Error::Shape)?;
                if observations(s, a) >= minimum {
                    choices.push(a);
                    free += mass;
                } else if *mass > 0. {
                    locked.push(a);
                    append_draw(
                        &mut protected,
                        *mass,
                        self.outcomes(s, a).ok_or(Error::Action)?,
                    );
                }
            }
            let mut actions = vec![Vec::new(); self.actions()];
            if free > 0. {
                // Sum the actual free masses to avoid subtracting two nearly equal numbers when the baseline is concentrated.
                free = free.min(1.);
                for a in choices {
                    let row = actions.get_mut(a).ok_or(Error::Shape)?;
                    row.clone_from(&protected);
                    append_draw(row, free, self.outcomes(s, a).ok_or(Error::Action)?);
                }
            } else if let Some(first) = baseline.iter().position(|&p| p > 0.) {
                *actions.get_mut(first).ok_or(Error::Shape)? = protected;
            }
            let legal = physical(s).unwrap_or_default();
            let allowed = if legal.is_empty() || legal.len() == self.actions() {
                None
            } else {
                let mut allowed = vec![false; self.actions()];
                for &a in legal {
                    *allowed.get_mut(a).ok_or(Error::Shape)? = true;
                }
                Some(allowed.into_boxed_slice())
            };
            rows.push(Allocation {
                baseline,
                allowed,
                locked,
                free,
            });
            model.push(actions);
        }
        Ok(BaselineModel {
            model: Self::new(self.start(), model)?,
            rows: rows.into(),
        })
    }
}

fn append_draw(row: &mut Vec<Branch>, mass: f64, branches: &[Branch]) {
    row.reserve(branches.len());
    for &branch in branches {
        let probability = mass * branch.probability;
        if probability > 0. {
            row.push(Branch {
                probability,
                ..branch
            });
        }
    }
}

impl BaselineModel {
    /// Plan on this model with the task's original discount and horizon.
    pub fn model(&self) -> &Mdp {
        &self.model
    }

    /// Baseline probability that may be reassigned at this state.
    /// Zero at terminals and for fully fixed distributions.
    pub fn free_mass(&self, state: usize) -> Option<f64> {
        self.rows.get(state).map(|r| r.free)
    }

    /// Priors for the search model that reproduce the original baseline after expansion. In a live state with no free mass the only choice has probability one. Terminal rows have all zeros.
    pub fn conditional_baseline(&self) -> Vec<Vec<f64>> {
        self.rows
            .iter()
            .zip(self.model.table.rows().iter())
            .map(|(row, model)| {
                let mut result = vec![0.; self.model.actions()];
                // Both rows were built with the same width and slot IDs.
                #[allow(clippy::indexing_slicing)]
                for &a in model.legal() {
                    result[a] = if row.free > 0. {
                        row.baseline[a] / row.free
                    } else {
                        1.
                    };
                }
                result
            })
            .collect()
    }

    fn fixed(&self, state: usize, row: &Allocation) -> Result<Vec<f64>, Error> {
        let mut result = row.baseline.clone();
        if row.free > 0. {
            for &a in self.model.legal(state).ok_or(Error::Shape)? {
                *result.get_mut(a).ok_or(Error::Shape)? = 0.;
            }
        }
        Ok(result)
    }

    /// Convert one row from the search model to probabilities in the original environment. A terminal has a row of zeros.
    ///
    /// # Errors
    ///
    /// Rejects an unknown state or a row invalid for [`Self::model`].
    pub fn expand(&self, state: usize, policy: &[f64]) -> Result<Vec<f64>, Error> {
        let row = self.rows.get(state).ok_or(Error::Shape)?;
        let mut result = self.fixed(state, row)?;
        self.model.visit_distribution(state, policy, |a, p, _| {
            *result.get_mut(a).ok_or(Error::Shape)? += row.free * p;
            Ok(())
        })?;
        Ok(result)
    }

    /// As [`Self::expand`] for a sparse search readout. Duplicate action slots add their probabilities. The search value is ignored.
    ///
    /// # Errors
    ///
    /// Also rejects a malformed [policy projection](TrainingTargets::write_policy).
    pub fn expand_targets<U>(
        &self,
        state: usize,
        targets: &TrainingTargets<usize, U>,
    ) -> Result<Vec<f64>, Error> {
        let mut policy = vec![0.; self.model.actions()];
        if !targets.policy.is_empty() {
            targets
                .write_policy(&mut policy, |_, &a| Some(a))
                .map_err(|_| Error::Policy { state })?;
        }
        self.expand(state, &policy)
    }

    /// Expand a single recommended action. Pass `None` at a terminal.
    ///
    /// # Errors
    ///
    /// Rejects an unknown state or a choice outside the search model.
    pub fn expand_choice(&self, state: usize, choice: Option<usize>) -> Result<Vec<f64>, Error> {
        let row = self.rows.get(state).ok_or(Error::Shape)?;
        self.model.policy_action(state, choice)?;
        let mut result = self.fixed(state, row)?;
        if let Some(a) = choice {
            *result.get_mut(a).ok_or(Error::Shape)? += row.free;
        }
        Ok(result)
    }

    /// Expand one recommendation per state, including `None` at terminals.
    ///
    /// # Errors
    ///
    /// Checks every recommendation as in [`Mdp::evaluate_policy`].
    pub fn expand_policy(&self, actions: &[Option<usize>]) -> Result<Vec<Vec<f64>>, Error> {
        if actions.len() != self.rows.len() {
            return Err(Error::Shape);
        }
        actions
            .iter()
            .enumerate()
            .map(|(state, &choice)| self.expand_choice(state, choice))
            .collect()
    }
}

#[cfg(test)]
mod _tests;
