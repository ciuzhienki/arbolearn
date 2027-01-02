//! Import the actual action distribution of a search or any other root policy.

use super::{Branch, Error, Mdp};
use crate::root::TrainingTargets;

impl Mdp {
    /// Convert sparse root policies to one probability per action slot for [`Self::evaluate_mixture`], [`Self::compare_mixtures`], or [`Self::mixture_union`]. Supply each live state once, in any order. Terminals can be omitted or have empty policies.
    ///
    /// Each action must name its slot in this model. Repeated proposals for the same action add their mass. Search values are ignored. Evaluation backs up the original rewards, even if the labels came from a different critic.
    ///
    /// ```
    /// use arbolearn::rl::mdp::{Branch, Mdp};
    /// use arbolearn::root::TrainingTargets;
    /// let model = Mdp::new(0, vec![
    ///     vec![vec![Branch::new(1., 1, 4.)], vec![], vec![Branch::new(1., 1, -2.)]],
    ///     vec![vec![], vec![], vec![]],
    /// ])?;
    /// let root = TrainingTargets { policy:vec![(2,0.25),(0,0.25),(0,0.5)], value:Some(-10.) };
    /// let rows = model.mixture_from_targets([(0, &root)])?;
    /// assert_eq!(rows[0], [0.75, 0., 0.25]);
    /// assert_eq!(model.evaluate_mixture(&rows, 1., 1)?, [2.5,0.]);
    /// # Ok::<(), arbolearn::rl::mdp::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects unknown states or actions, duplicate rows, missing live rows, invalid distributions, and positive mass on unavailable actions.
    pub fn mixture_from_targets<'a, U: 'a>(
        &self,
        targets: impl IntoIterator<Item = (usize, &'a TrainingTargets<usize, U>)>,
    ) -> Result<Vec<Vec<f64>>, Error> {
        let mut rows = vec![Vec::new(); self.states()];
        for (state, targets) in targets {
            let row = rows.get_mut(state).ok_or(Error::Shape)?;
            if !row.is_empty() {
                return Err(Error::Policy { state });
            }
            row.resize(self.actions(), 0.);
            if self.legal(state).is_some_and(<[usize]>::is_empty) && targets.policy.is_empty() {
                continue;
            }
            targets
                .write_policy(row, |_, &a| Some(a))
                .map_err(|_| Error::Policy { state })?;
            self.visit_distribution(state, row, |_, _, _| Ok(()))?;
        }
        for (state, (source, row)) in self.table.rows().iter().zip(&mut rows).enumerate() {
            if row.is_empty() {
                if !source.legal().is_empty() {
                    return Err(Error::Policy { state });
                }
                row.resize(self.actions(), 0.);
            }
        }
        Ok(rows)
    }

    /// Keep a [state policy](crate::rl::control::FrozenPolicy) in the same slot and state order as [`Self::evaluate_mixture`]. Supply one value per state. Terminal entries are ignored and cannot be used for a decision. For regularized values attach the same costs with [`with_costs`](crate::rl::control::FrozenPolicy::with_costs).
    ///
    /// The snapshot stores probabilities and values. Supply the model's legal menu in each observation when checking recorded actions, or attach a separate [eligibility mask](crate::rl::control::FrozenPolicy::with_eligibility).
    ///
    /// # Errors
    ///
    /// Checks dimensions, distributions, and masks as for
    /// [`Self::evaluate_mixture`]. Live values must be finite.
    pub fn freeze_mixture(
        &self,
        policy: &[impl AsRef<[f64]>],
        values: &[f64],
    ) -> Result<crate::rl::control::FrozenPolicy<'static>, Error> {
        if policy.len() != self.states() || values.len() != self.states() {
            return Err(Error::Shape);
        }
        let mut states = Vec::with_capacity(self.states());
        for (s, (p, &value)) in policy.iter().zip(values).enumerate() {
            let pi = p.as_ref();
            self.visit_distribution(s, pi, |_, _, _| Ok(()))?;
            if self.legal(s).ok_or(Error::Shape)?.is_empty() {
                states.push(None);
            } else {
                if !value.is_finite() {
                    return Err(Error::NonFinite);
                }
                states.push(Some((pi, value)));
            }
        }
        crate::rl::control::FrozenPolicy::from_states(self.actions(), states)
            .map_err(|_| Error::Shape)
    }

    // Compile, compare, and restrict policies with exactly the same mask and normalization rules.
    pub(super) fn visit_distribution<'a>(
        &'a self,
        state: usize,
        weights: &[f64],
        mut visit: impl FnMut(usize, f64, &'a [Branch]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.visit_weights(state, weights, |a, p, mass, outcomes| {
            visit(a, p / mass, outcomes)
        })?;
        Ok(())
    }

    // An explicit sweep needs the original coefficients. Reporting and sampling clients use the same checks and request normalized slots.
    pub(super) fn visit_weights<'a>(
        &'a self,
        state: usize,
        weights: &[f64],
        mut visit: impl FnMut(usize, f64, f64, &'a [Branch]) -> Result<(), Error>,
    ) -> Result<f64, Error> {
        if weights.len() != self.actions() {
            return Err(Error::Shape);
        }
        let error = Error::Policy { state };
        if self.legal(state).ok_or(Error::Shape)?.is_empty() {
            if weights.iter().any(|&p| p != 0.) {
                return Err(error);
            }
            return Ok(1.);
        }
        let mass = crate::root::decision_mass(weights.iter().copied()).map_err(|_| error)?;
        for (a, &p) in weights.iter().enumerate() {
            if p > 0. {
                visit(a, p, mass, self.outcomes(state, a).ok_or(error)?)?;
            }
        }
        Ok(mass)
    }
}

#[cfg(test)]
mod _tests;
