//! Read a prior on a rectangular report, in the same coordinates as
//! `Rule::write_visited_targets`.

use super::{Error, PriorUpdate, with_policy};
use crate::root::_dense::evaluate_rows;

impl PriorUpdate {
    /// As [`super::prior_targets`] for a row of scalar Q values.
    /// The prior is an unnormalized nonnegative weight for each action.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent lengths, empty support, invalid parameters
    /// and nonfinite Q values. Discard the output on error.
    pub fn write_targets(
        self,
        q: &[f64],
        priors: &[f64],
        policy: &mut [f64],
    ) -> Result<f64, Error> {
        self.write_targets_with(q, q, priors, policy)
    }

    /// Select and price the policy using `q` and evaluate its payoffs
    /// with `critic`. The arrays must use identical legal action order.
    ///
    /// # Errors
    ///
    /// As [`Self::write_targets`]. Every entry of the critic must be
    /// finite, including entries for actions with zero probability.
    pub fn write_targets_with(
        self,
        q: &[f64],
        critic: &[f64],
        priors: &[f64],
        policy: &mut [f64],
    ) -> Result<f64, Error> {
        self.write_priced_targets(q, critic, priors, policy)
            .map(|v| v.0)
    }

    /// As [`Self::write_targets_with`], also returning the cost already
    /// included in the state value. Apply it once to the immediate reward
    /// when backing up a sampled state return. For a single scorer pass
    /// the same slice as `q` and `critic`.
    ///
    /// # Errors
    ///
    /// As [`Self::write_targets_with`].
    pub fn write_priced_targets(
        self,
        q: &[f64],
        critic: &[f64],
        priors: &[f64],
        policy: &mut [f64],
    ) -> Result<(f64, super::PolicyCost), Error> {
        let critic = (!std::ptr::eq(q, critic)).then_some(critic);
        super::super::BranchRule::Prior(self).write_values(0, q, critic, Some(priors), policy)
    }

    pub(in crate::root) fn project<U: super::Utility>(
        self,
        player: super::Player,
        values: impl ExactSizeIterator<Item = U> + Clone,
        critic: impl ExactSizeIterator<Item = U> + Clone,
        priors: &[f64],
        policy: &mut [f64],
    ) -> Result<(U, super::PolicyCost), Error> {
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        self.check_parameters()?;
        if priors.len() != values.len()
            || policy.len() != values.len()
            || critic.len() != values.len()
        {
            return Err(Error::Dimensions);
        }
        super::check_inputs(priors, values.clone())?;
        super::project(
            player,
            values.map(|value| value.of(player)),
            critic,
            priors,
            self,
            policy,
        )
    }

    /// Condition a prior on visited actions, update it with the acting
    /// player's scores and write the selected [`super::PriorValue`] for
    /// each player. For two zero-sum coordinates use `Transfer` to
    /// charge the acting player and credit the opponent.
    ///
    /// The `q` array stores one contiguous vector per action. `value.len()`
    /// gives the number of players. An unvisited slot gets zero probability.
    /// Its prior and payoffs may be padding. Positive visit counts define
    /// support and do not multiply the prior. Any relative entropy cap uses
    /// the prior normalized over the same visited actions.
    ///
    /// # Errors
    ///
    /// Rejects invalid shapes or parameters, invalid priors, nonfinite
    /// visited payoffs and empty support. Discard the outputs on error.
    pub fn write_visited_targets(
        self,
        player: usize,
        q: &[f64],
        visits: &[u32],
        priors: &[f64],
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<(), Error> {
        self.write_visited_with_cost(player, q, visits, priors, policy, value)
            .map(|_| ())
    }

    /// As [`Self::write_visited_targets`], retaining the root charge for
    /// a sampled state return. The reference conditions on visited slots.
    ///
    /// # Errors
    ///
    /// As [`Self::write_visited_targets`].
    pub fn write_visited_with_cost(
        self,
        player: usize,
        q: &[f64],
        visits: &[u32],
        priors: &[f64],
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<super::PolicyCost, Error> {
        if value.is_empty() || policy.len().checked_mul(value.len()) != Some(q.len()) {
            return Err(Error::Dimensions);
        }
        self.visited_rows(
            player,
            q.chunks_exact(value.len()),
            visits,
            priors,
            policy,
            value,
        )
    }

    /// As [`Self::write_visited_with_cost`] for a payoff vector per
    /// action. Borrow the rows in place, including in a nested table.
    ///
    /// # Errors
    ///
    /// All payoff vectors must match the player count, including masked
    /// rows. The other checks are those of [`Self::write_visited_with_cost`].
    pub fn write_visited_rows_with_cost(
        self,
        player: usize,
        q: &[impl AsRef<[f64]>],
        visits: &[u32],
        priors: &[f64],
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<super::PolicyCost, Error> {
        if q.iter().any(|row| row.as_ref().len() != value.len()) {
            return Err(Error::Dimensions);
        }
        self.visited_rows(
            player,
            q.iter().map(AsRef::as_ref),
            visits,
            priors,
            policy,
            value,
        )
    }

    fn visited_rows<'a>(
        self,
        player: usize,
        rows: impl ExactSizeIterator<Item = &'a [f64]> + Clone,
        visits: &[u32],
        priors: &[f64],
        policy: &mut [f64],
        value: &mut [f64],
    ) -> Result<super::PolicyCost, Error> {
        self.check_parameters()?;
        if player >= value.len()
            || priors.len() != visits.len()
            || policy.len() != visits.len()
            || rows.len() != visits.len()
        {
            return Err(Error::Dimensions);
        }
        self.value.check(value.len(), false)?;
        let mut partial = false;
        for ((scores, &prior), &count) in rows.clone().zip(priors).zip(visits) {
            if count == 0 {
                partial = true;
                continue;
            }
            if prior < 0. || !prior.is_finite() {
                return Err(Error::InvalidRule);
            }
            if scores.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        let inputs = priors
            .iter()
            .zip(visits)
            .zip(rows.clone())
            .map(|((&p, &n), scores)| {
                // The row size and actor were checked above.
                (
                    if n == 0 { 0. } else { p },
                    scores.get(player).copied().unwrap_or_default(),
                )
            });
        let mut evaluate =
            |reference: &[f64]| self.write_and_cost(reference, policy, inputs.clone());
        let cost = if partial && (self.max_kl.is_some_and(|k| k > 0.) || self.charges()) {
            // KL is measured against the same visited support. Padding
            // may contain arbitrary values, including NaNs.
            with_policy(priors.len(), |reference| {
                for (p, (weight, _)) in reference.iter_mut().zip(inputs.clone()) {
                    *p = weight;
                }
                evaluate(reference)
            })?
        } else {
            evaluate(priors)?
        };
        evaluate_rows(policy, rows, value);
        if !cost.is_zero() {
            for (i, v) in value.iter_mut().enumerate() {
                *v = cost.apply(*v, i == player);
                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        Ok(super::PolicyCost::new(player, cost))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::root::{Branch, prior_targets};
    use crate::utility::GeneralSum;

    #[test]
    fn dense_prior_matches_sparse_updates_including_a_masked_kl_reference() {
        let branches = [
            Branch::new(1, GeneralSum([8., -2.])),
            Branch::new(3, GeneralSum([4., 2.])),
            Branch::new(5, GeneralSum([3., 4.])),
        ];
        for n in [6, 64, 65, 512] {
            let mut q = vec![f64::NAN; 2 * n];
            let mut visits = vec![0; n];
            let mut priors = vec![f64::INFINITY; n];
            for ((branch, p), count) in branches.iter().zip([3., 1., 0.]).zip([99, 1, 8]) {
                let a = branch.action;
                q[2 * a..2 * a + 2].copy_from_slice(&branch.value.0);
                priors[a] = p;
                visits[a] = count;
            }
            for actor in 0..2 {
                for update in [
                    PriorUpdate::new(0.),
                    PriorUpdate::new(0.1),
                    PriorUpdate::new(f64::MAX).with_max_kl(0.05),
                    PriorUpdate::new(100.).with_max_kl(0.),
                ] {
                    let sparse = prior_targets(actor, branches, &[3., 1., 0.], update).unwrap();
                    let mut value = [f64::NAN; 2];
                    let mut policy = vec![f64::NAN; n];
                    update
                        .write_visited_targets(
                            usize::from(actor),
                            &q,
                            &visits,
                            &priors,
                            &mut policy,
                            &mut value,
                        )
                        .unwrap();
                    let mut expected = vec![0.; n];
                    for (action, p) in sparse.policy {
                        expected[action] = p;
                    }
                    assert_eq!(policy, expected);
                    assert_eq!(value, sparse.value.unwrap().0);
                }
            }
        }
    }

    #[test]
    fn validate_zero_mass_actions_and_reject_a_missing_prior() {
        let run = |q: &[f64], priors: &[f64]| {
            PriorUpdate::new(1.).write_visited_targets(
                0,
                q,
                &[2, 1],
                priors,
                &mut [0.; 2],
                &mut [0.],
            )
        };
        assert_eq!(run(&[1.], &[0., 1.]), Err(Error::Dimensions));
        assert_eq!(run(&[1., 2.], &[0.]), Err(Error::Dimensions));
        assert_eq!(run(&[1., 2.], &[0., 0.]), Err(Error::NoDecision));
        assert_eq!(run(&[1., f64::NAN], &[1., 0.]), Err(Error::NonFinite));
        assert_eq!(run(&[1., 2.], &[1., -1.]), Err(Error::InvalidRule));
    }
}
