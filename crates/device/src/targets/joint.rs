//! Read a mixed-player batch directly from the reported search edges.

use crate::{Columns, Error, VectorTargets, workers::Workers};
use arbolearn::root::{PriorUpdate, Rule};

#[derive(Clone, Copy)]
pub(crate) enum Weighting<'a> {
    Visited(Rule),
    Prior(&'a [f64], PriorUpdate),
}

impl<'a> Weighting<'a> {
    pub(crate) fn for_tree(
        rules: arbolearn::root::TreeReadout,
        priors: &'a [f64],
        len: usize,
    ) -> Result<Self, Error> {
        use arbolearn::root::BranchRule;
        match rules.root() {
            BranchRule::Weighted(rule) => Ok(Self::Visited(rule)),
            BranchRule::Prior(update) => {
                update.check_parameters().map_err(|_| Error::Config)?;
                if priors.len() != len {
                    return Err(Error::Dimensions);
                }
                Ok(Self::Prior(priors, update))
            }
        }
    }

    // A priced query returns [probability, actor, amount, doubled].
    // Ordinary queries only materialize the selected probability.
    pub(crate) fn query_width(self) -> usize {
        match self {
            Self::Prior(_, update) if update.value != arbolearn::root::PriorValue::Expected => 4,
            _ => 1,
        }
    }

    // A prior update reuses the root parameter for beta. A negative
    // bound means unbounded. The CPU and CUDA paths use the same encoding.
    pub(crate) fn parameters(self, players: usize) -> Result<(u32, f64, u32, f64), Error> {
        super::branch_parameters(
            match self {
                Self::Visited(rule) => rule.into(),
                Self::Prior(_, update) => update.into(),
            },
            players,
        )
    }
}

impl Columns {
    /// Keep a fixed action evaluator for Tree Backup or Retrace. Borrow visited Q values and apply `rule` to the acting player in each row. The row number is the state of a [`Discrete`](arbolearn::rl::Discrete) observation.
    ///
    /// # Errors
    ///
    /// As [`arbolearn::rl::control::FrozenActions::from_visited`]. Every row must be a decision and the utility must represent every player's payoff.
    pub fn freeze_visited<U: arbolearn::utility::Utility>(
        &self,
        actors: &[u32],
        rule: Rule,
    ) -> Result<arbolearn::rl::control::FrozenActions<'_, U>, arbolearn::rl::control::Error> {
        self.check_freeze::<U>(actors)?;
        arbolearn::rl::control::FrozenActions::from_visited(
            self.actions,
            actors,
            &self.visits,
            &self.qvalues,
            rule,
        )
    }

    /// As [`Self::freeze_visited`], conditioning an explicit prior on the
    /// visited support. Keeps the root charge for state-return queries.
    ///
    /// # Errors
    ///
    /// As for [`arbolearn::rl::control::FrozenActions::from_visited_prior`].
    pub fn freeze_visited_prior<U: arbolearn::utility::Utility>(
        &self,
        actors: &[u32],
        priors: &[f64],
        update: impl Into<PriorUpdate>,
    ) -> Result<arbolearn::rl::control::FrozenActions<'_, U>, arbolearn::rl::control::Error> {
        self.check_freeze::<U>(actors)?;
        arbolearn::rl::control::FrozenActions::from_visited_prior(
            self.actions,
            actors,
            &self.visits,
            &self.qvalues,
            priors,
            update,
        )
    }

    fn check_freeze<U: arbolearn::utility::Utility>(
        &self,
        actors: &[u32],
    ) -> Result<(), arbolearn::rl::control::Error> {
        use arbolearn::rl::control::Error;
        if actors.len() != self.action.len() || self.players != usize::from(U::PLAYERS) {
            return Err(Error::WrongValueCount);
        }
        if self
            .action
            .iter()
            .any(|&a| a < 0 || a as usize >= self.actions)
        {
            return Err(Error::NoActions);
        }
        Ok(())
    }

    /// Apply `rule` to each acting player's visited Q values, then evaluate that policy in every coordinate. Provide one player index per row. Unvisited completions and masked actions receive zero weight.
    ///
    /// The input Q values are the original search means. To change the policy at deeper decisions use [`crate::Forest::targets`].
    ///
    /// # Errors
    ///
    /// Rejects missing decisions or visits, mismatched shapes, invalid players, invalid rules, non-finite visited payoffs, or zero workers.
    pub fn vector_targets(
        &self,
        actors: &[u32],
        rule: Rule,
        workers: usize,
    ) -> Result<VectorTargets, Error> {
        self.check_decisions(0)?;
        let (policy, value) =
            self.project(actors, Weighting::Visited(rule), workers, &[], false)?;
        Ok(VectorTargets {
            actions: self.actions,
            players: self.players,
            policy,
            value,
        })
    }

    /// Condition each row of `priors` on the visited slots and update it
    /// using the actor's reported Q. The result includes all coordinates.
    /// The prior has the same shape and order as `visits`.
    ///
    /// # Errors
    ///
    /// As for [`Self::vector_targets`]. Each visited prior must be finite
    /// and nonnegative with at least one positive weight in each row.
    pub fn prior_targets(
        &self,
        actors: &[u32],
        priors: &[f64],
        update: impl Into<PriorUpdate>,
        workers: usize,
    ) -> Result<VectorTargets, Error> {
        self.check_decisions(0)?;
        let update = update.into();
        update.check_parameters().map_err(|_| Error::Config)?;
        if priors.len() != self.visits.len() {
            return Err(Error::Dimensions);
        }
        let (policy, value) = self.project(
            actors,
            Weighting::Prior(priors, update),
            workers,
            &[],
            false,
        )?;
        Ok(VectorTargets {
            actions: self.actions,
            players: self.players,
            policy,
            value,
        })
    }

    // Callers check the public column lengths and decision support first.
    pub(crate) fn project(
        &self,
        actors: &[u32],
        weighting: Weighting<'_>,
        workers: usize,
        requests: &[u32],
        keep_costs: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let rows = self.action.len();
        if workers == 0 {
            return Err(Error::Config);
        }
        if actors.len() != rows || (!requests.is_empty() && requests.len() != rows) {
            return Err(Error::Dimensions);
        }
        let actions = self.actions;
        let players = self.players;
        weighting.parameters(players)?;
        let (columns, coordinates) = if requests.is_empty() {
            (actions, players + if keep_costs { 4 } else { 0 })
        } else {
            (weighting.query_width(), 2 * players)
        };
        let mut policy = vec![0.; rows * columns];
        let mut value = vec![0.; rows * coordinates];
        let group = |start: usize, pi: &mut [f64], v: &mut [f64]| {
            let count = v.len() / coordinates;
            // One scratch row per worker, independent of batch length.
            let mut scratch = if requests.is_empty() {
                Vec::new()
            } else {
                vec![0.; actions]
            };
            let slots = start * actions..(start + count) * actions;
            let counts = self.visits.get(slots.clone()).ok_or(Error::Dimensions)?;
            let payoffs = self
                .qvalues
                .get(slots.start * players..slots.end * players)
                .ok_or(Error::Dimensions)?;
            let outputs = pi
                .chunks_exact_mut(columns)
                .zip(v.chunks_exact_mut(coordinates));
            let inputs = counts
                .chunks_exact(actions)
                .zip(payoffs.chunks_exact(actions * players));
            for (i, ((ns, q), (p, values))) in inputs.zip(outputs).enumerate() {
                let row = start + i;
                let actor = *actors.get(row).ok_or(Error::Dimensions)? as usize;
                if actor >= players {
                    return Err(Error::Root { row });
                }
                let (v, selected) = values.split_at_mut(players);
                let request = requests.get(row);
                let dest = if request.is_some() {
                    scratch.as_mut_slice()
                } else {
                    &mut *p
                };
                let cost = match weighting {
                    Weighting::Visited(rule) => rule
                        .write_visited_targets(actor, q, ns, dest, v)
                        .map(|()| arbolearn::root::PolicyCost::default()),
                    Weighting::Prior(priors, update) => {
                        let weights = priors
                            .get(row * actions..(row + 1) * actions)
                            .ok_or(Error::Dimensions)?;
                        update.write_visited_with_cost(actor, q, ns, weights, dest, v)
                    }
                }
                .map_err(|e| super::row_error(row, e))?;
                let Some(&request) = request else {
                    if keep_costs {
                        let transfer = matches!(weighting, Weighting::Prior(_, update) if update.value == arbolearn::root::PriorValue::Transfer);
                        let (amount, doubled) = cost.units();
                        selected.copy_from_slice(&[
                            actor as f64,
                            amount,
                            f64::from(doubled),
                            f64::from(transfer),
                        ]);
                    }
                    continue;
                };
                let slot = request as usize;
                if slot != actions {
                    if ns.get(slot).is_none_or(|&n| n == 0) {
                        return Err(Error::Root { row });
                    }
                    let probability = crate::results::sample_probability(&scratch, slot)
                        .ok_or(Error::Root { row })?;
                    if columns == 1 {
                        p.fill(probability);
                    } else {
                        let (amount, doubled) = cost.units();
                        p.copy_from_slice(&[probability, actor as f64, amount, f64::from(doubled)]);
                    }
                    selected.copy_from_slice(
                        q.get(slot * players..(slot + 1) * players)
                            .ok_or(Error::Dimensions)?,
                    );
                }
            }
            Ok(())
        };

        // Rows have the same shape and cost. Hand each worker a contiguous part of all three matrices.
        let count = workers.min(rows).min((self.visits.len() / 8192).max(1));
        let pool = Workers::new(count);
        if pool.limit == 1 {
            group(0, &mut policy, &mut value)?;
        } else {
            let width = rows.div_ceil(pool.limit);
            let mut status = vec![Ok(()); rows.div_ceil(width)];
            let jobs = policy
                .chunks_mut(width * columns)
                .zip(value.chunks_mut(width * coordinates))
                .zip(&mut status)
                .enumerate();
            pool.each(jobs, |(i, ((pi, v), result))| {
                *result = group(i * width, pi, v)
            });
            for result in status {
                result?;
            }
        }
        Ok((policy, value))
    }
}

impl<C: AsRef<[f64]>> VectorTargets<C> {
    /// Borrow this action matrix for sampling, bootstrap returns, or V-trace on a [`Discrete`](arbolearn::rl::Discrete) row index. The supplied utility must represent every saved coordinate exactly.
    ///
    /// # Errors
    ///
    /// Rejects wrong shapes, invalid probabilities, non-finite baselines and incompatible utility types.
    pub fn freeze<U: arbolearn::utility::Utility>(
        &self,
    ) -> Result<arbolearn::rl::control::FrozenPolicy<'_, U>, arbolearn::rl::control::Error> {
        use arbolearn::rl::control::{Error, FrozenPolicy};
        if self.players != usize::from(U::PLAYERS) {
            return Err(Error::WrongValueCount);
        }
        FrozenPolicy::from_payoffs(self.actions, self.policy.as_ref(), self.value.as_ref())
    }
}

impl<C: AsRef<[f64]>> super::TargetColumns<C> {
    /// Borrow these scalar search labels as a [`FrozenPolicy`](arbolearn::rl::control::FrozenPolicy). The state of each observation indexes one row.
    ///
    /// # Errors
    ///
    /// Rejects mismatched shapes, invalid probabilities, or non-finite baselines.
    pub fn freeze(
        &self,
    ) -> Result<arbolearn::rl::control::FrozenPolicy<'_>, arbolearn::rl::control::Error> {
        arbolearn::rl::control::FrozenPolicy::from_columns(
            self.actions,
            self.policy.as_ref(),
            self.value.as_ref().iter().copied(),
        )
    }
}
