//! Revalue the explored subtrees, then fit the root to an explicit prior.

use super::{Forest, VectorTargets, revalue};
use crate::{DecisionBatch, Error};
use arbolearn::{
    root::{PolicyCost, PriorUpdate, PriorValue, TreeReadout, TreeRule},
    utility::{ActionEstimate, Utility},
};

impl Forest {
    pub(super) fn decision_actors(&self) -> impl Iterator<Item = u32> + '_ {
        self.actors
            .iter()
            .chain(
                self.blocks
                    .iter()
                    .flat_map(|b| revalue::actors(&b.header, &b.tree)),
            )
            .copied()
    }

    /// Apply [`arbolearn::root::TreeReadout::prior`] on the retained trees.
    /// Supply one prior per original slot in row-major order. Only
    /// visited slots contribute to the reference distribution. Repeating
    /// this call with another prior leaves the original report intact.
    /// For V-trace with raw rewards and a regularized value, use
    /// [`Self::prior_decisions`] to retain the root charges.
    ///
    /// # Errors
    ///
    /// As for [`Self::targets_parallel`] and [`crate::Columns::prior_targets`].
    pub fn prior_targets(
        &mut self,
        interior: impl Into<TreeRule>,
        priors: &[f64],
        update: impl Into<PriorUpdate>,
        workers: usize,
    ) -> Result<VectorTargets, Error> {
        self.read_labels(TreeReadout::prior(interior, update), priors, workers)
    }

    /// Keep both the labels and each sampled branch's KL charge. Use
    /// raw environment rewards with the result's [`DecisionBatch::vtrace`]
    /// and [`DecisionBatch::advantages`]. Bootstrap roots supply V only.
    ///
    /// # Errors
    ///
    /// As for [`Self::prior_targets`] and [`Self::decisions_parallel`].
    pub fn prior_decisions(
        &mut self,
        interior: impl Into<TreeRule>,
        priors: &[f64],
        update: impl Into<PriorUpdate>,
        workers: usize,
    ) -> Result<DecisionBatch, Error> {
        let update = update.into();
        if !update.charges() {
            return self
                .prior_targets(interior, priors, update, workers)?
                .try_into();
        }
        let rules = TreeReadout::prior(interior, update);
        let (policy, packed) = self.project_rows(rules, priors, &[], workers, true)?;
        let sizes = self
            .actors
            .iter()
            .map(|_| 1)
            .chain(self.blocks.iter().map(|b| b.expanded.len()));
        DecisionBatch::priced(
            self.original.actions,
            self.original.players,
            policy,
            &packed,
            sizes,
        )
    }

    /// Read action probabilities, V and Q under the same update as
    /// [`Self::prior_targets`]. A `None` action asks for V alone.
    ///
    /// # Errors
    ///
    /// As for [`Self::prior_targets`] and [`Self::tree_estimates`].
    pub fn prior_estimates<U: Utility>(
        &mut self,
        interior: impl Into<TreeRule>,
        priors: &[f64],
        update: impl Into<PriorUpdate>,
        selection: &[Option<usize>],
        workers: usize,
    ) -> Result<Vec<ActionEstimate<U>>, Error> {
        self.read_estimates(
            TreeReadout::prior(interior, update),
            priors,
            selection,
            workers,
        )
        .map(arbolearn::rl::PolicyBatch::into_estimates)
    }
}

impl DecisionBatch {
    pub(crate) fn unpack_charges(
        players: usize,
        terms: &[f64],
        costs: &mut Vec<PolicyCost>,
    ) -> Result<(), Error> {
        let (terms, remainder) = terms.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(Error::Dimensions);
        }
        for &[actor, amount, doubled, transfer] in terms {
            let invalid = || Error::Root { row: costs.len() };
            if !(0.0..players as f64).contains(&actor)
                || actor.fract() != 0.
                || !matches!(doubled, 0. | 1.)
                || !matches!(transfer, 0. | 1.)
            {
                return Err(invalid());
            }
            let objective = if transfer == 1. {
                PriorValue::Transfer
            } else {
                PriorValue::Soft
            };
            let cost = PolicyCost::from_units(actor as usize, objective, amount, doubled == 1.)
                .map_err(|_| invalid())?;
            costs.push(cost);
        }
        Ok(())
    }

    pub(crate) fn priced(
        actions: usize,
        players: usize,
        policy: Vec<f64>,
        mut packed: &[f64],
        sizes: impl IntoIterator<Item = usize>,
    ) -> Result<Self, Error> {
        let rows = policy.len() / actions;
        if packed.len() != rows * (players + 4) {
            return Err(Error::Dimensions);
        }
        let mut value = Vec::with_capacity(rows * players);
        let mut costs = Vec::with_capacity(rows);
        for count in sizes {
            let block = packed
                .split_off(..count * (players + 4))
                .ok_or(Error::Dimensions)?;
            let (payoffs, terms) = block.split_at(count * players);
            value.extend_from_slice(payoffs);
            Self::unpack_charges(players, terms, &mut costs)?;
        }
        if !packed.is_empty() {
            return Err(Error::Dimensions);
        }
        DecisionBatch::try_from(VectorTargets {
            actions,
            players,
            policy,
            value,
        })?
        .with_costs(costs)
    }
}
