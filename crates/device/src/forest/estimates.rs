//! Read one recorded action per decision without materializing a full policy table.

use super::{Error, Forest, Utility, revalue};
use crate::targets::Weighting;
use arbolearn::{
    rl::PolicyBatch,
    root::{BranchRule, PolicyCost, PriorValue, TreePolicy, TreeReadout},
    utility::ActionEstimate,
};

pub(crate) fn requests<U: Utility>(
    rows: usize,
    actions: usize,
    players: usize,
    selection: &[Option<usize>],
) -> Result<Vec<u32>, Error> {
    if rows == 0
        || selection.len() != rows
        || players != usize::from(U::PLAYERS)
        || players == 0
        || actions >= u32::MAX as usize
    {
        return Err(Error::Dimensions);
    }
    selection
        .iter()
        .enumerate()
        .map(|(row, slot)| match *slot {
            None => Ok(actions as u32),
            Some(a) if a < actions => Ok(a as u32),
            Some(_) => Err(Error::Root { row }),
        })
        .collect()
}

pub(crate) fn unpack<U: Utility>(
    rules: TreeReadout,
    rows: usize,
    probabilities: &[f64],
    values: &[f64],
) -> Result<PolicyBatch<ActionEstimate<U>>, Error> {
    let objective = match rules.root() {
        BranchRule::Weighted(_) => PriorValue::Expected,
        BranchRule::Prior(update) => update.value,
    };
    let width = if objective == PriorValue::Expected {
        1
    } else {
        4
    };
    let players = usize::from(U::PLAYERS);
    if players == 0
        || rows.checked_mul(width) != Some(probabilities.len())
        || rows.checked_mul(2 * players) != Some(values.len())
    {
        return Err(Error::Dimensions);
    }
    probabilities
        .chunks_exact(width)
        .zip(values.chunks_exact(2 * players))
        .enumerate()
        .map(|(row, (report, pair))| {
            let (probability, cost) = match *report {
                [p] => (p, PolicyCost::default()),
                [p, actor, amount, doubled]
                    if (0.0..players as f64).contains(&actor)
                        && actor.fract() == 0.
                        && (doubled == 0. || doubled == 1.) =>
                {
                    let cost =
                        PolicyCost::from_units(actor as usize, objective, amount, doubled == 1.)
                            .map_err(|_| Error::Root { row })?;
                    (p, cost)
                }
                _ => return Err(Error::Root { row }),
            };
            if !(0.0..=1.0).contains(&probability) {
                return Err(Error::Root { row });
            }
            let read = |x: &[f64]| {
                let v: U = crate::results::coordinates(x).ok_or(Error::Dimensions)?;
                if !(0..U::PLAYERS).all(|p| x.get(usize::from(p)) == Some(&v.of(p))) {
                    return Err(Error::Root { row });
                }
                Ok(v)
            };
            let (v, q) = pair.split_at(players);
            Ok((
                ActionEstimate {
                    value: read(v)?,
                    q: read(q)?,
                    probability,
                },
                cost,
            ))
        })
        .collect()
}

impl Forest {
    /// Back up the visited trees and query one action per row. `None` requests
    /// a bootstrap baseline. Each probability matches sampling the acting
    /// player's [`Self::targets`] row. The baseline keeps the original policy
    /// expectation for every player. Only the selected probabilities,
    /// baselines and Q values are materialized.
    ///
    /// # Errors
    ///
    /// As for [`Self::targets_parallel`]. Each selected slot needs a visit
    /// even when it has zero policy mass. Every value and Q must be
    /// representable by `U`. The first row has index zero.
    pub fn tree_estimates<U: Utility>(
        &mut self,
        rules: TreePolicy,
        selection: &[Option<usize>],
        workers: usize,
    ) -> Result<Vec<ActionEstimate<U>>, Error> {
        self.read_estimates(rules.into(), &[], selection, workers)
            .map(PolicyBatch::into_estimates)
    }

    pub(crate) fn read_estimates<U: Utility>(
        &mut self,
        rules: TreeReadout,
        priors: &[f64],
        selection: &[Option<usize>],
        workers: usize,
    ) -> Result<PolicyBatch<ActionEstimate<U>>, Error> {
        rules.check_for::<U>().map_err(|_| Error::Config)?;
        let c = &self.original;
        let slots = requests::<U>(c.action.len(), c.actions, c.players, selection)?;
        let (probabilities, values) = self.project_rows(rules, priors, &slots, workers, false)?;
        unpack(rules, selection.len(), &probabilities, &values)
    }

    // Empty requests mean dense labels. The query path uses one slot per
    // decision, allowing different paths for bootstraps and sampled actions.
    pub(super) fn project_rows(
        &mut self,
        rules: TreeReadout,
        priors: &[f64],
        slots: &[u32],
        workers: usize,
        keep_costs: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let weighting = Weighting::for_tree(rules, priors, self.original.visits.len())?;
        self.original.check_decisions(0)?;
        let (mode, parameter, k, trace_decay, prior_limit) =
            crate::targets::tree_parameters(rules.interior(), self.original.players)?;
        if !self.actors.is_empty() {
            return self
                .original
                .project(&self.actors, weighting, workers, slots, keep_costs);
        }
        let (root_mode, root_parameter, root_k, cap) =
            weighting.parameters(self.original.players)?;
        let actions = self.original.actions;
        let rows = self.original.action.len();
        let (width, coordinates) = if slots.is_empty() {
            (
                self.original.actions,
                self.original.players + if keep_costs { 4 } else { 0 },
            )
        } else {
            (weighting.query_width(), 2 * self.original.players)
        };
        let mut policy = vec![0.; rows * width];
        let mut value = vec![0.; rows * coordinates];
        let mut probabilities = policy.as_mut_slice();
        let mut payoffs = value.as_mut_slice();
        let outputs = |offset, n: usize| {
            Ok((
                offset,
                probabilities
                    .split_off_mut(..n * width)
                    .ok_or(Error::Dimensions)?,
                payoffs
                    .split_off_mut(..n * coordinates)
                    .ok_or(Error::Dimensions)?,
            ))
        };
        self.evaluate(
            workers,
            outputs,
            |block, row, n, (offset, policy, value)| {
                let request = if slots.is_empty() {
                    u32::MAX
                } else if let Some(&slot) = slots.get(*offset + row) {
                    slot
                } else {
                    return 3;
                };
                if let Weighting::Prior(whole, _) = weighting {
                    let Some(block_priors) = whole.get(*offset * actions..) else {
                        return 1;
                    };
                    return revalue::prior_targets(
                        block.header,
                        row,
                        n,
                        block.tree,
                        block.frozen,
                        block.data,
                        mode,
                        parameter,
                        k,
                        trace_decay,
                        prior_limit,
                        block_priors,
                        root_mode,
                        root_parameter,
                        cap,
                        request,
                        policy,
                        value,
                    );
                }
                revalue::targets(
                    block.header,
                    row,
                    n,
                    block.tree,
                    block.frozen,
                    block.data,
                    mode,
                    parameter,
                    k,
                    trace_decay,
                    prior_limit,
                    root_mode,
                    root_parameter,
                    root_k,
                    request,
                    policy,
                    value,
                )
            },
        )?;
        Ok((policy, value))
    }
}
