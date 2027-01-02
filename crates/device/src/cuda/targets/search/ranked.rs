//! Transfer all root evidence in a single read. One workspace is enough
//! for any number of passes. Only the root Q planes need separate storage.

use super::{Buffer, CudaForest, Error, check, revalue, support};
use crate::{RevaluedRoot, forest::ranked::Passes, targets::tree_parameters};
use arbolearn::{
    root::{TreeProfile, TreeRule},
    utility::Utility,
};
use cubecl::prelude::*;

#[cube(launch)]
fn evidence<F: Float>(
    actions: usize,
    players: usize,
    actor_start: usize,
    result: &[u32],
    scores: &[F],
    actors: &[u32],
    info: &mut [u32],
    q: &mut [f64],
    status: &mut [u32],
) {
    let row = ABSOLUTE_POS;
    let rows = status.len() / 2;
    if row < rows {
        status[rows + row] = 0;
        status[row] = check(row, rows, actions, players, F::max_value(), result, scores);
        info[row] = actors[actor_start + row];
        info[rows + row] = result[row];
        let start = 3 + 2 * actions;
        for a in 0..actions {
            let slot = row * actions + a;
            info[2 * rows + slot] = result[(3 + a) * rows + row];
            for p in 0..players {
                let column = start + (2 + a) * players + p;
                q[slot * players + p] = f64::cast_from(scores[row + column * rows]);
            }
        }
    }
}

impl CudaForest {
    /// As [`crate::Forest::revalue_many`]. Back up each distinct interior
    /// rule on the device. Return the root evidence for all rules to the
    /// host together. No latent states or interior nodes are downloaded.
    ///
    /// # Errors
    ///
    /// As for [`crate::Forest::revalue_many`], plus device read failures.
    pub fn revalue_many<U: Utility, const N: usize>(
        &mut self,
        rules: [TreeRule; N],
        priors: &[f64],
    ) -> Result<Vec<RevaluedRoot<U, N>>, Error> {
        self.revalue_profiles(rules.map(TreeProfile::from), priors)
    }

    /// As [`crate::Forest::revalue_profiles`], with one device pass per
    /// distinct profile and one transfer of the resulting root values.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue_many`] and [`TreeProfile::check_for`].
    pub fn revalue_profiles<U: Utility, const N: usize>(
        &mut self,
        rules: [TreeProfile; N],
        priors: &[f64],
    ) -> Result<Vec<RevaluedRoot<U, N>>, Error> {
        let plan = Passes::new::<U>(rules, self.players, self.rows * self.actions, priors)?;
        if self.single {
            self.read_evidence::<f32, U, N>(plan, priors)
        } else {
            self.read_evidence::<f64, U, N>(plan, priors)
        }
    }

    fn read_evidence<F: Float, U: Utility, const N: usize>(
        &self,
        plan: Passes<N>,
        priors: &[f64],
    ) -> Result<Vec<RevaluedRoot<U, N>>, Error> {
        let (client, rows, actions, players) =
            (&self.client, self.rows, self.actions, self.players);
        let count = rows * actions * players;
        let status = Buffer::allocate::<u32>(client, rows * 2);
        let info = Buffer::allocate::<u32>(client, rows * (actions + 2));
        let original = Buffer::allocate::<f64>(client, count);
        let (actors, offset) = if let Some(trees) = &self.trees {
            (&trees.tree, 2 * self.plan.params[3] as usize)
        } else {
            (&self.result, (3 + actions) * rows)
        };
        evidence::launch::<F>(
            client,
            CubeCount::Static(rows.div_ceil(128) as u32, 1, 1),
            CubeDim::new(client, 128),
            actions,
            players,
            offset,
            self.result.arg(),
            self.scores.arg(),
            actors.arg(),
            info.arg(),
            original.arg(),
            status.arg(),
        );
        let mut outputs = vec![status.handle.clone(), info.handle, original.handle];
        if let Some(trees) = &self.trees {
            let (frozen, data) = self.workspace(trees);
            // Each update checks the previous status before traversing a tree.
            // Passing the player count requests all coordinates from row().
            for (index, &rule) in plan.distinct.iter().enumerate() {
                let pass = u32::try_from(index + 1)
                    .ok()
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(Error::Dimensions)?;
                let (mode, parameter, k, trace_decay, prior_limit) =
                    tree_parameters(rule.root_player, players)?;
                let (other_mode, other_parameter, other_k, other_trace, other_limit) =
                    tree_parameters(rule.others, players)?;
                let values = Buffer::allocate::<f64>(client, count);
                let (grid, block) = crate::cuda::traversal(client, rows);
                revalue::update::launch(
                    client,
                    grid,
                    block,
                    trees.params.arg(),
                    trees.tree.arg(),
                    frozen.arg(),
                    data.arg(),
                    self.result.arg(),
                    status.arg(),
                    pass,
                    players,
                    mode,
                    parameter,
                    k,
                    trace_decay,
                    prior_limit,
                    other_mode,
                    other_parameter,
                    other_k,
                    other_trace,
                    other_limit,
                    values.arg(),
                );
                outputs.push(values.handle);
            }
        }
        let buffers = client
            .read(outputs)
            .map_err(|e| Error::Device(e.to_string()))?;
        let [status, info, values, backups @ ..] = buffers.as_slice() else {
            return Err(Error::Dimensions);
        };
        // Report any invalid search first. Among the remaining failures,
        // order by pass, then row. No intermediate host fence is needed.
        let (gather, failures) = u32::from_bytes(status)
            .split_at_checked(rows)
            .ok_or(Error::Dimensions)?;
        support(gather, rows, actions)?;
        if let Some((row, &tag)) = failures
            .iter()
            .enumerate()
            .filter(|(_, tag)| **tag != 0)
            .min_by_key(|(_, tag)| **tag >> 2)
        {
            crate::forest::check_pass(row, tag & 3)?;
        }
        let (actors, rest) = u32::from_bytes(info)
            .split_at_checked(rows)
            .ok_or(Error::Dimensions)?;
        let (choices, visits) = rest.split_at_checked(rows).ok_or(Error::Dimensions)?;
        let roots = actors
            .iter()
            .zip(choices)
            .map(|(&p, &choice)| (p, i64::from(choice) - 1));
        let passes: Vec<_> = backups.iter().map(|b| f64::from_bytes(b)).collect();
        plan.decode(
            roots,
            actions,
            visits,
            f64::from_bytes(values),
            priors,
            &passes,
        )
    }
}
