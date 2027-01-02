//! Project a retained tree onto complete labels or one recorded slot per row.

use super::{Buffer, CudaDecisionBatch, CudaForest, Error, labels, shallow, support, widen};
use crate::{cuda::HostColumn, forest::estimates, planner::PlayRows, targets::Weighting};
use arbolearn::{
    root::{PriorUpdate, TreePolicy, TreeReadout, TreeRule},
    utility::{ActionEstimate, Utility},
};
use cubecl::bytes::Bytes;
use cubecl::prelude::*;

enum Output {
    Labels,
    Decisions,
    Play,
    Queries(Vec<u32>),
}

struct Projection {
    policy: Buffer,
    value: Buffer,
    status: Buffer,
}

impl CudaForest {
    /// Query the sampling probability and full player returns of one visited
    /// action per root. Use `None` for a bootstrap value. The interior and
    /// root rules run in the same device pass as [`Self::targets`]. Only
    /// one probability, two payoff vectors and a status word per row return
    /// to the host. The original forest remains reusable.
    ///
    /// # Errors
    ///
    /// As for [`crate::Forest::tree_estimates`], or if device transfer fails.
    pub fn tree_estimates<U: Utility>(
        &mut self,
        rules: TreePolicy,
        selection: &[Option<usize>],
    ) -> Result<Vec<ActionEstimate<U>>, Error> {
        self.read_estimates(rules.into(), &[], selection)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    /// Apply the same root update as [`Self::prior_targets`], reading
    /// one sampling probability, V and Q per row. Pass `None` for a bootstrap.
    ///
    /// # Errors
    ///
    /// As for [`Self::tree_estimates`] and [`Self::prior_targets`].
    pub fn prior_estimates<U: Utility>(
        &mut self,
        interior: impl Into<TreeRule>,
        priors: &[f64],
        update: impl Into<PriorUpdate>,
        selection: &[Option<usize>],
    ) -> Result<Vec<ActionEstimate<U>>, Error> {
        self.read_estimates(TreeReadout::prior(interior, update), priors, selection)
            .map(arbolearn::rl::PolicyBatch::into_estimates)
    }

    pub(crate) fn read_estimates<U: Utility>(
        &self,
        rules: TreeReadout,
        priors: &[f64],
        selection: &[Option<usize>],
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate<U>>, Error> {
        rules.check_for::<U>().map_err(|_| Error::Config)?;
        let requests = estimates::requests::<U>(self.rows, self.actions, self.players, selection)?;
        let [_, pi, values] = self.read_rows(rules, priors, Output::Queries(requests))?;
        let pi = f64::from_bytes(&pi);
        estimates::unpack(rules, self.rows, pi, f64::from_bytes(&values))
    }

    pub(crate) fn read_play(
        &self,
        rules: TreeReadout,
        priors: &[f64],
    ) -> Result<PlayRows<HostColumn>, Error> {
        let [choices, pi, value] = self.read_rows(rules, priors, Output::Play)?;
        let mut costs = Vec::new();
        let n = self.rows * self.players;
        let priced = matches!(rules.root(),arbolearn::root::BranchRule::Prior(u) if u.charges());
        let payoffs = HostColumn::new(value, n + if priced { 4 * self.rows } else { 0 })?;
        if priced {
            costs.reserve(self.rows);
            crate::DecisionBatch::unpack_charges(
                self.players,
                payoffs.as_slice().get(n..).ok_or(Error::Dimensions)?,
                &mut costs,
            )?;
        }
        Ok(PlayRows {
            actions: self.actions,
            players: self.players,
            recommendations: u32::from_bytes(&choices)
                .iter()
                .map(|&i| i64::from(i) - 1)
                .collect(),
            weights: HostColumn::new(pi, self.rows * self.actions)?,
            payoffs,
            costs,
        })
    }

    fn read_rows(
        &self,
        rules: TreeReadout,
        priors: &[f64],
        output: Output,
    ) -> Result<[Bytes; 3], Error> {
        let Projection {
            policy,
            value,
            status,
        } = self.project_rows(rules, priors, output)?;
        let buffers = self
            .client
            .read(vec![status.handle, policy.handle, value.handle])
            .map_err(|e| Error::Device(e.to_string()))?;
        let [words, pi, values] = buffers.try_into().map_err(|_| Error::Dimensions)?;
        support(u32::from_bytes(&words), self.rows, self.actions)?;
        Ok([words, pi, values])
    }

    pub(in crate::cuda::targets) fn project(
        &mut self,
        rules: TreeReadout,
        priors: &[f64],
        keep_costs: bool,
    ) -> Result<(CudaDecisionBatch, Buffer), Error> {
        let Projection {
            policy,
            value,
            status,
        } = self.project_rows(
            rules,
            priors,
            if keep_costs {
                Output::Decisions
            } else {
                Output::Labels
            },
        )?;
        let (value, priced) = if keep_costs {
            (
                value.section::<f64>(0, self.rows * self.players)?,
                Some(value),
            )
        } else {
            (value, None)
        };
        Ok((
            CudaDecisionBatch {
                scores: None,
                priced,
                client: self.client.clone(),
                actions: self.actions,
                players: self.players,
                policy,
                value,
            },
            status,
        ))
    }

    fn project_rows(
        &self,
        rules: TreeReadout,
        priors: &[f64],
        output: Output,
    ) -> Result<Projection, Error> {
        if self.single {
            self.project_as::<f32>(rules, priors, output)
        } else {
            self.project_as::<f64>(rules, priors, output)
        }
    }

    fn project_as<F: Float + crate::plan::Precision>(
        &self,
        rules: TreeReadout,
        priors: &[f64],
        output: Output,
    ) -> Result<Projection, Error> {
        debug_assert_eq!(self.single, F::SINGLE);
        let weighting = Weighting::for_tree(rules, priors, self.rows * self.actions)?;
        let (mode, parameter, k, trace_decay, prior_limit) =
            crate::targets::tree_parameters(rules.interior(), self.players)?;
        let (root_mode, root_parameter, root_k, cap) = weighting.parameters(self.players)?;
        let c = &self.client;
        let prior = matches!(weighting, Weighting::Prior(..));
        // Ordinary projections compile out the prior branch. Reuse the
        // input as an unused binding without an extra allocation.
        let prior_buffer = if prior {
            Buffer::upload(c, priors)
        } else {
            Buffer {
                handle: self.scores.handle.clone(),
                len: 0,
            }
        };
        let selected = matches!(output, Output::Queries(_));
        let collect = matches!(output, Output::Play);
        let width = if selected {
            weighting.query_width()
        } else {
            self.actions
        };
        let coordinates = if selected {
            2 * self.players
        } else if matches!(output, Output::Decisions)
            || (collect
                && matches!(rules.root(),arbolearn::root::BranchRule::Prior(u) if u.charges()))
        {
            self.players + 4
        } else {
            self.players
        };
        let policy = Buffer::allocate::<f64>(c, self.rows * width);
        let value = Buffer::allocate::<f64>(c, self.rows * coordinates);
        // Only the thread processing this row touches its request. Overwrite
        // that word with the status after consuming the requested slot.
        let status = match output {
            Output::Queries(ids) => Buffer::owned(c, ids),
            Output::Labels | Output::Play | Output::Decisions => {
                Buffer::allocate::<u32>(c, self.rows)
            }
        };
        if let Some(t) = &self.trees {
            let (grid, block) = crate::cuda::traversal(c, self.rows);
            let (frozen, data) = self.workspace(t);
            labels::launch::<F>(
                c,
                grid,
                block,
                t.params.arg(),
                t.tree.arg(),
                frozen.arg(),
                data.arg(),
                self.result.arg(),
                self.scores.arg(),
                mode,
                parameter,
                k,
                trace_decay,
                prior_limit,
                root_mode,
                root_parameter,
                root_k,
                prior_buffer.arg(),
                cap,
                policy.arg(),
                value.arg(),
                status.arg(),
                selected,
                collect,
                prior,
            );
        } else {
            let scores = if F::SINGLE {
                let scores = Buffer::allocate::<f64>(c, self.scores.len);
                widen::launch(
                    c,
                    CubeCount::Static(self.scores.len.div_ceil(256) as u32, 1, 1),
                    CubeDim::new(c, 256),
                    self.scores.arg(),
                    scores.arg(),
                );
                scores
            } else {
                self.scores.clone()
            };
            shallow::launch(
                c,
                CubeCount::Static(self.rows.div_ceil(64) as u32, 1, 1),
                CubeDim::new(c, 64),
                self.actions,
                self.players,
                self.result.arg(),
                scores.arg(),
                root_mode,
                root_parameter,
                root_k,
                prior_buffer.arg(),
                cap,
                policy.arg(),
                value.arg(),
                status.arg(),
                selected,
                collect,
                prior,
            );
        }
        Ok(Projection {
            policy,
            value,
            status,
        })
    }
}
