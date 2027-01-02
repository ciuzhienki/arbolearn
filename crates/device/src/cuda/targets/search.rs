//! Transpose the root planes on the device. Only one status word per row crosses to the host before training.

#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

use super::{Buffer, Client, CudaDecisionBatch, CudaRootBatch, Error, Rule};
use crate::cuda::{CudaRollout, CudaSearch};
use crate::{Columns, VectorTargets, kernel::revalue, plan::Plan};
use cubecl::prelude::*;

mod actions;
pub use actions::CudaActions;
mod improved;
mod project;
mod ranked;
mod snapshot;
pub(super) use improved::decision;

// Match Plan::decode, including the numerical checks for every player. Slots with no visits carry a completed prediction for the default engine output. An explicit root rule only uses visited slots.
#[cube]
fn check<F: Float>(
    row: usize,
    rows: usize,
    actions: usize,
    players: usize,
    limit: F,
    result: &[u32],
    scores: &[F],
) -> u32 {
    let err = result[rows + row];
    let mut valid = err == 0;
    let start = 3 + 2 * actions;
    let mut n = 0u32;
    for a in 0..actions {
        let offset = row + (3 + a) * rows;
        valid = valid && scores[offset].abs() <= limit;
        if result[offset] > 0 {
            n += 1;
        }
    }
    for i in 0..(actions + 2) * players {
        valid = valid && scores[row + (start + i) * rows].abs() <= limit;
    }
    if err == 2 {
        n = u32::MAX - 1;
    } else if !valid {
        n = u32::MAX;
    } else if result[row] == 0 {
        n = 0;
    }
    n
}

// One-step reports use spare rank columns for the teaching policy. A
// single-precision report needs temporary wide columns for this pass.
#[cube(launch)]
fn widen(input: &[f32], out: &mut [f64]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = input[i] as f64;
    }
}

// For one visit per path the search Q planes already contain every final return. The rank planes become scratch for the teaching policy.
#[cube(launch)]
fn shallow(
    actions: usize,
    players: usize,
    result: &[u32],
    scores: &mut [f64],
    mode: u32,
    parameter: f64,
    k: u32,
    priors: &[f64],
    cap: f64,
    policy: &mut [f64],
    value: &mut [f64],
    status: &mut [u32],
    #[comptime] selected: bool,
    #[comptime] collect: bool,
    #[comptime] prior: bool,
) {
    let row = ABSOLUTE_POS;
    let rows = status.len();
    if row < rows {
        let mut eligible = check(row, rows, actions, players, f64::MAX, result, &*scores);
        if eligible > 0 && eligible <= actions as u32 {
            let mut request = 0xffff_ffffu32;
            if comptime![selected] {
                request = status[row];
            }
            let code = if comptime![prior] {
                revalue::prior_reported(
                    rows, actions, players, row, result, scores, priors, mode, parameter, cap,
                    request, policy, value,
                )
            } else {
                revalue::reported(
                    rows, actions, players, row, result, scores, mode, parameter, k, request,
                    policy, value,
                )
            };
            if comptime![collect] && code == 0 {
                eligible = mark_play(row, rows, actions, result, policy);
            }
            eligible = revalue::projection_status(eligible, code);
        }
        status[row] = eligible;
    }
}

// Collection reuses the success word for the original recommendation.
// This format is never passed to a public label or training API.
#[cube]
fn mark_play(row: usize, rows: usize, actions: usize, result: &[u32], policy: &mut [f64]) -> u32 {
    for a in 0..actions {
        if result[row + (3 + a) * rows] == 0 {
            policy[row * actions + a] = -1.;
        }
    }
    result[row]
}

// Fuse validation, the interior pass and the full actor-dependent readout. Only the final labels and status are downloaded.
#[cube(launch)]
fn labels<F: Float>(
    params: &[u32],
    tree: &[u32],
    frozen: &[f32],
    data: &mut [f64],
    result: &[u32],
    scores: &[F],
    mode: u32,
    parameter: f64,
    k: u32,
    trace_decay: f64,
    prior_limit: f64,
    root_mode: u32,
    root_parameter: f64,
    root_k: u32,
    priors: &[f64],
    cap: f64,
    policy: &mut [f64],
    value: &mut [f64],
    status: &mut [u32],
    #[comptime] selected: bool,
    #[comptime] collect: bool,
    #[comptime] prior: bool,
) {
    let rows = status.len();
    let row = crate::kernel::rows::row(rows);
    if row < rows {
        let mut eligible = check(
            row,
            rows,
            params[1] as usize,
            params[2] as usize,
            F::max_value(),
            result,
            scores,
        );
        if eligible > 0 && eligible <= params[1] {
            let expanded = result[row + 2 * rows];
            let mut request = 0xffff_ffffu32;
            if comptime![selected] {
                request = status[row];
            }
            let code = if comptime![prior] {
                revalue::prior_targets(
                    params,
                    row,
                    expanded,
                    tree,
                    frozen,
                    data,
                    mode,
                    parameter,
                    k,
                    trace_decay,
                    prior_limit,
                    priors,
                    root_mode,
                    root_parameter,
                    cap,
                    request,
                    policy,
                    value,
                )
            } else {
                revalue::targets(
                    params,
                    row,
                    expanded,
                    tree,
                    frozen,
                    data,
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
            };
            if comptime![collect] && code == 0 {
                eligible = mark_play(row, rows, params[1] as usize, result, policy);
            }
            eligible = revalue::projection_status(eligible, code);
        }
        status[row] = eligible;
    }
}

impl<F: crate::plan::Precision + Float + CubeElement> CudaSearch<'_, F> {
    /// Run a fresh search and retain the visited slots in one player's coordinates. No Q or policy matrix crosses the host boundary. The result owns a snapshot that survives later searches. Single-precision trees widen the visited scores on the device. Double-precision trees can also use [`CudaSearch::run_decisions`] for the original improved policy.
    ///
    /// # Errors
    ///
    /// Every row must be a decision with at least one visit. Enable [`crate::Config::search_single_action`] for forced moves. Invalid coordinates, numerical failures, and bad transitions are reported as in [`Self::run_columns`] and [`crate::Columns::targets_with`].
    pub fn run_roots(&mut self, player: usize) -> Result<CudaRootBatch, Error> {
        self.check_player(player)?;
        self.launch();
        self.snapshot(player)
    }

    fn check_player(&self, player: usize) -> Result<(), Error> {
        if player >= self.model.players {
            return Err(Error::Dimensions);
        }
        Ok(())
    }

    fn snapshot(&self, player: usize) -> Result<CudaRootBatch, Error> {
        self.source().snapshot(player, None)
    }
}

impl<F: crate::plan::Precision + CubeElement> CudaSearch<'_, F> {
    fn source(&self) -> Source<'_, F> {
        Source {
            precision: std::marker::PhantomData,
            client: &self.model.client,
            rows: self.rows,
            actions: self.model.actions,
            players: self.model.players,
            result: &self.result,
            scores: &self.scores,
        }
    }
}

struct Trees {
    params: Buffer,
    tree: Buffer,
    data: Buffer,
}

/// Numeric trees, parameters, and results retained on one CUDA device. The source table, network and latent state buffers can be released.
pub struct CudaForest {
    single: bool,
    client: Client,
    plan: Plan,
    rows: usize,
    actions: usize,
    players: usize,
    trees: Option<Trees>,
    result: Buffer,
    scores: Buffer,
}

impl CudaForest {
    pub(in crate::cuda) fn freeze<F: crate::plan::Precision + CubeElement>(
        search: CudaSearch<'_, F>,
    ) -> Self {
        let mut plan = search.plan;
        // The CPU decoder only needs the shape of the original report.
        plan.params.truncate(crate::plan::HEADER);
        plan.params.shrink_to_fit();
        plan.reals = Vec::new();
        let trees = (!plan.root_only).then_some(Trees {
            params: search.params,
            tree: search.tree,
            data: search.data,
        });
        Self {
            single: F::SINGLE,
            client: search.model.client.clone(),
            plan,
            rows: search.rows,
            actions: search.model.actions,
            players: search.model.players,
            trees,
            result: search.result,
            scores: search.scores,
        }
    }

    // Choose a precision once for the entire pass. The stored scores and
    // data have exactly that element type, as set by freeze.
    fn source<F: crate::plan::Precision>(&self) -> Source<'_, F> {
        debug_assert_eq!(self.single, F::SINGLE);
        Source {
            precision: std::marker::PhantomData,
            client: &self.client,
            rows: self.rows,
            actions: self.actions,
            players: self.players,
            result: &self.result,
            scores: &self.scores,
        }
    }

    fn workspace(&self, trees: &Trees) -> (Buffer, Buffer) {
        if self.single {
            (
                trees.data.clone(),
                Buffer::allocate::<f64>(&self.client, revalue::scratch_len(&self.plan.params)),
            )
        } else {
            (
                Buffer::owned::<f32>(&self.client, Vec::new()),
                trees.data.clone(),
            )
        }
    }

    /// Size of the retained tree buffers in bytes. One-step forests retain only the original report. For single precision each deep read uses temporary double storage for one Q per node and player plus one policy row per tree. A one-step read can use a widened report.
    pub fn tree_bytes(&self) -> usize {
        self.trees.as_ref().map_or(0, |t| {
            t.tree.len * size_of::<u32>()
                + t.data.len
                    * if self.single {
                        size_of::<f32>()
                    } else {
                        size_of::<f64>()
                    }
        })
    }

    /// Read back the original search output. As for [`CudaSearch::run_columns`], reports bad model outputs, numerical failures, and read errors.
    pub fn columns(&self) -> Result<Columns, Error> {
        crate::cuda::read_results(
            &self.client,
            &self.plan,
            &self.result,
            &self.scores,
            self.single,
        )
    }

    /// As [`crate::Forest::targets`]. Each actor selects one root policy. Return its probabilities and the expected returns for all players on the host.
    ///
    /// # Errors
    ///
    /// Invalid searches, insufficient visited support, invalid rules, non-finite returns and device read failures.
    pub fn targets(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        root: Rule,
    ) -> Result<VectorTargets, Error> {
        let labels = self.read_targets(interior, root)?;
        Ok(VectorTargets {
            actions: labels.actions,
            players: labels.players,
            policy: labels.policy.into_vec(),
            value: labels.value.into_vec(),
        })
    }

    /// As for [`crate::Forest::revalue`], returning an independent GPU snapshot. Only status words cross the host boundary. Every call starts at the original predictions and keeps the visit counts fixed.
    ///
    /// # Errors
    ///
    /// Checks the original search outputs as in [`CudaSearch::run_roots`], plus player, rule, eligible interior moves, and the new returns.
    pub fn revalue(
        &mut self,
        player: usize,
        interior: impl Into<arbolearn::root::TreeRule>,
    ) -> Result<CudaRootBatch, Error> {
        let (mode, parameter, k, trace_decay, prior_limit) =
            crate::targets::tree_parameters(interior, self.players)?;
        let pass = self.trees.as_ref().map(|t| {
            let (frozen, data) = self.workspace(t);
            Pass {
                params: &t.params,
                tree: &t.tree,
                frozen,
                data,
                mode,
                parameter,
                k,
                trace_decay,
                prior_limit,
            }
        });
        if self.single {
            self.source::<f32>().snapshot(player, pass)
        } else {
            self.source::<f64>().snapshot(player, pass)
        }
    }
}

struct Pass<'a> {
    params: &'a Buffer,
    tree: &'a Buffer,
    frozen: Buffer,
    data: Buffer,
    mode: u32,
    parameter: f64,
    k: u32,
    trace_decay: f64,
    prior_limit: f64,
}

struct Source<'a, F = f64> {
    precision: std::marker::PhantomData<F>,
    client: &'a Client,
    rows: usize,
    actions: usize,
    players: usize,
    result: &'a Buffer,
    scores: &'a Buffer,
}

pub(super) fn support(words: &[u32], rows: usize, actions: usize) -> Result<usize, Error> {
    if words.len() != rows {
        return Err(Error::Dimensions);
    }
    let mut min_eligible = actions;
    let mut empty = None;
    let mut projection = None;
    // A fused launch still has three logical phases. Finish checking the
    // search before reporting an empty root, then take the first readout
    // error in row order, as in Columns::check_decisions and Forest::evaluate.
    for (row, &n) in words.iter().enumerate() {
        if n == u32::MAX - 1 {
            return Err(Error::Transition { row });
        }
        if n == u32::MAX {
            return Err(Error::Numerical { row });
        }
        if n == 0 && empty.is_none() {
            empty = Some(row);
        }
        if projection.is_none() && n > actions as u32 {
            projection = Some(if n == u32::MAX - 2 {
                Error::Config
            } else if n == u32::MAX - 3 {
                Error::Root { row }
            } else {
                Error::Numerical { row }
            });
        }
        min_eligible = min_eligible.min(n as usize);
    }
    if let Some(row) = empty {
        return Err(Error::Root { row });
    }
    projection.map_or(Ok(min_eligible), Err)
}

impl<
    M: crate::TypedDynamics<S>,
    S: crate::StateScalar + CubeElement,
    F: crate::plan::Precision + Float + CubeElement,
> CudaRollout<'_, M, F, S>
{
    /// As [`CudaSearch::run_roots`] for a recurrent model, including a warp running a latent network.
    pub fn run_roots(&mut self, player: usize) -> Result<CudaRootBatch, Error> {
        self.batch.check_player(player)?;
        self.launch();
        self.batch.snapshot(player)
    }
}
