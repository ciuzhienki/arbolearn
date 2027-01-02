//! Write root scores directly into the final resident snapshot. Each block
//! synchronizes only its status words before the next workspace is allocated.

#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

use super::{Buffer, Client, CudaRootBatch, Error, Pass, Plan, Source, check, revalue, support};
use crate::cuda::{
    CudaModel, CudaTable,
    targets::{Support, dimensions},
};
use crate::{
    Config, Root, StateScalar, TypedDynamics,
    plan::{self, Precision},
};
use cubecl::{bytes::Bytes, prelude::*};

#[cube(launch)]
fn gather<F: Float>(
    actions: usize,
    players: usize,
    player: usize,
    offset: usize,
    masked: f64,
    result: &[u32],
    scores: &[F],
    q: &mut [f64],
    counts: &mut [u32],
    status: &mut [u32],
) {
    let row = ABSOLUTE_POS;
    let rows = status.len();
    if row < rows {
        status[row] = check(row, rows, actions, players, F::max_value(), result, scores);
        let start = 3 + 2 * actions;
        for a in 0..actions {
            let visits = result[row + (3 + a) * rows];
            let output = (offset + row) * actions + a;
            counts[output] = visits;
            q[output] = if visits > 0 {
                f64::cast_from(scores[row + (start + (a + 2) * players + player) * rows])
            } else {
                masked
            };
        }
    }
}

struct Output {
    scores: Buffer,
    counts: Buffer,
}

impl Output {
    fn new(client: &Client, rows: usize, actions: usize) -> Result<Self, Error> {
        // Planning already bounds the larger result and score planes.
        let slots = rows * actions;
        dimensions(rows, slots)?;
        Ok(Self {
            scores: Buffer::allocate::<f64>(client, slots),
            counts: Buffer::allocate::<u32>(client, slots),
        })
    }

    fn finish(
        self,
        client: &Client,
        rows: usize,
        actions: usize,
        words: &[u32],
    ) -> Result<CudaRootBatch, Error> {
        let min_eligible = support(words, rows, actions)?;
        Ok(CudaRootBatch::resident(
            client.clone(),
            actions,
            Support {
                rows,
                min_eligible,
                missing_visits: None,
            },
            self.scores,
            self.counts,
        ))
    }
}

impl<F: Float> Source<'_, F> {
    pub(super) fn snapshot(
        &self,
        player: usize,
        pass: Option<Pass<'_>>,
    ) -> Result<CudaRootBatch, Error> {
        if player >= self.players {
            return Err(Error::Dimensions);
        }
        let output = Output::new(self.client, self.rows, self.actions)?;
        let words = self.gather(player, &output, 0, pass)?;
        output.finish(
            self.client,
            self.rows,
            self.actions,
            u32::from_bytes(&words),
        )
    }

    fn gather(
        &self,
        player: usize,
        output: &Output,
        offset: usize,
        pass: Option<Pass<'_>>,
    ) -> Result<Bytes, Error> {
        let (client, actions, players) = (self.client, self.actions, self.players);
        let Output { scores, counts } = output;
        let status = Buffer::allocate::<u32>(client, self.rows);
        gather::launch::<F>(
            client,
            CubeCount::Static(self.rows.div_ceil(128) as u32, 1, 1),
            CubeDim::new(client, 128),
            actions,
            players,
            player,
            offset,
            f64::NEG_INFINITY,
            self.result.arg(),
            self.scores.arg(),
            scores.arg(),
            counts.arg(),
            status.arg(),
        );
        if let Some(pass) = pass {
            let (grid, block) = crate::cuda::traversal(client, self.rows);
            revalue::update::launch(
                client,
                grid,
                block,
                pass.params.arg(),
                pass.tree.arg(),
                pass.frozen.arg(),
                pass.data.arg(),
                self.result.arg(),
                status.arg(),
                0u32,
                player,
                pass.mode,
                pass.parameter,
                pass.k,
                pass.trace_decay,
                pass.prior_limit,
                pass.mode,
                pass.parameter,
                pass.k,
                pass.trace_decay,
                pass.prior_limit,
                scores.arg(),
            );
        }
        client
            .read_one(status.handle)
            .map_err(|e| Error::Device(e.to_string()))
    }
}

impl<F: Float + Precision + CubeElement> CudaTable<'_, F> {
    fn root_blocks(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
        player: usize,
        mut run: impl FnMut(Plan, usize, usize, &Output) -> Result<Bytes, Error>,
    ) -> Result<CudaRootBatch, Error> {
        let actions = self.table.actions();
        let (output, words) = plan::chunks(
            &self.table,
            roots,
            config,
            limit,
            || {
                if player >= self.table.players() {
                    return Err(Error::Dimensions);
                }
                Ok((
                    Output::new(&self.client, roots.len(), actions)?,
                    Vec::with_capacity(roots.len()),
                ))
            },
            |(output, words), plan, offset, rows| {
                let status = run(plan, offset, rows, output)?;
                let block = u32::from_bytes(&status);
                if block.len() != rows {
                    return Err(Error::Dimensions);
                }
                words.extend_from_slice(block);
                Ok(())
            },
        )?;
        // The full status order preserves error priority even if an empty
        // decision precedes a transition failure in another workspace.
        output.finish(&self.client, roots.len(), actions, &words)
    }

    /// Keep visited scores and counts on the GPU as in [`crate::cuda::CudaSearch::run_roots`].
    /// Only the search workspace is limited to `limit` trees. The returned
    /// snapshot holds one double and one visit count per input action slot.
    /// All roots share the same validation, noise schedule and error indices.
    /// A limit of zero gives [`Error::Config`].
    pub fn search_roots_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
        player: usize,
    ) -> Result<CudaRootBatch, Error> {
        if limit >= roots.len() && limit != 0 {
            return self.prepare(roots, config)?.run_roots(player);
        }
        self.root_blocks(
            roots,
            config,
            limit,
            player,
            |plan, offset, rows, output| {
                let mut batch = self.allocate(plan, rows);
                batch.launch();
                batch.source().gather(player, output, offset, None)
            },
        )
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaModel<'_, M, F, S>
{
    /// As [`CudaTable::search_roots_bounded`], also bounding the recurrent
    /// state workspace. The original batch determines the kernel schedule.
    pub fn search_roots_bounded(
        &self,
        roots: &[Root],
        config: Config,
        limit: usize,
        player: usize,
    ) -> Result<CudaRootBatch, Error> {
        if limit >= roots.len() && limit != 0 {
            return self.prepare(roots, config)?.run_roots(player);
        }
        self.roots.root_blocks(
            roots,
            config,
            limit,
            player,
            |plan, offset, rows, output| {
                let mut rollout = self.allocate(plan, config, roots.len(), offset, rows)?;
                rollout.launch();
                rollout.batch.source().gather(player, output, offset, None)
            },
        )
    }
}
