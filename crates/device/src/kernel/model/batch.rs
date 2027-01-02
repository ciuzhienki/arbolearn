//! Advance small CPU blocks together, then gather one ordered batch for the predictor.

use super::*;
use crate::{
    BatchedModel, CallbackError, Error, Expansion, TransitionBatch, plan::Plan, recurrent::Replies,
    results::Output, workers::Workers,
};
use std::{collections::HashMap, hash::Hash};

pub(crate) const BLOCK: usize = 32;

struct Pending {
    row: usize,
    parent: usize,
    action: usize,
    slot: usize,
    branch: bool,
}

struct Trees {
    offset: usize,
    d: Dims,
    plan: Plan,
    reals: Vec<Real>,
    tree: Vec<u32>,
    data: Vec<Real>,
    out: Vec<u32>,
    scores: Vec<Real>,
    visits: Vec<u32>,
    pending: Vec<Pending>,
    failure: Option<Error>,
}

impl Trees {
    fn new<S>(model: &BatchedModel<S, Real>, mut plan: Plan, offset: usize) -> Self {
        let reals = <Real as crate::plan::Precision>::parameters(std::mem::take(&mut plan.reals));
        let d = dims(&plan.params);
        let mut tree = vec![0; plan.tree];
        let mut data = vec![0.; plan.data];
        let mut out = vec![0; plan.result];
        let mut scores = vec![0.; plan.scores];
        for row in 0..d.b {
            begin(
                d,
                row,
                &plan.params,
                &reals,
                &model.table.index,
                &model.table.weights,
                &model.table.values,
                &mut tree,
                &mut data,
                &mut out,
                &mut scores,
            );
        }
        Self {
            offset,
            d,
            plan,
            reals,
            tree,
            data,
            out,
            scores,
            visits: vec![0; d.b],
            pending: Vec::with_capacity(d.b),
            failure: None,
        }
    }

    // Finish the previous expansions and descend again while these trees are hot. No state object or model reference crosses a thread boundary.
    fn advance(&mut self, batch: &Replies) {
        let d = self.d;
        let (params, reals) = (&self.plan.params, &self.reals);
        let tree = &mut self.tree;
        let data = &mut self.data;
        let out = &mut self.out;
        let scores = &mut self.scores;
        for Pending {
            row,
            parent,
            action,
            slot,
            branch,
        } in self.pending.drain(..)
        {
            let child = &batch.records[slot];
            out[row + 2 * d.b] += 1;
            let leaf = allocate_node(d, tree, row, branch, out[row + 2 * d.b] as usize);
            let actor = if child.chance { d.p } else { child.player };
            if child.player >= d.p
                || !install(
                    d,
                    action,
                    slot,
                    parent,
                    leaf,
                    actor,
                    child.discount,
                    tree,
                    data,
                    &batch.reward,
                    &batch.value,
                    &batch.prior,
                    false,
                )
            {
                self.failure = Some(Error::Transition {
                    row: self.offset + row,
                });
                return;
            }
            tree[leaf] = child.handle;
            backup::backup(d, row, params, reals, tree, data, out, scores, leaf, true);
            self.visits[row] = next_visit(
                d,
                row,
                params,
                reals,
                tree,
                data,
                out,
                scores,
                self.visits[row],
            );
        }
        for (row, visit) in self.visits.iter_mut().enumerate() {
            let (parent, action, branch) =
                seek(d, row, params, reals, tree, data, out, scores, visit);
            if action < d.a {
                self.pending.push(Pending {
                    row,
                    parent,
                    action,
                    slot: 0,
                    branch,
                });
            }
        }
    }

    fn finish<T: Output>(mut self) -> Result<T, Error> {
        for (row, &visits) in self.visits.iter().enumerate() {
            let report = if visits == 0 {
                unvisited
            } else {
                policy::finish
            };
            report(
                self.d,
                row,
                &self.tree,
                &self.data,
                &mut self.out,
                &mut self.scores,
                &self.plan.params,
                &self.reals,
            );
        }
        self.plan
            .finish(&self.out, &self.scores, self.tree, self.data)
            .map_err(|e| match e {
                Error::Numerical { row } => Error::Numerical {
                    row: self.offset + row,
                },
                Error::Transition { row } => Error::Transition {
                    row: self.offset + row,
                },
                other => other,
            })
    }
}

pub(crate) fn run<S, E, T: Output, K: Eq + Hash>(
    model: &BatchedModel<S, Real>,
    plans: Vec<Plan>,
    rows: &crate::plan::Rows,
    workers: usize,
    key: Option<&dyn Fn(&S) -> K>,
    predict: &mut impl FnMut(&[Expansion<'_, S>], &mut TransitionBatch<S>) -> Result<(), E>,
) -> Result<T, CallbackError<E>> {
    let (players, actions) = (model.table.players, model.table.actions);
    let mut n = 0;
    let mut blocks = Vec::with_capacity(plans.len());
    for plan in plans {
        let trees = Trees::new(model, plan, n);
        n += trees.d.b;
        blocks.push(trees);
    }
    let save = blocks.iter().any(|t| t.d.depth > 1);
    // Starting a job on every prediction round is expensive when the model and caller already do most of the work. Cache hits stay in the driver. The pool amortizes thread startup.
    let grain = if key.is_some() { 256 } else { 4096 };
    let grain = if cfg!(feature = "pool") {
        grain
    } else {
        4 * grain
    };
    let jobs = n * actions / grain;
    let workers = Workers::new(workers.min(blocks.len()).min(jobs).max(1));
    // A live handle indexes either a saved state (uncached) or a complete prediction (cached).
    let mut stored = Vec::new();
    let mut index = HashMap::new();
    let mut cache = TransitionBatch::<S>::new(players, actions);
    let mut replies = TransitionBatch::new(players, actions);
    // Only used when a round exceeds the batch limit.
    let mut part = TransitionBatch::new(players, actions);
    let limit = model.batch_limit().map_or(usize::MAX, |n| n.get());
    loop {
        let batch = if key.is_some() {
            &cache.data
        } else {
            &replies.data
        };
        workers.each(blocks.iter_mut(), |block| block.advance(batch));
        replies.clear();

        let mut requests = Vec::with_capacity(n);
        let mut active = false;
        for block in &mut blocks {
            if let Some(error) = block.failure.take() {
                return Err(rows.error(error).into());
            }
            active |= !block.pending.is_empty();
            for edge in &mut block.pending {
                let id = block.tree[edge.parent] as usize;
                let state = if edge.parent < block.d.b {
                    &model.states[id]
                } else if key.is_some() {
                    &cache.states[id]
                } else {
                    &stored[id]
                };
                let action =
                    slots::original(block.d, &block.tree, &block.data, edge.parent, edge.action);
                let query = Expansion {
                    row: rows.original(block.offset + edge.row),
                    visit: block.visits[edge.row],
                    rollout_seed: block.plan.params[crate::plan::ROLLOUT_SEED],
                    action,
                    state,
                };
                if let Some(key) = key {
                    edge.slot = *index.entry((key(state), action)).or_insert_with(|| {
                        let id = cache.len() + requests.len();
                        requests.push(query);
                        id
                    });
                } else {
                    edge.slot = requests.len();
                    requests.push(query);
                }
            }
        }
        if !active {
            break;
        }
        if requests.is_empty() {
            continue;
        }
        if requests.len() <= limit {
            predict(&requests, &mut replies).map_err(CallbackError::Model)?;
            replies.verify(players, actions, &requests)?;
        } else {
            // Requests borrow saved states. Collect every part before storing new ones.
            for chunk in requests.chunks(limit) {
                part.clear();
                predict(chunk, &mut part).map_err(CallbackError::Model)?;
                part.verify(players, actions, chunk)?;
                replies.absorb(&mut part);
            }
        }
        if key.is_some() {
            cache.append(&mut replies)?;
        } else if save {
            // Uncached requests follow pending order, even when inference splits the batch. A cache hit can reuse a leaf at a shallower depth.
            let keep = blocks
                .iter()
                .flat_map(|block| block.pending.iter().map(|edge| edge.branch));
            replies.save(&mut stored, keep)?;
        }
    }
    if blocks.len() == 1 {
        return Ok(blocks
            .pop()
            .ok_or(Error::Dimensions)?
            .finish()
            .map_err(|e| rows.error(e))?);
    }
    let mut results = T::allocate(n, actions, players);
    for block in blocks {
        results.append_group(block.finish().map_err(|e| rows.error(e))?);
    }
    Ok(results)
}
