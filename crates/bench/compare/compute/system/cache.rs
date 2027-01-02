//! Keep repeated feature rows in a shared catalog. Each fit owns its projection buffers.

use super::{CpuRun, DecisionPlan, Error, Losses, Rule, Shape};
use std::collections::HashMap;

pub(super) struct Index {
    inputs: Vec<f32>,
    rows: Vec<usize>,
    starts: Vec<usize>,
    count: usize,
}

impl Index {
    pub(super) fn new(plan: &DecisionPlan<'_>) -> Option<Self> {
        let width = plan.replay.inputs;
        let mut inputs = Vec::new();
        let mut rows = Vec::new();
        let mut starts = Vec::new();
        let mut ids = HashMap::<Vec<u32>, usize>::new();
        let mut key = Vec::with_capacity(width);
        for batch in &plan.replay.batches {
            starts.push(rows.len());
            let successors = batch
                .successors
                .as_ref()
                .map_or(&[][..], |next| &next.roots.next);
            for x in batch
                .actions
                .current
                .chunks_exact(width)
                .chain(successors.chunks_exact(width))
            {
                key.clear();
                key.extend(x.iter().map(|v| v.to_bits()));
                let id = if let Some(&id) = ids.get(&key) {
                    id
                } else {
                    let id = ids.len();
                    if id == plan.rows {
                        return None;
                    }
                    inputs.extend_from_slice(x);
                    ids.insert(key.clone(), id);
                    id
                };
                rows.push(id);
            }
        }
        starts.push(rows.len());
        Some(Self {
            inputs,
            rows,
            starts,
            count: ids.len(),
        })
    }

    pub(super) fn attach(&self, run: &CpuRun<'_>) -> Cache<'_> {
        let shape = run.state.shape;
        Cache {
            index: self,
            hidden: vec![0.; self.count * shape.width],
            online: vec![0.; self.count * shape.output],
            target: vec![0.; self.count * shape.output],
            previous: Vec::with_capacity(run.state.target.len()),
            refreshes: 0,
        }
    }

    pub(super) fn size(&self, shape: Shape) -> (usize, usize) {
        let floats = self.inputs.len() + self.count * (shape.width + 2 * shape.output);
        let indices = self.rows.len() + self.starts.len();
        (
            self.count,
            floats * size_of::<f32>()
                + indices * size_of::<usize>()
                + ((shape.input + 1 + shape.output) * shape.width + shape.output)
                    * size_of::<u32>(),
        )
    }
}

pub(super) struct Cache<'a> {
    index: &'a Index,
    hidden: Vec<f32>,
    online: Vec<f32>,
    target: Vec<f32>,
    previous: Vec<u32>,
    pub(super) refreshes: usize,
}

fn evaluate(shape: Shape, weights: &[f32], inputs: &[f32], hidden: &mut [f32], q: &mut [f32]) {
    shape.hidden(weights, inputs, hidden);
    for (values, row) in q
        .chunks_exact_mut(shape.output)
        .zip(hidden.chunks_exact(shape.width))
    {
        for (slot, value) in values.iter_mut().enumerate() {
            *value = shape.value(weights, row, slot);
        }
    }
}

pub(super) fn step(
    run: &mut CpuRun<'_>,
    cache: &mut Option<Cache<'_>>,
) -> Result<Option<Losses>, Error> {
    let Some(cache) = cache else {
        return run.advance();
    };
    let state = &mut run.state;
    let replay = state.plan.replay;
    let Some(batch) = replay.batches.get(state.position) else {
        return Ok(None);
    };
    let table = cache.index;
    let shape = state.shape;
    let start = table.starts[state.position];
    let end = table.starts[state.position + 1];
    let n = batch.base.len();
    let (now, next) = table.rows[start..end].split_at(n);
    let weights = &state.online.weights;

    // Comparing bits also detects an unscheduled copy and distinguishes the sign of zero.
    if !cache
        .previous
        .iter()
        .copied()
        .eq(state.target.iter().map(|x| x.to_bits()))
    {
        evaluate(
            shape,
            &state.target,
            &table.inputs,
            &mut cache.hidden,
            &mut cache.target,
        );
        cache.previous.clear();
        cache
            .previous
            .extend(state.target.iter().map(|x| x.to_bits()));
        cache.refreshes += 1;
    }
    evaluate(
        shape,
        weights,
        &table.inputs,
        &mut cache.hidden,
        &mut cache.online,
    );
    run.work.targets.clone_from(&batch.base);
    if let Some(links) = &batch.successors {
        let selector = if replay.config.rule == Rule::Double {
            &cache.online
        } else {
            &cache.target
        };
        if next.len() + 1 != links.roots.offsets.len() || links.roots.discounts.len() != n {
            return Err(Error::Dimensions);
        }
        let mut roots = next.iter().zip(links.roots.legal());
        for (y, &discount) in run.work.targets.iter_mut().zip(&links.roots.discounts) {
            if discount == 0. {
                continue;
            }
            let (&id, legal) = roots.next().ok_or(Error::Dimensions)?;
            let branches = legal.iter().enumerate().map(|(rank, &slot)| {
                let i = id * shape.output + slot as usize;
                (rank, f64::from(selector[i]), f64::from(cache.target[i]))
            });
            let (_, payoff) =
                arbolearn::root::ranked_argmax(branches).map_err(|_| Error::NonFiniteLoss)?;
            *y += discount * payoff as f32;
        }
        if roots.next().is_some() {
            return Err(Error::Dimensions);
        }
    } else if !next.is_empty() {
        return Err(Error::Dimensions);
    }

    // Restore the original row order before the first gradient reduction.
    for (i, &id) in now.iter().enumerate() {
        let to = i * shape.width;
        let from = id * shape.width;
        run.work.activations[to..to + shape.width]
            .copy_from_slice(&cache.hidden[from..from + shape.width]);
        run.predictions[i] = cache.online[id * shape.output + batch.actions.taken[i] as usize];
    }
    let slopes = &mut run.slopes[..n];
    let losses = state.plan.batches[state.position].differentiate(
        state.loss,
        &run.predictions[..n],
        &run.work.targets,
        slopes,
    )?;
    run.work
        .backward(batch, weights, &mut run.grad, |i, _, _, _| slopes[i]);
    run.next.copy_from(&state.online);
    let done = run.next.advance(&run.grad, replay.config.learning_rate)?;
    std::mem::swap(&mut state.online, &mut run.next);
    state.position = done;
    Ok(Some(losses))
}
