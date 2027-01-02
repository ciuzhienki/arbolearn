//! Differentiate the same Winograd transforms used in packed inference. Each worker owns one contiguous range of boards. The reduction order is fixed for a given number of workers.

use super::*;
use crate::_residual::square::{Square, VIEWS};
use crate::planning::{Encoded, ResidualFit, TailAverage};

use crate::_adam as adam;
mod adjoints;
mod objective;
mod policy;
use policy::Layout;
#[cfg(test)]
mod tests;

struct Layer {
    features: Vec<f32>,
    output: Vec<f32>,
}

struct Work {
    c: ResidualConfig,
    tiles: usize,
    product: Vec<f32>,
    filter: Vec<f32>,
    // The stem needs only weight gradients. The other convolutions have equal input and output channel counts.
    input: Vec<f32>,
}

// Write every gradient lane so the compiler can use a vector select.
// Multiplying by a mask would retain a negative zero or propagate NaNs
// through closed gates.
fn gate(grad: &mut [f32], activations: &[f32]) {
    debug_assert_eq!(grad.len(), activations.len());
    for (g, &y) in grad.iter_mut().zip(activations) {
        *g = crate::_network::activation::gate(y, *g);
    }
}

impl Work {
    fn forward(&mut self, k: &Kernel, x: &[f32], layer: &mut Layer, skip: bool) {
        convolve::<false>(
            k,
            x,
            &mut layer.features,
            &mut self.product,
            &mut layer.output,
            self.c,
            skip,
        );
    }

    fn backward(
        &mut self,
        k: &Kernel,
        layer: &Layer,
        grad: &mut [f32],
        skip: bool,
        dw: &mut [f32],
        dx: Option<&mut [f32]>,
    ) {
        let h = self.c.width;
        let t = self.tiles;
        let shape = self.c.image;
        gate(grad, &layer.output);
        let scale = if skip { RESIDUAL_SCALE } else { 1. };
        if h == 16 && matches!(shape, [8, 8, _]) {
            adjoints::output::<16>(grad, &mut self.product, [8, 8, 16], scale, 1);
        } else if h.is_multiple_of(16) {
            adjoints::output::<16>(grad, &mut self.product, shape, scale, h / 16);
        } else {
            adjoints::output::<1>(grad, &mut self.product, shape, scale, h);
        }
        let filters = &mut self.filter[..k.weights.len()];
        for ((x, dy), weight) in layer
            .features
            .chunks_exact(t * k.input)
            .zip(self.product.chunks_exact(t * h))
            .zip(filters.chunks_exact_mut(k.input * h))
        {
            product::<true, false, false>(x, dy, weight, k.input, t, h);
        }
        adjoints::filter(filters, k.input, h, dw);

        let Some(dx) = dx else {
            return;
        };
        debug_assert_eq!(h, k.input);
        for ((dy, w), input) in self
            .product
            .chunks_exact(t * h)
            .zip(k.weights.chunks_exact(h * h))
            .zip(self.input.chunks_exact_mut(t * h))
        {
            product::<false, true, false>(dy, w, input, t, h, h);
        }
        if h.is_multiple_of(16) {
            adjoints::input::<16>(&self.input, dx, shape, h / 16);
        } else {
            adjoints::input::<1>(&self.input, dx, shape, h);
        }
    }
}

struct Worker {
    n: usize,
    layers: Vec<Layer>,
    work: Work,
    outputs: Vec<f32>,
    current: Vec<f32>,
    hidden: Vec<f32>,
    grad: Vec<f32>,
    loss: f32,
}

impl Worker {
    fn new(c: ResidualConfig, n: usize) -> Result<Self, Error> {
        let [r, w, input] = c.image;
        let h = c.width;
        let size = r * w * h;
        let tiles = n
            .checked_mul(r.div_ceil(2) * w.div_ceil(2))
            .ok_or(Error::Dimensions)?;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(1 + 2 * c.blocks)
            .map_err(|_| Error::Dimensions)?;
        for i in 0..=2 * c.blocks {
            layers.push(Layer {
                features: buffer(tiles, 16 * if i == 0 { input } else { h })?,
                output: buffer(n, size)?,
            });
        }
        let work = Work {
            c,
            tiles,
            product: buffer(tiles, 16 * h)?,
            filter: buffer(16 * h, if c.blocks == 0 { input } else { h.max(input) })?,
            input: buffer(tiles, if c.blocks == 0 { 0 } else { 16 * h })?,
        };
        Ok(Self {
            n,
            layers,
            work,
            outputs: buffer(n, c.actions + c.values)?,
            current: buffer(n, size)?,
            hidden: buffer(n, if c.blocks == 0 { 0 } else { size })?,
            grad: buffer(c.parameters()?, 1)?,
            loss: 0.,
        })
    }

    fn run(
        &mut self,
        model: &Trunk,
        weights: &[f32],
        batch: &Encoded,
        start: usize,
        layout: Layout,
    ) -> Result<(), Error> {
        let c = self.work.c;
        let x = &batch.features[start * batch.inputs..(start + self.n) * batch.inputs];
        self.work
            .forward(&model.stem, x, &mut self.layers[0], false);
        for (i, (a, b)) in model.blocks.iter().enumerate() {
            let [before, mid, last] = &mut self.layers[2 * i..=2 * i + 2] else {
                return Err(Error::Dimensions);
            };
            self.work.forward(a, &before.output, mid, false);
            last.output.copy_from_slice(&before.output);
            self.work.forward(b, &mid.output, last, true);
        }
        let last = self.layers.last().ok_or(Error::Dimensions)?;
        let end = self.grad.len() - weights.len();
        let (convs, heads) = self.grad.split_at_mut(end);
        let mut op = objective::Heads {
            c,
            layout,
            weights,
            grad: heads,
            scores: &mut self.outputs,
        };
        self.loss = op.backward(&last.output, &mut self.current, batch, start)?;
        let k = 9 * c.image[2] * c.width;
        let (stem, residual) = convs.split_at_mut(k);
        for (i, (a, b)) in model.blocks.iter().enumerate().rev() {
            let mid = &self.layers[2 * i + 1];
            let last = &self.layers[2 * i + 2];
            let width = 9 * c.width * c.width;
            let (da, db) = residual[2 * i * width..2 * (i + 1) * width].split_at_mut(width);
            self.hidden.fill(0.);
            self.work
                .backward(b, last, &mut self.current, true, db, Some(&mut self.hidden));
            // The gated skip derivative stays in current while the residual branch adds its contribution.
            self.work
                .backward(a, mid, &mut self.hidden, false, da, Some(&mut self.current));
        }
        self.work.backward(
            &model.stem,
            &self.layers[0],
            &mut self.current,
            false,
            stem,
            None,
        );
        Ok(())
    }
}

fn accumulate(
    model: &Trunk,
    weights: &[f32],
    workers: &mut Vec<Worker>,
    batch: &Encoded,
    grad: &mut [f32],
    layout: Layout,
) -> Result<f32, Error> {
    let n = batch.features.len() / batch.inputs;
    // Limit retained activations independently of the number of target rows. Even a paired schedule takes just one Adam step after reducing all of its chunks.
    let threads = rayon::current_num_threads();
    let chunk = n.div_ceil(threads).min(16);
    let jobs = n.div_ceil(chunk);
    let count = threads.min(jobs);
    if workers.first().is_some_and(|w| w.n != chunk) {
        workers.clear();
    }
    workers.truncate(count);
    let mut loss = 0.;
    grad.fill(0.);
    for first in (0..jobs).step_by(count) {
        let active = count.min(jobs - first);
        for i in 0..active {
            let rows = chunk.min(n - (first + i) * chunk);
            match workers.get_mut(i) {
                Some(w) if w.n == rows => {}
                Some(w) => *w = Worker::new(model.config, rows)?,
                None => workers.push(Worker::new(model.config, rows)?),
            }
        }
        workers[..active]
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(i, w)| w.run(model, weights, batch, (first + i) * chunk, layout))?;
        for worker in &workers[..active] {
            loss += worker.loss;
            for (x, local) in grad.iter_mut().zip(&worker.grad) {
                *x += local;
            }
        }
    }
    if !loss.is_finite() {
        return Err(Error::NonFiniteLoss);
    }
    Ok(loss)
}

pub(crate) fn fit_cpu(
    config: ResidualConfig,
    weights: &[f32],
    batches: &[Encoded],
    rates: &[f32],
    plan: TailAverage,
    regularization: crate::_residual::Regularization,
) -> Result<ResidualFit, Error> {
    if batches.is_empty() {
        return Err(Error::EmptyBatch);
    }
    regularization.check(batches.len(), rates)?;
    config.check(weights)?;
    let layout = Layout::choose(config, batches, regularization.square.is_some());
    fit_checked(
        config,
        weights,
        batches,
        rates,
        plan,
        regularization,
        layout,
    )
}

fn fit_checked(
    config: ResidualConfig,
    weights: &[f32],
    batches: &[Encoded],
    rates: &[f32],
    plan: TailAverage,
    regularization: crate::_residual::Regularization,
    layout: Layout,
) -> Result<ResidualFit, Error> {
    let mut average = plan.start(batches.len())?;
    let mut weights = weights.to_vec();
    let len = weights.len();
    let [rows, cols, _] = config.image;
    let features = rows * cols * config.width;
    let end = len - features * config.values;
    let policy = end - features * config.actions..end;
    let tables = regularization.square.map(Square::flat).transpose()?;
    let independent = if let Some(t) = &tables {
        t.initialize(&mut weights, config.blocks);
        len / VIEWS
    } else {
        len
    };
    let mut first = buffer(independent, 1)?;
    let mut second = buffer(independent, 1)?;
    let mut grad = buffer(len, 1)?;
    // Use gradient storage for both transposes. Adam moments and the
    // average stay in the same order as the weights throughout the fit.
    debug_assert!(tables.is_none() || layout == Layout::Features);
    if layout == Layout::Actions {
        policy::transpose(
            &mut weights[policy.clone()],
            &mut grad[policy.clone()],
            config.actions,
        );
    }
    let mut workers = Vec::new();
    let mut losses = Vec::with_capacity(batches.len());
    for (i, (batch, &rate)) in batches.iter().zip(rates).enumerate() {
        let (model, heads) = Trunk::pack(config, &weights)?;
        losses.push(accumulate(
            &model,
            heads,
            &mut workers,
            batch,
            &mut grad,
            layout,
        )?);
        let (correction, eps) = adam::correction(i + 1)?;
        let shrink = rate * regularization.policy_decay;
        let step = adam::Step {
            rate,
            correction,
            eps,
            shrink,
        };
        if let Some(t) = &tables {
            for (j, group) in t.groups(config.blocks).enumerate() {
                let g = group.iter().map(|&k| grad[k]).sum();
                let value = step.one(
                    &mut first[j],
                    &mut second[j],
                    g,
                    weights[group[0]],
                    policy.contains(&group[0]),
                );
                for k in group {
                    weights[k] = value;
                }
            }
            if second.iter().any(|x| !x.is_finite()) {
                return Err(Error::Output);
            }
        } else if !step.dense(&mut weights, &mut first, &mut second, &grad, policy.clone()) {
            return Err(Error::Output);
        }
        average.sample(i + 1, || Ok(&weights))?;
    }
    config.check(&weights)?;
    let mut weights = average.finish(weights)?;
    if layout == Layout::Actions {
        policy::transpose(&mut weights[policy.clone()], &mut grad[policy], features);
    }
    Ok(ResidualFit { weights, losses })
}
