//! Experimental host execution for one frozen MLP layout. Inputs use ordinary supervised preparation. No new tensor or layer abstraction.

use super::{Error, Heads, Objective, PreparedBatch, Tensor, check_rate, check_width};
use crate::{
    _loss::{policy_row, squared_residual},
    _matrix::{
        fit::{State, project},
        product,
    },
    _network::activation,
    MlpWeights,
};
use burn::backend::{Flex, tensor::FloatTensor};

/// A fresh fit on one CPU. The caller can vary the number of rows between steps and split the sequence at any update boundary.
pub struct CpuFit {
    dims: [usize; 3],
    heads: Heads,
    rate: f64,
    current: State,
    next: State,
    workspace: Work,
}

#[derive(Default)]
struct Work {
    hidden: Vec<f32>,
    scores: Vec<f32>,
    incoming: Vec<f32>,
    gradient: Vec<f32>,
}

fn packed(t: &Tensor<2>) -> Result<FloatTensor<Flex>, Error> {
    t.clone()
        .inner()
        .try_into_primitive::<Flex>()
        .map_err(|_| Error::Dimensions)
}

impl CpuFit {
    /// Initialize parameters from the supplied weights with zero Adam moments.
    ///
    /// # Errors
    ///
    /// Rejects incompatible dimensions, non-finite weights, and invalid rates.
    pub fn new(
        initial: &MlpWeights,
        heads: &[(usize, Objective)],
        rate: f64,
    ) -> Result<Self, Error> {
        initial.validate()?;
        check_rate(rate)?;
        let heads = Heads::new(initial.outputs, heads)?;
        let current = State::new(initial.data.iter().map(|&v| v as f32).collect());
        Ok(Self {
            dims: [initial.inputs, initial.hidden, initial.outputs],
            heads,
            rate,
            next: current.clone(),
            current,
            workspace: Work {
                gradient: vec![0.; initial.data.len()],
                ..Work::default()
            },
        })
    }

    /// Apply one Adam update per batch, preserving state across calls.
    ///
    /// # Errors
    ///
    /// Requires a nonempty group of compatible single-device Flex batches. Rejects invalid gradients or non-finite results. A failed group leaves the last successful weights, moments, and time intact.
    pub fn fit<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a PreparedBatch>,
    ) -> Result<Vec<f32>, Error> {
        let batches = batches.into_iter();
        let mut losses = Vec::new();
        losses
            .try_reserve_exact(batches.size_hint().0)
            .map_err(|_| Error::Dimensions)?;
        self.next.copy_from(&self.current);
        for batch in batches {
            let [inputs, _, outputs] = self.dims;
            if batch.dimensions != [inputs, outputs] || self.heads != batch.objective {
                return Err(Error::Dimensions);
            }
            let data = batch.data.single().ok_or(Error::Dimensions)?;
            let x = packed(&data.features)?;
            let y = packed(&data.targets)?;
            let loss = self.workspace.gradient(
                self.dims,
                &self.heads,
                &self.next.weights,
                x.as_slice::<f32>().ok_or(Error::Dimensions)?,
                y.as_slice::<f32>().ok_or(Error::Dimensions)?,
            )?;
            self.next.advance(&self.workspace.gradient, self.rate)?;
            losses.push(loss);
        }
        if losses.is_empty() {
            return Err(Error::EmptyBatch);
        }
        std::mem::swap(&mut self.current, &mut self.next);
        Ok(losses)
    }

    /// Inspect the hidden activations used by the final backward pass of a successful fit, before its Adam update. This is scratch space. Its contents are unspecified before training or after a failed fit.
    #[doc(hidden)]
    #[must_use]
    pub fn last_hidden(&self) -> &[f32] {
        &self.workspace.hidden
    }

    #[must_use]
    pub fn weights(&self) -> MlpWeights {
        let [inputs, hidden, outputs] = self.dims;
        MlpWeights {
            inputs,
            hidden,
            outputs,
            data: self
                .current
                .weights
                .iter()
                .copied()
                .map(f64::from)
                .collect(),
        }
    }
}

// Replace each block of scores with its contribution to the shared projection's derivative. Every head retains its own denominator.
fn objective(
    heads: &Heads,
    scores: &mut [f32],
    targets: &[f32],
    width: usize,
) -> Result<f32, Error> {
    let n = scores.len() / width;
    let mut start = 0;
    let mut total = 0.;
    let mut block = |size: usize, kind: Objective| -> Result<(), Error> {
        let count = match kind {
            Objective::CrossEntropy => n,
            Objective::MeanSquaredError => n * size,
        };
        let scale = (1. / count as f64) as f32;
        let mut sum = 0.;
        for (x, y) in scores
            .chunks_exact_mut(width)
            .zip(targets.chunks_exact(width))
        {
            let (_, x) = x.split_at_mut(start);
            let (x, _) = x.split_at_mut(size);
            let (_, y) = y.split_at(start);
            let (y, _) = y.split_at(size);
            match kind {
                Objective::CrossEntropy => {
                    sum += policy_row(x, y, std::iter::repeat(false), scale)?
                }
                Objective::MeanSquaredError => {
                    for (s, &v) in x.iter_mut().zip(y) {
                        let (value, slope) = squared_residual(*s - v);
                        *s = slope * scale;
                        sum += value;
                    }
                }
            }
        }
        total += if kind == Objective::CrossEntropy {
            sum
        } else {
            sum * scale
        };
        start += size;
        Ok(())
    };
    match heads {
        Heads::Single(kind) => block(width, *kind)?,
        Heads::Columns(groups) => {
            for &(w, kind) in groups.iter() {
                block(w, kind)?;
            }
        }
    }
    if !total.is_finite() {
        return Err(Error::NonFiniteLoss);
    }
    Ok(total)
}

fn bias_gradient(dy: &[f32], bias: &mut [f32]) {
    bias.fill(0.);
    for row in dy.chunks_exact(bias.len()) {
        for (dest, &v) in bias.iter_mut().zip(row) {
            *dest += v;
        }
    }
}

impl Work {
    fn gradient(
        &mut self,
        [input, h, c]: [usize; 3],
        heads: &Heads,
        weights: &[f32],
        x: &[f32],
        y: &[f32],
    ) -> Result<f32, Error> {
        let n = x.len() / input;
        let len = n.checked_mul(h).ok_or(Error::Dimensions)?;
        check_width(len)?;
        std::alloc::Layout::array::<f32>(len).map_err(|_| Error::Dimensions)?;
        self.hidden.resize(len, 0.);
        self.incoming.resize(len, 0.);
        self.scores.resize(y.len(), 0.);
        let split = (input + 1) * h;
        let (trunk, head) = weights.split_at(split);
        project::<true>(trunk, x, &mut self.hidden, input, h);
        project::<false>(head, &self.hidden, &mut self.scores, h, c);
        let loss = objective(heads, &mut self.scores, y, c)?;
        let (dh, dy) = self.gradient.split_at_mut(split);
        let (dw, db) = dy.split_at_mut(h * c);
        product::<true, false, false>(&self.hidden, &self.scores, dw, h, n, c);
        bias_gradient(&self.scores, db);
        let (w, _) = head.split_at(h * c);
        product::<false, true, false>(&self.scores, w, &mut self.incoming, n, c, h);
        for (&v, d) in self.hidden.iter().zip(&mut self.incoming) {
            *d = activation::gate(v, *d);
        }
        let (dw, db) = dh.split_at_mut(input * h);
        product::<true, false, false>(x, &self.incoming, dw, input, n, h);
        bias_gradient(&self.incoming, db);
        Ok(loss)
    }
}

#[cfg(test)]
#[path = "plan/tests.rs"]
mod tests;
