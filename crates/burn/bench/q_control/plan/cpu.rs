//! Sequential fits with shared projections, sparse action gradients and
//! no tensor allocation inside the optimizer loop.

#![allow(
    clippy::indexing_slicing,
    reason = "validated model dimensions, actions and scratch sizes"
)]

pub(super) mod decision;

use super::{Error, MlpFit, MlpSchedule, MlpWeights, Replay, Roots, Rule, Shape, Update};
use crate::{
    _matrix::{
        fit::{State, project},
        product,
    },
    _network::activation,
};

impl Shape {
    fn hidden(self, weights: &[f32], x: &[f32], storage: &mut [f32]) {
        let rows = x.len() / self.input;
        let y = &mut storage[..rows * self.width];
        project::<true>(weights, x, y, self.input, self.width);
    }

    #[inline]
    fn value(self, w: &[f32], hidden: &[f32], slot: usize) -> f32 {
        let base = (self.input + 1 + slot) * self.width;
        let bias = w[w.len() - self.output + slot];
        dot(hidden, &w[base..base + self.width]) + bias
    }
}

// Independent partial sums shorten the scalar dependency chain even
// without explicit SIMD. Keep the reduction tree and tail order fixed.
#[inline]
fn dot(left: &[f32], right: &[f32]) -> f32 {
    let (x, xt) = left.as_chunks::<8>();
    let (w, wt) = right.as_chunks::<8>();
    let mut sums = [0.; 8];
    for (a, b) in x.iter().zip(w) {
        for lane in 0..8 {
            sums[lane] += a[lane] * b[lane];
        }
    }
    let [a, b, c, d, e, f, g, h] = sums;
    let main = ((a + e) + (b + f)) + ((c + g) + (d + h));
    xt.iter().zip(wt).fold(main, |sum, (x, w)| sum + x * w)
}

struct Work {
    shape: Shape,
    activations: Vec<f32>,
    derivatives: Vec<f32>,
    targets: Vec<f32>,
}

impl Work {
    fn new(shape: Shape, rows: usize) -> Result<Self, Error> {
        let size = shape.width.checked_mul(rows).ok_or(Error::Dimensions)?;
        if size > isize::MAX as usize / size_of::<f32>() {
            return Err(Error::Dimensions);
        }
        Ok(Self {
            shape,
            activations: vec![0.; size],
            derivatives: vec![0.; size],
            targets: Vec::with_capacity(rows),
        })
    }

    fn backup(
        &mut self,
        links: &Roots,
        online: Option<&[f32]>,
        target: &[f32],
    ) -> Result<(), Error> {
        let shape = self.shape;
        if let Some(w) = online {
            shape.hidden(w, &links.next, &mut self.activations);
        }
        shape.hidden(target, &links.next, &mut self.derivatives);
        let mut roots = links
            .legal()
            .zip(self.activations.chunks_exact(shape.width))
            .zip(self.derivatives.chunks_exact(shape.width));
        for (y, &discount) in self.targets.iter_mut().zip(&links.discounts) {
            if discount == 0. {
                continue;
            }
            let ((order, selection), evaluation) = roots.next().ok_or(Error::Dimensions)?;
            // Each legal projection is computed once. DQN uses the same
            // score and payoff, Double DQN supplies a separate selector.
            let branches = order.iter().enumerate().map(|(rank, &slot)| {
                let value = shape.value(target, evaluation, slot as usize);
                let score = online.map_or(value, |w| shape.value(w, selection, slot as usize));
                (rank, f64::from(score), f64::from(value))
            });
            let (_, payoff) =
                arbolearn::root::ranked_argmax(branches).map_err(|_| Error::NonFiniteLoss)?;
            *y += discount * payoff as f32;
        }
        Ok(())
    }

    fn gradient(
        &mut self,
        batch: &Replay,
        weights: &[f32],
        grad: &mut [f32],
    ) -> Result<f32, Error> {
        let s = self.shape;
        s.hidden(weights, &batch.actions.current, &mut self.activations);
        let mut loss = 0.;
        let scale = 1. / batch.base.len() as f32;
        self.backward(batch, weights, grad, |_, row, a, y| {
            let (row_loss, slope) = crate::_loss::unit_huber(s.value(weights, row, a) - y);
            loss += row_loss;
            slope * scale
        });
        if !loss.is_finite() {
            return Err(Error::NonFiniteLoss);
        }
        Ok(loss * scale)
    }

    fn backward(
        &mut self,
        batch: &Replay,
        weights: &[f32],
        grad: &mut [f32],
        mut slope: impl FnMut(usize, &[f32], usize, f32) -> f32,
    ) {
        let s = self.shape;
        let n = batch.base.len();
        let x = &batch.actions.current;
        let h = &self.activations[..n * s.width];
        let dh = &mut self.derivatives[..n * s.width];
        let (matrix, tail) = grad.split_at_mut(s.input * s.width);
        tail.fill(0.);
        let (hidden_bias, head) = tail.split_at_mut(s.width);
        let (projection, output_bias) = head.split_at_mut(s.output * s.width);
        for (i, (((row, back), &slot), &y)) in h
            .chunks_exact(s.width)
            .zip(dh.chunks_exact_mut(s.width))
            .zip(&batch.actions.taken)
            .zip(&self.targets)
            .enumerate()
        {
            let a = slot as usize;
            let delta = slope(i, row, a, y);
            output_bias[a] += delta;
            let offset = (s.input + 1 + a) * s.width;
            let w = &weights[offset..offset + s.width];
            let g = &mut projection[a * s.width..(a + 1) * s.width];
            for ((((&x, &weight), grad), bias), incoming) in
                row.iter().zip(w).zip(g).zip(&mut *hidden_bias).zip(back)
            {
                *grad += delta * x;
                let d = activation::gate(x, delta * weight);
                *bias += d;
                *incoming = d;
            }
        }
        product::<true, false, false>(x, dh, matrix, s.input, n, s.width);
    }
}

pub(super) fn fit(
    schedule: &MlpSchedule,
    initial: &MlpWeights,
    group: usize,
    mut observe: impl FnMut(&[Update]) -> Result<(), Error>,
) -> Result<MlpFit, Error> {
    let shape = Shape {
        input: initial.inputs,
        width: initial.hidden,
        output: initial.outputs,
    };
    let cfg = schedule.config;
    let rows = schedule
        .batches
        .iter()
        .map(|b| b.base.len())
        .max()
        .ok_or(Error::EmptyBatch)?;
    let mut work = Work::new(shape, rows)?;
    let mut online = State::new(shape.pack(initial));
    let mut target = online.weights.clone();
    let mut grad = vec![0.; target.len()];
    let mut updates = Vec::with_capacity(schedule.batches.len());
    let mut reported = 0;
    for batch in &schedule.batches {
        work.targets.clone_from(&batch.base);
        if let Some(links) = &batch.successors {
            let selection = (cfg.rule == Rule::Double).then_some(online.weights.as_slice());
            work.backup(&links.roots, selection, &target)?;
        }
        let loss = work.gradient(batch, &online.weights, &mut grad)?;
        let step = online.advance(&grad, cfg.learning_rate)?;
        let report = Update::new(step as u64, cfg.sync_every, loss);
        if report.synced {
            target.copy_from_slice(&online.weights);
        }
        updates.push(report);
        if step - reported == group {
            observe(&updates[reported..])?;
            reported = step;
        }
    }
    Ok(MlpFit {
        online: shape.export(&online.weights)?,
        target: shape.export(&target)?,
        updates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_preserves_every_coordinate_at_partial_widths() {
        for n in 1..=135 {
            let a: Vec<_> = (0..n).map(|i| ((i * 13 % 37) as f32 - 11.) / 32.).collect();
            let w: Vec<_> = (0..n).map(|i| ((i * 5 % 61) as f32 - 19.) / 64.).collect();
            let reference = a
                .iter()
                .zip(&w)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>();
            assert_eq!(f64::from(dot(&a, &w)), reference);
        }
    }

    #[test]
    fn ordered_ties_and_closed_rows_use_the_same_root_contract() -> Result<(), Error> {
        // With zero hidden weights, all values come from the output bias.
        let shape = Shape {
            input: 1,
            width: 1,
            output: 3,
        };
        let mut work = Work::new(shape, 3)?;
        let scores = [0., 0., 0., 0., 0., 99., 4., 4.];
        let critic = [0., 0., 0., 0., 0., 50., -2., 6.];
        let links = Roots {
            next: vec![1., 1.],
            slots: vec![2, 1, 1, 2],
            offsets: vec![0, 2, 4],
            discounts: vec![0.5, 0., 1.],
        };
        work.targets = vec![1., 2., 3.];
        work.backup(&links, Some(&scores), &critic)?;
        assert_eq!(work.targets, [4., 2., 1.]);
        work.targets = vec![1., 2., 3.];
        work.backup(&links, None, &critic)?;
        assert_eq!(work.targets, [4., 2., 9.]);
        Ok(())
    }
}
