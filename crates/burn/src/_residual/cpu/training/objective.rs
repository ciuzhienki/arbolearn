//! For paired examples compute only the supervised head. For joint examples add both derivatives into the same activation gradient. The policy follows the fit's layout. The value head stays in export order.

use super::*;

pub(super) struct Heads<'a> {
    pub c: ResidualConfig,
    pub layout: Layout,
    pub weights: &'a [f32],
    pub grad: &'a mut [f32],
    pub scores: &'a mut [f32],
}

impl Heads<'_> {
    pub fn backward(
        &mut self,
        features: &[f32],
        dx: &mut [f32],
        batch: &Encoded,
        start: usize,
    ) -> Result<f32, Error> {
        let c = self.c;
        let size = c.image[0] * c.image[1] * c.width;
        let n = features.len() / size;
        let paired = batch.features.len() != batch.inputs * batch.n;
        let count = n.min(batch.n.saturating_sub(start));
        let (actor, critic) = self.weights.split_at(c.actions * size);
        let (da, dc) = self.grad.split_at_mut(actor.len());
        let scale = 1. / batch.n as f32;
        let mut loss = 0.;
        if count != 0 {
            let x = &features[..count * size];
            let scores = &mut self.scores[..count * c.actions];
            match self.layout {
                Layout::Features => multiply(x, actor, scores, count, size, c.actions),
                Layout::Actions => {
                    product::<false, true, false>(x, actor, scores, count, size, c.actions)
                }
            }
            for (i, row) in scores.chunks_exact_mut(c.actions).enumerate() {
                loss += policy(row, batch, start + i, scale)?;
            }
            let input = &mut dx[..count * size];
            match self.layout {
                Layout::Features => {
                    product::<true, false, false>(x, scores, da, size, count, c.actions);
                    product::<false, true, false>(scores, actor, input, count, c.actions, size);
                }
                Layout::Actions => {
                    super::policy::sparse::<true>(scores, x, da, size);
                    super::policy::sparse::<false>(scores, actor, input, size);
                }
            }
        } else {
            da.fill(0.);
        }
        // A mixed critic learns from the entire paired forward pass.
        // This chunk can start on either side of the root boundary.
        let mixed = batch.root_values.as_ref();
        let skip = if paired && mixed.is_none() { count } else { 0 };
        let rows = n - skip;
        if rows != 0 {
            let x = &features[skip * size..];
            let input = &mut dx[skip * size..];
            let scores = &mut self.scores[..rows * c.values];
            multiply(x, critic, scores, rows, size, c.values);
            let norm = scale / c.values as f32;
            if let Some(root) = mixed {
                let cut = count * c.values;
                let offset = (start % batch.n) * c.values;
                if cut > 0 {
                    loss = regression(
                        &mut scores[..cut],
                        &root.labels[offset..],
                        norm * root.weight,
                        loss,
                    )?;
                }
                if rows > count {
                    let extra = (start + count - batch.n) * c.values;
                    loss = regression(
                        &mut scores[cut..],
                        &batch.values[extra..],
                        norm * (1. - root.weight),
                        loss,
                    )?;
                    // Only the first count rows already have policy gradients.
                    input[count * size..].fill(0.);
                }
            } else {
                let offset = ((start + skip) % batch.n) * c.values;
                let targets = &batch.values[offset..];
                loss = regression(scores, targets, norm, loss)?;
            }
            product::<true, false, false>(x, scores, dc, size, rows, c.values);
            if paired && mixed.is_none() {
                product::<false, true, false>(scores, critic, input, rows, c.values, size);
            } else {
                product::<false, true, true>(scores, critic, input, rows, c.values, size);
            }
        } else {
            dc.fill(0.);
        }
        Ok(loss)
    }
}

fn regression(scores: &mut [f32], targets: &[f32], norm: f32, mut loss: f32) -> Result<f32, Error> {
    let targets = targets.get(..scores.len()).ok_or(Error::Dimensions)?;
    for (v, &target) in scores.iter_mut().zip(targets) {
        if !v.is_finite() {
            return Err(Error::NonFiniteLoss);
        }
        let y = v.tanh();
        let d = y - target;
        loss += norm * (d * d);
        *v = 2. * norm * d * (1. - y * y);
    }
    Ok(loss)
}

fn policy(logits: &mut [f32], batch: &Encoded, i: usize, scale: f32) -> Result<f32, Error> {
    let range = i * logits.len()..(i + 1) * logits.len();
    let mask = &batch.illegal[range.clone()];
    let target = &batch.probabilities[range];
    crate::_loss::policy_row(logits, target, mask.iter().copied(), scale)
}
