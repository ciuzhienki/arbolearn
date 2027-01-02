//! Accumulate policy gradients along legal moves. A contiguous feature
//! row per action lets both adjoints skip the same zero derivatives.

use super::{Encoded, ResidualConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Layout {
    Features,
    Actions,
}

impl Layout {
    pub(super) fn choose(c: ResidualConfig, batches: &[Encoded], tied: bool) -> Self {
        // A fixed grouping keeps the same reduction order as the dense
        // products on Arm. Tied weights use indices in the public order.
        if !cfg!(target_arch = "aarch64")
            || tied
            || !(32..=128).contains(&c.actions)
            || c.image[0] * c.image[1] * c.width < 128
        {
            return Self::Features;
        }
        let threads = rayon::current_num_threads();
        for batch in batches {
            let rows = batch.features.len() / batch.inputs;
            if !batch.n.is_multiple_of(16) || rows.div_ceil(threads) < 16 {
                return Self::Features;
            }
            let slots = batch.illegal.len();
            let live = batch.illegal.iter().filter(|&&x| !x).count();
            if live > slots / 4 {
                return Self::Features;
            }
        }
        Self::Actions
    }
}

pub(super) fn transpose(w: &mut [f32], tmp: &mut [f32], columns: usize) {
    let rows = w.len() / columns;
    for (j, dst) in tmp.chunks_exact_mut(rows).enumerate() {
        for (y, x) in dst.iter_mut().zip(w.iter().skip(j).step_by(columns)) {
            *y = *x;
        }
    }
    w.copy_from_slice(tmp);
}

// The score matrix always has shape [batch, actions]. For the weight
// gradient visit positions in batch order. For the feature gradient
// visit actions in slot order. Zero derivatives can include legal moves.
// All logits, including masked ones, have already passed the finite check.
pub(super) fn sparse<const WEIGHTS: bool>(
    scores: &[f32],
    src: &[f32],
    out: &mut [f32],
    features: usize,
) {
    let rows = out.len() / features;
    let k = src.len() / features;
    debug_assert_eq!(scores.len(), rows * k);
    for (i, row) in out.chunks_exact_mut(features).enumerate() {
        row.fill(0.);
        for (j, x) in src.chunks_exact(features).enumerate() {
            let d = scores[if WEIGHTS { j * rows + i } else { i * k + j }];
            if d != 0. {
                for (y, &v) in row.iter_mut().zip(x) {
                    *y = d.mul_add(v, *y);
                }
            }
        }
    }
}
