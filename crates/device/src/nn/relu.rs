//! One packed layer layout for the frozen head and both CUDA schedules.

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

pub(super) mod host;

// Bound the additions by the supplied storage, including on devices
// with 32-bit indexing. Width zero always denotes an invalid shape.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn width(i: usize, a: usize, p: usize, total: usize) -> usize {
    let mut h = 0usize;
    if i > 0 && a > 0 && p > 0 && a < total && p < total - a {
        let n = a + p;
        let matrix = total - n;
        if i < matrix && n < matrix - i {
            let stride = i + 1 + n;
            let candidate = matrix / stride;
            if candidate * stride == matrix {
                h = candidate;
            }
        }
    }
    h
}

// The first block has (inputs + 1) rows of hidden width. Only
// the following block has one column per action or value.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn output_row(i: usize, h: usize, n: usize, k: usize) -> usize {
    (i + 1) * h + k * n
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn hidden(weights: &[f64], inputs: &[f64], h: usize, k: usize) -> f64 {
    let mut x = weights[inputs.len() * h + k];
    for j in 0..inputs.len() {
        x += inputs[j] * weights[j * h + k];
    }
    x
}

/// Evaluate [`mlp`](super::mlp) from a [`WarpDynamics`](crate::cuda::WarpDynamics)
/// transition. All 32 lanes must call this device function with the same
/// inputs and output slices. Each lane receives the same success flag.
/// Outputs are synchronized on return and have the same layout and
/// accumulation order as the scalar head. Apply any mask and convert the
/// logits to prior weights afterwards, for example on lane zero.
#[cfg(feature = "cuda")]
#[cube]
pub fn warp_mlp(weights: &[f64], inputs: &[f64], logits: &mut [f64], values: &mut [f64]) -> bool {
    let i = inputs.len();
    let a = logits.len();
    let h = width(i, a, values.len(), weights.len());
    let lane = UNIT_POS_PLANE as usize;
    let mut valid = h > 0;
    if h > 0 {
        let n = a + values.len();
        let bias = weights.len() - n;
        let mut tile = 0usize;
        while tile < h {
            // Each lane computes one whole dot product. Shuffle the result
            // across the warp in order, including the last partial tile.
            let mut activation = 0.0_f64;
            if tile + lane < h {
                let x = hidden(weights, inputs, h, tile + lane);
                valid = valid && x.abs() <= f64::MAX;
                activation = x.max(0.0);
            }
            let count = (h - tile).min(32usize);
            let mut first = 0usize;
            while first < n {
                let j = first + lane;
                let mut acc = 0.0_f64;
                if j < n {
                    if tile == 0 {
                        acc = weights[bias + j];
                    } else if j < a {
                        acc = logits[j];
                    } else {
                        acc = values[j - a];
                    }
                }
                // Lanes without a column can still own a hidden unit.
                for k in 0..count {
                    let x = plane_shuffle(activation, k as u32);
                    if j < n {
                        let base = output_row(i, h, n, tile + k);
                        acc += x * weights[base + j];
                    }
                }
                valid = valid && acc.abs() <= f64::MAX;
                if j < a {
                    logits[j] = acc;
                } else if j < n {
                    values[j - a] = acc;
                }
                first += 32;
            }
            tile += 32;
        }
    }
    let failures = plane_ballot(!valid);
    sync_plane();
    failures.extract(0usize) == 0
}

#[test]
fn dimensions_must_fit_before_the_device_computes_offsets() {
    assert_eq!(width(3, 2, 1, 17), 2);
    for (i, a, p, len) in [
        (0, 2, 1, 15),
        (3, 0, 1, 11),
        (3, 2, 0, 14),
        (3, 2, 1, 3),
        (3, 2, 1, 16),
        (usize::MAX, 1, 1, usize::MAX),
        (1, usize::MAX, 1, usize::MAX),
        (1, 1, usize::MAX, usize::MAX),
        (usize::MAX - 4, 2, 1, usize::MAX),
    ] {
        assert_eq!(width(i, a, p, len), 0);
    }
}

#[test]
fn every_output_row_starts_after_the_hidden_bias_and_before_the_head_bias() {
    for (i, h, actions, players) in [
        (1, 1, 3, 2),
        (7, 31, 30, 2),
        (31, 32, 31, 2),
        (33, 33, 32, 2),
        (65, 129, 65, 2),
        (9, 3, 129, 1),
    ] {
        let n = actions + players;
        let tail = h * (i + 1);
        let bias = tail + h * n;
        assert_eq!(width(i, actions, players, bias + n), h);
        let rows: Vec<_> = (0..h).map(|k| output_row(i, h, n, k)).collect();
        assert_eq!(rows, (tail..bias).step_by(n).collect::<Vec<_>>());
    }
}
