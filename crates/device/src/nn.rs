//! Inference helpers for small models compiled into a [`crate::Dynamics`] implementation.
// CubeCL kernels use indexed loops for slices and copies.
#![allow(
    clippy::indexing_slicing,
    clippy::manual_memcpy,
    clippy::needless_range_loop
)]
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

mod affine;
mod head;
mod relu;
pub use affine::Affine;
pub use head::Mlp;
#[cfg(feature = "cuda")]
pub use relu::warp_mlp;
pub(crate) mod _latent;
pub use _latent::{History, Latent, LatentNetwork};
#[cfg(feature = "cuda")]
pub(crate) use _latent::{column, stride};

/// Convert legal logits to relative prior weights in place. Set masked logits to negative infinity before calling and keep the mask for the search. Negative infinity gives zero weight. A row of all zeros after conversion uses the decision fallback of the tree.
///
/// Returns false on an empty slice, NaN, or positive infinity. An invalid input remains unchanged. This works inside [`crate::Dynamics::step`] on either backend.
#[cfg_attr(feature = "cuda", cube)]
pub fn logit_weights(logits: &mut [f64]) -> bool {
    exponentiate(logits, true)
}

// Neural computations with finite parameters treat a negative overflow as a model error. A supplied prior may explicitly request zero weight.
#[cfg_attr(feature = "cuda", cube)]
fn exponentiate(logits: &mut [f64], allow_zero: bool) -> bool {
    let mut peak = 0.0_f64;
    let width = logits.len();
    let mut valid = width > 0;
    for i in 0..width {
        let x = logits[i];
        valid = valid && x <= f64::MAX && (allow_zero || x >= -f64::MAX);
        if i == 0 || x > peak {
            peak = x;
        }
    }
    if valid {
        let best = peak.max(-f64::MAX);
        for i in 0..width {
            let x = logits[i];
            logits[i] = if x == best { 1.0 } else { (x - best).exp() };
        }
    }
    valid
}

/// Evaluate one hidden ReLU layer and split the linear output into two heads.
/// The flattened parameters are the input matrix `[I, H]`, hidden bias `[H]`, output matrix `[H, A+P]`, and output bias `[A+P]` in row-major order.
/// These are the same fields exported by `arbolearn_burn::Mlp::export`.
///
/// Returns false for inconsistent dimensions or non-finite output. The calling model supplies the legal mask and converts logits to nonnegative prior weights.
pub fn mlp(weights: &[f64], inputs: &[f64], logits: &mut [f64], values: &mut [f64]) -> bool {
    relu::host::predict(weights, inputs, logits, values)
}

// Device expansion of the same operation. Retain the direct loop as
// an independent check on the host's tiled projections.
#[doc(hidden)]
#[cfg(any(feature = "cuda", test))]
pub mod mlp {
    use super::*;
    #[cfg(feature = "cuda")]
    pub use scalar::expand;
    #[cfg_attr(feature = "cuda", cube)]
    pub fn scalar(weights: &[f64], inputs: &[f64], logits: &mut [f64], values: &mut [f64]) -> bool {
        let i = inputs.len();
        let a = logits.len();
        let p = values.len();
        let h = relu::width(i, a, p, weights.len());
        let mut good = h > 0;
        if good {
            let n = a + p;
            let len = weights.len() - n;
            for j in 0..a {
                logits[j] = weights[len + j];
            }
            for j in 0..p {
                values[j] = weights[len + a + j];
            }
            for k in 0..h {
                let x = relu::hidden(weights, inputs, h, k);
                good = good && x.abs() <= f64::MAX;
                let hidden = x.max(0.0);
                let base = relu::output_row(i, h, n, k);
                for j in 0..a {
                    logits[j] += hidden * weights[base + j];
                }
                for j in 0..p {
                    values[j] += hidden * weights[base + a + j];
                }
            }
            for j in 0..a {
                good = good && logits[j].abs() <= f64::MAX;
            }
            for j in 0..p {
                good = good && values[j].abs() <= f64::MAX;
            }
        }
        good
    }
}

#[test]
fn split_output_matches_a_hand_calculation() {
    let weights = [
        1.0, -0.5, 0.5, 1.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, -1.0, 3.0,
    ];
    let mut logits = [0.0; 2];
    let mut values = [0.0];
    assert!(mlp(&weights, &[4.0, 1.0], &mut logits, &mut values));
    assert_eq!(logits, [4.0, 6.0]);
    assert_eq!(values, [13.5]);
    assert!(mlp(&weights, &[1.0, 2.0], &mut logits, &mut values));
    assert_eq!(logits, [7.5, 8.5]);
    assert_eq!(values, [15.0]);
    for params in [&weights[..0], &weights[..3], &weights[..4], &weights[..14]] {
        assert!(!mlp(params, &[4.0, 1.0], &mut logits, &mut values));
    }
    assert!(!mlp(&weights, &[f64::NAN, 0.0], &mut logits, &mut values));
    assert!(!mlp(&weights, &[f64::MAX, 0.0], &mut logits, &mut values));
}
