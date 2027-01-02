//! Compile the same search for single precision. Indices and counts are identical.
//! Concrete scalar types allow the same functions to run inside CubeCL kernels.

#![allow(
    clippy::duplicate_mod,
    reason = "the parent modules supply distinct scalar types"
)]

use super::{Dims, HEADER, action_span, allocate_node, dims, link, support_word, visits};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

type Real = f32;
// Leave room to sum 2^31 squared differences, even between opposite extrema.
// The scale 2^-82 introduces no additional mantissa rounding.
const LARGE: Real = 140_737_488_355_328.0;
const RESCALE: Real = 2.067_951_5e-25;
#[path = "backup.rs"]
mod backup;
#[path = "expectation.rs"]
mod expectation;
pub(super) use backup::fused as fused32;
#[path = "halving.rs"]
mod halving;
#[path = "model.rs"]
pub(crate) mod model;
#[path = "policy.rs"]
mod policy;
#[path = "steps.rs"]
mod steps;

pub(crate) use steps::solve;
use steps::*;
#[cfg(feature = "cuda")]
pub(crate) use steps::{report_roots, search};

// A residual of an edge total can exceed f32::MAX near the top of the range.
// Scale only large means so the smallest subnormal samples keep their bits.
#[cfg_attr(feature = "cuda", cube)]
fn residual_unit(mean: f32) -> f64 {
    if mean.abs() > 1.0e34_f32 {
        256.0_f64
    } else {
        1.0_f64
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn update_mean(d: Dims, pos: usize, count: u32, sample: Real, data: &mut [Real]) {
    let old = data[pos];
    if d.compensated {
        // The residual planes follow the priors, with the same node stride as Q.
        let index = pos + d.p * d.n + d.a * d.edges;
        // The first visit writes an exact sample. Never use scratch from an earlier run.
        let mut error = 0.0_f64;
        if count > 2 {
            error = (data[index] as f64) * residual_unit(old);
        }
        let n = count as f64;
        let total = (old as f64) * (n - 1.0) + error + sample as f64;
        let mean = (total / n) as f32;
        data[pos] = mean;
        data[index] = ((total - (mean as f64) * n) / residual_unit(mean)) as f32;
    } else {
        data[pos] = backup::online(old, sample, count as Real);
    }
}

#[cfg(test)]
#[path = "tail_tests.rs"]
mod tail_tests;

#[cfg(test)]
mod tests {
    use super::*;

    // One root and its child. Q and its residual are in the last two fields
    // for that child, separated by the two priors.
    const Q: usize = 7;
    const ERROR: usize = 11;
    fn shape() -> Dims {
        dims(&[1, 1, 1, 2, 2, 0, 8, 0, 0, 2, 2, 0, 2])
    }

    #[test]
    fn every_prefix_keeps_small_returns_and_ignores_stale_residuals() {
        for scale in [f32::from_bits(1), 1., 2.0f32.powi(118)] {
            let mut data = [f32::NAN; 12];
            data[Q] = scale;
            let mut sum = f64::from(scale);
            for count in 2..=300 {
                let sample = match count % 5 {
                    0 | 3 => -scale,
                    1 | 4 => scale,
                    _ => 0.,
                };
                sum += f64::from(sample);
                update_mean(shape(), Q, count, sample, &mut data);
                let expected = (sum / f64::from(count)) as f32;
                assert_eq!(data[Q], expected, "count {count}, scale {scale:e}");
                assert!(data[ERROR].is_finite());
            }
        }
    }

    #[test]
    fn scaled_residual_can_hold_more_than_the_maximum_single_precision_value() {
        let n = 1u32 << 30;
        let old = f32::from_bits(f32::MAX.to_bits() - 1);
        for mean in [old, -old] {
            let mut data = [0.; 12];
            data[Q] = mean;
            // Four times the maximum is still less than half a unit in
            // the last place of this mean multiplied by the visit count.
            let prior = f64::from(mean) * 4.;
            data[ERROR] = (prior / residual_unit(mean)) as f32;
            update_mean(shape(), Q, n, mean, &mut data);
            assert_eq!(data[Q], mean);
            let recovered = residual_unit(mean) * f64::from(data[ERROR]);
            assert!((recovered / prior - 1.).abs() < 1e-7);
        }
    }
}
