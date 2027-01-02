//! Preserve cancellation between a KL charge, reward, baseline, and bootstrap.
//! Centered edges also reuse these operations to recover from overflow.

use cubecl::prelude::*;

use crate::returns::pair::{exact, plus, scale as multiply};

#[allow(clippy::too_many_arguments)]
#[cube]
fn charge(
    r: f64,
    value: f64,
    unit: f64,
    doubled: bool,
    ratio: f64,
    child: f64,
    factor: f64,
    small: f64,
    scale: f64,
    #[comptime] centered: bool,
) -> f64 {
    let origin = if centered || ratio != 1. {
        value * scale
    } else {
        0.
    };
    let gap = plus(exact(r * scale), exact(-origin), false);
    let once = plus(gap, exact(unit * scale), false);
    let both = plus(once, exact(if doubled { unit * scale } else { 0. }), false);
    let q = multiply(exact(child * scale), factor);
    let sampled = plus(both, q, false);
    let weighted = multiply(sampled, ratio);
    let base = if centered {
        multiply(exact(child * scale), small)
    } else {
        exact(origin)
    };
    plus(weighted, base, false).high
}

#[allow(clippy::too_many_arguments)]
#[cube]
pub(super) fn adjust(
    r: f64,
    value: f64,
    unit: f64,
    doubled: bool,
    ratio: f64,
    child: f64,
    factor: f64,
    small: f64,
    limit: f64,
    #[comptime] centered: bool,
    #[comptime] priced: bool,
) -> f64 {
    // Unpriced kernels reach this branch only after overflow. A policy cost can cancel a large term, so priced kernels try the original scale first.
    let mut raw = 0.0_f64;
    if priced {
        raw = charge(
            r, value, unit, doubled, ratio, child, factor, small, 1., centered,
        );
    }
    if priced && raw.abs() <= limit {
        raw
    } else {
        8. * charge(
            r, value, unit, doubled, ratio, child, factor, small, 0.125, centered,
        )
    }
}
