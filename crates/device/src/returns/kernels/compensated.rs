//! Carry both words through the same schedule as the ordinary reverse pass.

#![allow(clippy::indexing_slicing)]

use super::{apply, baseline};
use cubecl::prelude::*;

use crate::returns::pair::{Pair, bootstrap, correct, interpolate, prepend};

// Use the same arithmetic in the serial, segmented and two-pass scans. The compiler discards the unused precision mode.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn advance(
    input: &[f64],
    n: usize,
    i: usize,
    d: f64,
    c: f64,
    g: f64,
    correction: f64,
    limit: f64,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
) -> Pair {
    let mut high = g;
    let mut low = correction;
    if precise {
        let r = input[i];
        let tail = Pair { high, low };
        if d == 0. || (comptime![planes == 2] && d * c == 0.) {
            high = r;
            low = 0.;
        } else if comptime![planes == 2] {
            let next = prepend(r, d * c, tail, true);
            high = next.high;
            low = next.low;
        } else if c == 0. {
            let next = bootstrap(r, d, input[2 * n + i]);
            high = next.high;
            low = next.low;
        } else {
            let q = baseline(input, n, i, planes);
            let v = input[2 * n + i];
            if comptime![planes != 5] || v == q {
                let next = interpolate(tail, r, d, v, c, true);
                high = next.high;
                low = next.low;
            } else {
                let next = correct(tail, r, d, v, q, c, true);
                high = next.high;
                low = next.low;
            }
        }
    } else {
        high = apply(input, n, i, d, c, g, limit, planes);
    }
    Pair { high, low }
}
