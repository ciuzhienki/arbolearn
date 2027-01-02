//! Stage independent column reads before advancing the serial recurrence.
//! A tile never reads a step from the adjacent trajectory or its padding.

use super::{Pair, apply_base, baseline, compose, step, weights};
use cubecl::prelude::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn read(
    input: &[f64],
    n: usize,
    row: usize,
    lanes: usize,
    start: usize,
    end: usize,
    gamma: f64,
    lambda: f64,
    high: f64,
    correction: f64,
    limit: f64,
    out: &mut [f64],
    #[comptime] write: bool,
    #[comptime] planes: usize,
    #[comptime] precise: bool,
    #[comptime] group: usize,
) -> Pair {
    let mut g = high;
    let mut low = correction;
    let mut done = 0usize;
    if comptime![!precise && group > 1] {
        let mut r = Array::<f64>::new(group);
        let mut d = Array::<f64>::new(group);
        let mut c = Array::<f64>::new(group);
        let mut v = Array::<f64>::new(group);
        let mut q = Array::<f64>::new(group);
        let full = (end - start) / group;
        for chunk in 0..full {
            let top = end - 1 - chunk * group;
            #[unroll]
            for k in 0..group {
                let i = (top - k) * lanes + row;
                r[k] = input[i];
                let (discount, trace) = weights(input, n, i, gamma, lambda, planes);
                d[k] = discount;
                c[k] = trace;
                if comptime![planes == 2] {
                    v[k] = 0.;
                    q[k] = 0.;
                } else {
                    q[k] = baseline(input, n, i, planes);
                    if comptime![planes == 3] {
                        // Here v == q. Its residual lies between zero
                        // and q. Stage the intercept in the spare slot.
                        // Preserve signed zero on a closed transition.
                        v[k] = if discount > 0.0 {
                            fma(discount, (1.0 - trace) * q[k], r[k])
                        } else {
                            r[k]
                        };
                    } else {
                        v[k] = input[2 * n + i];
                    }
                }
            }
            #[unroll]
            for k in 0..group {
                g = if comptime![planes == 3] {
                    apply_base(r[k], q[k], q[k], d[k], c[k], v[k], g, limit, planes)
                } else {
                    compose(r[k], v[k], q[k], d[k], c[k], g, limit, planes)
                };
                if write {
                    out[(top - k) * lanes + row] = g;
                }
            }
        }
        done = full * group;
    }
    for offset in done..end - start {
        let i = (end - 1 - offset) * lanes + row;
        let next = step(input, n, i, gamma, lambda, g, low, limit, planes, precise);
        g = next.high;
        low = next.low;
        if write {
            out[i] = g;
        }
    }
    Pair { high: g, low }
}

// Exclusive end of the last closed step in [start, end), or start.
// Read only the weight fields while locating the two tile boundaries.
// Load an entire group before inspecting the hit mask.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn cut(
    input: &[f64],
    n: usize,
    row: usize,
    lanes: usize,
    start: usize,
    end: usize,
    gamma: f64,
    lambda: f64,
    #[comptime] planes: usize,
) -> usize {
    let mut hi = end;
    let mut found = start;
    while hi >= start + 8 {
        let mut hits = 0u32;
        #[unroll]
        for j in 0..8 {
            let i = (hi - 8 + j) * lanes + row;
            let (d, c) = weights(input, n, i, gamma, lambda, planes);
            if d == 0. || c == 0. {
                hits |= 1u32 << j;
            }
        }
        if hits != 0 {
            found = hi - (hits.leading_zeros() as usize - 24);
            break;
        }
        hi -= 8;
    }
    if found == start {
        while hi > start {
            let i = (hi - 1) * lanes + row;
            let (d, c) = weights(input, n, i, gamma, lambda, planes);
            if d == 0. || c == 0. {
                found = hi;
                break;
            }
            hi -= 1;
        }
    }
    found
}
