//! Assign an entire CUDA warp to a state and rule. Slots keep their lane across all passes.
use cubecl::prelude::*;

// Track the first return separately to preserve a constant row.
#[cube]
#[allow(clippy::too_many_arguments)]
fn conditional<F: Float>(
    action: usize,
    s: usize,
    a: usize,
    e: usize,
    role: usize,
    index: &[u32],
    data: &[F],
    output: &[F],
) -> F {
    let zero = F::cast_from(0.0_f32);
    let base = 3 * s + 2 * a;
    let first = index[s + 1 + action] as usize;
    let end = index[s + 2 + action] as usize;
    let mut total = zero;
    let mut tail = zero;
    let mut initial = zero;
    let mut constant = true;
    for k in first..end {
        let child = index[s + a + 2 + k] as usize;
        let x = data[base + e + k] + data[base + 2 * e + k] * output[role * s + child];
        if k == first {
            initial = x;
        } else if x != initial {
            constant = false;
        }
        let term = data[base + k] * x;
        let sum = total + term;
        if term.abs() > total.abs() {
            tail += (term - sum) + total;
        } else {
            tail += (total - sum) + term;
        }
        total = sum;
    }
    select(constant, initial, total + tail)
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn level<F: Float>(
    begin: usize,
    span: usize,
    base_rule: usize,
    passes: usize,
    s: usize,
    a: usize,
    e: usize,
    index: &[u32],
    data: &[F],
    out: &mut [F],
    picks: &mut [u32],
) {
    let warp = ABSOLUTE_POS / 32;
    let lane = UNIT_POS_PLANE as usize;
    if warp < span * passes {
        let role = base_rule + warp / span;
        let row = begin + warp % span;
        let state = role * s + row;
        let first = index[row] as usize;
        let end = index[row + 1] as usize;
        let v = data[row];
        if first == end {
            if lane == 0 {
                out[state] = v;
                picks[state] = u32::MAX;
                picks[3 * s + state] = u32::MAX;
            }
        } else {
            let zero = F::cast_from(0.0_f32);
            let one = F::cast_from(1.0_f32);
            let half = F::cast_from(0.5_f32);
            let limit = F::max_value();
            let q = 3 * s + role * a;
            let pi = q + 3 * a;
            let mut high = -limit;
            let mut low = limit;
            let mut top_index = u32::cast_from(u32::MAX);
            let mut invalid = 0u32;
            let mut i = first + lane;
            while i < end {
                let x = conditional(i, s, a, e, role, index, data, &*out);
                out[q + i] = x;
                invalid = select(x.abs() <= limit, invalid, 1u32);
                if x > high || top_index == u32::MAX {
                    high = x;
                    top_index = (i - first) as u32;
                }
                low = low.min(x);
                i += 32;
            }
            sync_plane();
            let top = plane_max(high);
            let tied = top == plane_min(low);
            let chosen = plane_min(select(high == top, top_index, u32::MAX));
            let soft = role == 2 && !tied;
            let mut mass = one;
            if soft {
                let t = data[2 * s + row];
                let mut peak = -limit;
                i = first + lane;
                while i < end {
                    let x = out[q + i];
                    let delta = top - x;
                    let mut gap = delta / t;
                    if delta > limit {
                        gap = (half * top - half * x) / (half * t);
                    }
                    invalid = select(gap.abs() <= limit, invalid, 1u32);
                    let logit = data[3 * s + a + i] - gap;
                    peak = peak.max(logit);
                    out[pi + i] = logit;
                    i += 32;
                }
                sync_plane();
                peak = plane_max(peak);
                let mut sum = zero;
                i = first + lane;
                while i < end {
                    let z = (out[pi + i] - peak).exp();
                    sum += z;
                    out[pi + i] = z;
                    i += 32;
                }
                sync_plane();
                mass = plane_sum(sum);
            }
            let mut dot = zero;
            let mut largest = -one;
            let mut modal = u32::cast_from(u32::MAX);
            i = first + lane;
            while i < end {
                let mut p = data[3 * s + i];
                if soft {
                    p = out[pi + i] / mass;
                } else if role == 1 {
                    p = select((i - first) as u32 == chosen, one, zero);
                }
                out[pi + i] = p;
                dot += p * out[q + i];
                if p > largest {
                    largest = p;
                    modal = (i - first) as u32;
                }
                i += 32;
            }
            sync_plane();
            let peak = plane_max(largest);
            let mode = plane_min(select(largest == peak, modal, u32::MAX));
            let mean = plane_sum(dot);
            let bad = plane_max(invalid);
            if lane == 0 {
                let m = data[s + row];
                let x = select(tied, out[q + first], mean);
                out[state] = select(v == x, v, m * v + (one - m) * x);
                picks[state] = select(bad == 0, chosen, u32::MAX - 1);
                picks[3 * s + state] = mode;
            }
        }
    }
}
