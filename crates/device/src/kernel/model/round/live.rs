//! Prepare a variable-support prediction without a trip to the host.
//! Use the same ranks, mask semantics, and cuts as crate::plan::start.

use super::*;

#[cfg(feature = "cuda")]
#[cube(launch)]
pub(crate) fn clear<S: Numeric>(
    max_budget: u32,
    rollout_seed: u32,
    params: &mut [u32],
    states: &mut [S],
    actors: &mut [u32],
    values: &mut [f64],
    priors: &mut [f64],
    exclude: &mut [u32],
    budgets: &mut [u32],
) {
    let row = ABSOLUTE_POS;
    let rows = actors.len();
    if row == 0 {
        params[crate::plan::ROLLOUT_SEED] = rollout_seed;
    }
    if row < rows {
        actors[row] = 0xffff_ffffu32;
        budgets[row] = max_budget;
        let h = states.len() / rows;
        let p = values.len() / rows;
        let n = priors.len() / rows;
        for i in 0..h {
            states[row * h + i] = S::from_int(0);
        }
        for i in 0..p {
            values[row * p + i] = 0.;
        }
        for i in 0..n {
            priors[row * n + i] = -1.;
            exclude[row * n + i] = 0;
        }
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn candidates(automatic: bool, cap: u32, budget: u32) -> u32 {
    let mut width = cap;
    if automatic {
        width = 1;
        for levels in 1u32..32u32 {
            let affordable = budget / levels;
            if affordable <= width {
                break;
            }
            width = affordable.min(1u32 << levels);
        }
    }
    width
}

// End a phase only when a smaller group will actually get a visit.
// An incomplete round has one visit per remaining slot. At two survivors
// the remaining complete pairs are one phase. Dividing twice avoids
// overflowing the product of phase count and survivor count.
#[cfg_attr(feature = "cuda", cube)]
fn schedule(d: Dims, row: usize, width: u32, budget: u32, params: &mut [u32]) {
    let mut phases = 0u32;
    let mut tail = width.max(1) - 1;
    while tail > 0 {
        phases += 1;
        tail >>= 1;
    }
    let mut left = budget;
    let mut n = width;
    for i in 0..d.levels {
        let mut cut = 0xffff_ffffu32;
        let mut keep = 0u32;
        if left > 0 && n > 1 {
            let planned = if n == 2 {
                left
            } else {
                (budget / phases / n).max(1)
            };
            let rounds = planned.min(left / n);
            left -= rounds * n;
            if left > 0 {
                cut = budget - left;
                let next = (n / 2).max(2);
                if rounds < planned || left < next {
                    keep = left;
                    left = 0;
                } else {
                    keep = next;
                    n = next;
                }
            }
        }
        let off = HEADER + row + (3 + 2 * i) * d.b;
        params[off] = cut;
        params[off + d.b] = keep;
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn shortlist(
    d: Dims,
    row: usize,
    cap: u32,
    params: &mut [u32],
    reals: &[Real],
    scores: &mut [Real],
    weights: &[Real],
) -> u32 {
    let base = HEADER + row + (3 + 2 * d.levels) * d.b;
    let mut count = 0usize;
    if cap > 0 {
        for a in 0..d.a {
            let w = weights[row * d.a + a];
            if w > 0. {
                let key = if d.noisy {
                    w.ln() + reals[3 + row + a * d.b]
                } else {
                    w
                };
                scores[row + (3 + d.a + a) * d.b] = key;
                let mut rank = count;
                while rank > 0 {
                    let b = params[base + (rank - 1) * d.b] as usize;
                    if !halving::ahead(
                        key,
                        w,
                        a,
                        scores[row + (3 + d.a + b) * d.b],
                        weights[row * d.a + b],
                        b,
                    ) {
                        break;
                    }
                    if rank < cap as usize {
                        params[base + rank * d.b] = b as u32;
                    }
                    rank -= 1;
                }
                if rank < cap as usize {
                    params[base + rank * d.b] = a as u32;
                    count = (count + 1).min(cap as usize);
                }
            }
        }
    }
    count as u32
}

#[allow(clippy::unnecessary_cast, reason = "Real can also be f32")]
#[cfg_attr(feature = "cuda", cube)]
fn prepare<S: Numeric>(
    row: usize,
    max_budget: u32,
    cap: u32,
    flags: u32,
    states: &[S],
    actors: &[u32],
    values: &[f64],
    priors: &[f64],
    exclude: &[u32],
    budgets: &[u32],
    params: &mut [u32],
    reals: &[Real],
    index: &mut [u32],
    weights: &mut [Real],
    estimates: &mut [Real],
    scores: &mut [Real],
) {
    let d = dims(&*params);
    let h = states.len() / d.b;
    let i = row * (2 + d.a);
    let a = row * d.a;
    let p = row * d.p;
    let actor = actors[row] as usize;
    let chance = actor == d.p;
    let mut valid = actor < d.p || (chance && d.stochastic);
    for j in 0..h {
        let x = states[row * h + j];
        valid = valid && x >= S::min_value() && x <= S::max_value();
    }
    for j in 0..d.p {
        let v = values[p + j] as Real;
        valid = valid && v.abs() <= Real::MAX;
        estimates[p + j] = v;
    }
    // Normalize before masking, even on excluded slots. In a decision
    // the remaining priors keep their scale unless all mass was excluded.
    let (ok, legal, scale, mass, _end) = scan(priors, a, d.a, chance);
    valid = valid && ok;
    let mut remaining = 0.0_f64;
    let mut removed = false;
    let mut support = 0u32;
    for k in 0..d.a {
        let w = normalized_prior(priors[a + k], scale, mass, legal);
        let rounded = w as Real;
        valid = valid && (w <= 0. || rounded > 0.);
        if exclude[a + k] != 0 {
            removed = removed || rounded > 0.;
            weights[a + k] = -one();
        } else {
            weights[a + k] = rounded;
            if rounded >= 0. {
                support += 1;
                remaining += rounded as f64;
            }
        }
    }
    if !valid || (chance && remaining == 0.) {
        support = 0;
        for k in 0..d.a {
            weights[a + k] = -one();
        }
    } else if support > 0 && (remaining == 0. || (chance && removed)) {
        for k in 0..d.a {
            let w = weights[a + k];
            if w >= 0. {
                weights[a + k] = if remaining == 0. {
                    (1.0_f64 / support as f64) as Real
                } else {
                    (w as f64 / remaining) as Real
                };
            }
        }
    }
    if !valid {
        for j in 0..d.p {
            estimates[p + j] = zero();
        }
    }
    index[i] = if !valid {
        0xffff_ffffu32
    } else if chance {
        0u32
    } else {
        actor as u32
    };
    index[i + 1] = if valid && chance { 1u32 } else { 0u32 };
    let limit = budgets[row].min(max_budget);
    let budget = if support > 1 || (support == 1 && (chance || flags & 1 != 0)) {
        limit
    } else {
        0u32
    };
    let permitted = if chance {
        0u32
    } else {
        candidates(flags & 2 != 0, cap, limit)
    };
    let width = shortlist(d, row, permitted, params, reals, scores, &*weights);
    params[HEADER + row + d.b] = budget;
    params[HEADER + row + 2 * d.b] = width;
    schedule(d, row, width, budget, params);
}

#[cfg(feature = "cuda")]
#[cube(launch)]
pub(crate) fn pack<S: Numeric>(
    max_budget: u32,
    cap: u32,
    flags: u32,
    states: &[S],
    actors: &[u32],
    values: &[f64],
    priors: &[f64],
    exclude: &[u32],
    budgets: &[u32],
    params: &mut [u32],
    reals: &[Real],
    index: &mut [u32],
    weights: &mut [Real],
    estimates: &mut [Real],
    scores: &mut [Real],
) {
    let row = ABSOLUTE_POS;
    if row < actors.len() {
        prepare(
            row, max_budget, cap, flags, states, actors, values, priors, exclude, budgets, params,
            reals, index, weights, estimates, scores,
        );
    }
}

#[cfg(test)]
#[path = "live/tests.rs"]
mod tests;
