//! Shared table traversal and visit schedule. Each instantiation has one concrete scalar type.

use super::*;

// Give CubeCL a concrete return type for standalone literals and casts.
// A local Rust type annotation would describe the host value during expansion.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn zero() -> Real {
    0.0
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn one() -> Real {
    1.0
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn count_as_real(n: u32) -> Real {
    n as Real
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn prob(d: Dims, data: &[Real], node: usize, a: usize) -> Real {
    data[node + (1 + 3 * d.p) * d.n + a * d.edges]
}

#[cfg_attr(feature = "cuda", cube)]
fn install(
    d: Dims,
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    node: usize,
    state: usize,
) {
    let i = state * (2 + d.a);
    let r = state * d.a;
    tree[node + 4 * d.n] = 0;
    let mut active = 0u32;
    let mut end = 0usize;
    for p in 0..d.p {
        data[node + (1 + p) * d.n] = values[state * d.p + p];
        data[node + (1 + 2 * d.p + p) * d.n] = 0.0;
    }
    if d.depth == 1 {
        // A horizon leaf cannot be selected as a parent. Only the noise estimate needs to distinguish an ongoing state from a terminal.
        if d.standard {
            for a in 0..d.a {
                if weights[r + a] >= 0.0 {
                    active = 1;
                    break;
                }
            }
        }
    } else {
        tree[node] = state as u32;
        tree[node + 2 * d.n] = index[i];
        tree[node + 3 * d.n] = index[i + 1];
        for a in 0..d.a {
            let prior = weights[r + a];
            if node < d.edges {
                data[node + (1 + 3 * d.p) * d.n + a * d.edges] = prior;
                tree[node + 6 * d.n + a * d.edges] = 0;
            }
            // Match the recurrent layout. A retained tree needs the original support after decision weights have overwritten the priors.
            if prior >= 0.0 {
                active += 1;
                end = a + 1;
            }
        }
    }
    tree[node + 5 * d.n] = support_word(d.a, active, end);
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn expand(
    d: Dims,
    index: &[u32],
    table: &[Real],
    weights: &[Real],
    values: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    node: usize,
    a: usize,
    child: usize,
) {
    let state = tree[node] as usize;
    let next = index[state * (2 + d.a) + 2 + a] as usize;
    let edge = (state * d.a + a) * (1 + d.p);
    install(d, index, weights, values, tree, data, child, next);
    tree[child + d.n] = node as u32;
    tree[node + 6 * d.n + a * d.edges] = child as u32;
    data[child] = table[edge];
    for p in 0..d.p {
        data[child + (1 + d.p + p) * d.n] = table[edge + 1 + p];
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn begin(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
) {
    let state = params[HEADER + row] as usize;
    let i = state * (2 + d.a);
    let r = state * d.a;
    tree[row] = if d.split < d.n {
        params[params.len() - 2 * d.b + row]
    } else {
        state as u32
    };
    tree[row + d.n] = if d.common * d.b < d.n {
        params[params.len() - d.b + row]
    } else {
        row as u32
    };
    // A rejected live root has no support and a zero budget. Preserve the validation error while keeping the actor safe for readout.
    let invalid = index[i] == u32::MAX;
    tree[row + 2 * d.n] = if invalid { 0u32 } else { index[i] };
    tree[row + 3 * d.n] = index[i + 1];
    tree[row + 4 * d.n] = 0;
    if d.edges < d.n && d.depth > 1 {
        tree[6 * d.n + d.a * d.edges + row] = 0;
    }
    for p in 0..d.p {
        data[row + (1 + p) * d.n] = values[state * d.p + p];
    }
    out[row] = 0;
    out[row + d.b] = if invalid { 2u32 } else { 0u32 };
    out[row + 2 * d.b] = 0;
    for i in 0..3usize {
        out[row + (3 + 2 * d.a + i) * d.b] = 0;
    }
    scores[row] = 1.0;
    scores[row + d.b] = 0.0;
    scores[row + 2 * d.b] = 0.0;
    backup::refresh_scale(d, row, scores);
    let priors = if d.noisy { 3 + d.a * d.b } else { 3usize };
    for a in 0..d.a {
        tree[row + 6 * d.n + a * d.edges] = 0;
        data[row + (1 + 3 * d.p) * d.n + a * d.edges] = if reals.len() > priors {
            reals[priors + row + a * d.b]
        } else {
            weights[r + a]
        };
        out[row + (3 + d.a + a) * d.b] = 0;
        scores[row + (3 + d.a + a) * d.b] = 0.0;
    }
    // After the cut schedule the plan lists just the active candidates, in order. The visit planes double as this list until reporting.
    let ranked = params[HEADER + row + 2 * d.b] as usize;
    for rank in 0..ranked {
        let slot = params[HEADER + row + (3 + 2 * d.levels + rank) * d.b];
        out[row + (3 + rank) * d.b] = slot;
        out[row + (3 + d.a + slot as usize) * d.b] = 1;
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn first_action(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    visit: u32,
) -> usize {
    // The first round compares only unvisited candidates. All have the same completed value, so the host's existing prior and noise order suffices.
    // A budget smaller than the shortlist visits its prefix and then stops.
    let width = params[HEADER + row + 2 * d.b];
    if visit < width {
        out[row + (3 + visit as usize) * d.b] as usize
    } else if width == 0 {
        policy::allocate(d, row, row, tree, data, out, scores, reals, visit)
    } else if width == 1 {
        out[row + 3 * d.b] as usize
    } else {
        halving::allocate(d, row, params, reals, tree, data, out, scores, width, visit)
    }
}

// Stop at the first unknown edge, terminal, or horizon leaf.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn descend(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    visit: u32,
) -> (usize, usize, usize, bool) {
    let mut node = row;
    let mut action = first_action(d, row, params, reals, tree, data, out, scores, visit);
    let mut child = link(d, tree, node, action);
    let mut depth = 1usize;
    // Slot zero has no incoming edge. Every live read below belongs to the same row.
    while child != 0 && depth < d.depth {
        if tree[child + 5 * d.n] == 0 {
            break;
        }
        node = child;
        action = policy::allocate(d, row, node, tree, data, out, scores, reals, visit);
        child = link(d, tree, node, action);
        depth += 1;
    }
    (node, action, child, depth < d.depth)
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn solve(
    row: usize,
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    table: &[Real],
    weights: &[Real],
    values: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
) {
    let d = dims(params);
    begin(
        d, row, params, reals, index, weights, values, tree, data, out, scores,
    );
    let budget = params[HEADER + row + d.b];
    let mut visit = 0u32;
    while visit < budget {
        let (parent, action, old, branch) =
            descend(d, row, params, reals, &*tree, &*data, out, scores, visit);
        let mut leaf = old;
        if old == 0 {
            out[row + 2 * d.b] += 1;
            leaf = allocate_node(d, tree, row, branch, out[row + 2 * d.b] as usize);
            expand(
                d, index, table, weights, values, tree, data, parent, action, leaf,
            );
        }
        backup::backup(
            d,
            row,
            params,
            reals,
            tree,
            data,
            out,
            scores,
            leaf,
            old == 0,
        );
        visit = next_visit(d, row, params, reals, tree, &*data, out, scores, visit);
    }
    if budget == 0 {
        unvisited(d, row, &*tree, &*data, out, scores, params, reals);
    } else {
        policy::finish(d, row, &*tree, &*data, out, scores, params, reals);
    }
}

// A one-step return is fixed after expansion. Every complete round between cuts increments all survivors equally. No intermediate score can affect it.
#[cfg_attr(feature = "cuda", cube)]
fn add_rounds(d: Dims, row: usize, tree: &mut [u32], out: &[u32], width: u32, rounds: u32) {
    if rounds > 0 {
        let live = width as usize;
        for i in 0..live {
            let a = halving::candidate(d, row, out, live, i);
            let child = link(d, &*tree, row, a);
            tree[child + 4 * d.n] += rounds;
        }
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn next_visit(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    tree: &mut [u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    visit: u32,
) -> u32 {
    let budget = params[HEADER + row + d.b];
    // A failed backup has no valid next action. End this row before ranking, including the depth-one shortcut below. Other rows in the same warp or callback block can still complete their work.
    let mut next = if out[row + d.b] == 0 {
        visit + 1
    } else {
        budget
    };
    let mut width = params[HEADER + row + 2 * d.b];
    if d.depth == 1 && next == width && next < budget {
        for i in 0..d.levels {
            let pos = HEADER + row + (3 + 2 * i) * d.b;
            let end = params[pos];
            if end >= budget {
                break;
            }
            add_rounds(d, row, tree, &*out, width, (end - next) / width);
            next = end;
            // Keep the old prefix until every selection in a delayed
            // cut has been made. Its scores can change with each visit.
            let keep = params[pos + d.b];
            let draws = if d.reconsider { keep } else { 1u32 };
            let cut = if d.reconsider { 0u32 } else { keep };
            for _ in 0..draws {
                let action = halving::rank(
                    d,
                    row,
                    &*tree,
                    data,
                    out,
                    scores,
                    reals,
                    width as usize,
                    cut,
                );
                if d.reconsider {
                    let child = link(d, &*tree, row, action);
                    tree[child + 4 * d.n] += 1;
                }
            }
            if d.reconsider {
                halving::keep_leaders(d, row, &*tree, out, width as usize);
                next += keep;
            }
            width = keep;
        }
        // The host schedule encodes a partial round as one final narrowing.
        add_rounds(d, row, tree, &*out, width, (budget - next) / width);
        next = budget;
    }
    next
}

// Leave room for weighting by a 32-bit count. A power of two lifts even the least subnormal into the normal range without rounding.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn tiny(peak: Real) -> bool {
    peak > 0. && peak < Real::MIN_POSITIVE * 4294967296.0
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn lift() -> Real {
    18446744073709551616.0
}

#[cfg(feature = "cuda")]
#[cube(launch)]
pub(crate) fn search(
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    table: &[Real],
    weights: &[Real],
    values: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
) {
    let row = crate::kernel::rows::row(params[0] as usize);
    if row < params[0] as usize {
        solve(
            row, params, reals, index, table, weights, values, tree, data, out, scores,
        );
    }
}

// With no visits, every supported Q equals the initial prediction. This common value cancels from the logit differences. The policy is the normalized reference, and both value heads return the initial prediction. Noise only affects the winner of the initial shortlist.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn unvisited(
    d: Dims,
    row: usize,
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    params: &[u32],
    reals: &[Real],
) {
    let nature = tree[row + 3 * d.n] != 0;
    let ranked = params[HEADER + row + 2 * d.b] != 0;
    let uniform = !nature && !ranked && d.rule == 1;
    let base = 3 + 2 * d.a;
    let mut best = policy::lowest();
    let mut weight = policy::lowest();
    let mut winner = d.a;
    let mut total = zero();
    for a in 0..d.a {
        let prior = prob(d, data, row, a);
        let policy = row + (3 + a) * d.b;
        let slot = policy + d.a * d.b;
        out[policy] = 0;
        let reference = backup::reference(prior, uniform).max(0.);
        scores[policy] = reference;
        total += reference;
        if !nature {
            let eligible = !ranked || out[slot] == 1;
            let mut key = policy::lowest();
            if prior > 0. && eligible {
                key = if ranked {
                    let noise = if d.noisy {
                        reals[3 + row + a * d.b]
                    } else {
                        zero()
                    };
                    (prior.ln() + noise).max(policy::lowest())
                } else {
                    prior
                };
                if halving::ahead(key, prior, a, best, weight, winner) {
                    winner = a;
                    best = key;
                    weight = prior;
                }
            }
            scores[slot] = if ranked { key } else { policy::lowest() };
        }
    }
    if winner < d.a {
        out[row] = winner as u32 + 1;
    }
    if d.depth <= 1 {
        out[row + (3 + d.a) * d.b] = tree[row + 2 * d.n];
    }
    if !nature && total > 0. {
        for a in 0..d.a {
            scores[row + (3 + a) * d.b] /= total;
        }
    }
    for p in 0..d.p {
        let v = data[row + (1 + p) * d.n];
        scores[row + (base + p) * d.b] = v;
        scores[row + (base + d.p + p) * d.b] = v;
        for a in 0..d.a {
            scores[row + (base + 2 * d.p + a * d.p + p) * d.b] = if prob(d, data, row, a) >= 0. {
                v
            } else {
                zero()
            };
        }
    }
}

// When no row can take a visit, all backends need the same root initialization, validation, and readout. Keep transition specialization, descent, expansion, and backup out of this kernel.
#[cfg(feature = "cuda")]
#[cube(launch)]
pub(crate) fn report_roots(
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
) {
    let row = ABSOLUTE_POS;
    if row < params[0] as usize {
        let d = dims(params);
        begin(
            d, row, params, reals, index, weights, values, tree, data, out, scores,
        );
        unvisited(d, row, &*tree, &*data, out, scores, params, reals);
    }
}
