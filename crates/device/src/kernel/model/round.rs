//! Resume a group of independent trees after device inference. The pending edge and visit counter are private to search. The evaluator sees only row-major input and output buffers, including inactive rows.

use super::*;
#[cfg(not(feature = "cuda"))]
use crate::recurrent::Numeric;

#[cfg(any(test, feature = "cuda"))]
#[path = "round/live.rs"]
pub(crate) mod live;

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn advance<S: Numeric>(
    row: usize,
    round: u32,
    rounds: u32,
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    initial: &[S],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    latent: &mut [S],
    pending: &mut [u32],
    parents: &mut [S],
    actions: &mut [u32],
    visits: &mut [u32],
    children: &mut [S],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
    actor: &mut [u32],
    discount: &mut [f64],
) {
    let d = dims(params);
    let h = latent.len() / d.edges;
    let mut visit = 0u32;
    if round == 0 {
        begin(
            d, row, params, reals, index, weights, values, tree, data, out, scores,
        );
        let state = params[HEADER + row] as usize;
        for j in 0..h {
            latent[row * h + j] = initial[state * h + j];
        }
    } else {
        visit = pending[row];
        let action = pending[row + d.b] as usize;
        if action < d.a {
            let edge = pending[row + 2 * d.b];
            let parent = (edge & 0x7fff_ffffu32) as usize;
            let branch = edge < 0x8000_0000u32;
            out[row + 2 * d.b] += 1;
            let leaf = allocate_node(d, tree, row, branch, out[row + 2 * d.b] as usize);
            let mut finite = true;
            for j in 0..h {
                let x = children[row * h + j];
                finite = finite && x >= S::min_value() && x <= S::max_value();
                if leaf < d.edges {
                    latent[leaf * h + j] = x;
                }
            }
            let valid = finite
                && install(
                    d,
                    action,
                    row,
                    parent,
                    leaf,
                    actor[row] as usize,
                    discount[row],
                    tree,
                    data,
                    &*reward,
                    &*value,
                    &*prior,
                    false,
                );
            if valid {
                backup::backup(d, row, params, reals, tree, data, out, scores, leaf, true);
                visit = next_visit(d, row, params, reals, tree, &*data, out, scores, visit);
            } else {
                out[row + d.b] = 2;
                visit = params[HEADER + row + d.b];
            }
        }
    }
    let (node, action, branch) = seek(d, row, params, reals, tree, data, out, scores, &mut visit);
    if round == rounds {
        // The plan bounds the number of new edges for every row.
        if action < d.a {
            out[row + d.b] = 2;
        }
        policy::finish(d, row, &*tree, &*data, out, scores, params, reals);
    } else {
        pending[row] = visit;
        pending[row + d.b] = action as u32;
        // Plan dimensions fit in `i32`. Use the free high bit to mark a horizon leaf across inference without another device buffer.
        pending[row + 2 * d.b] = node as u32 | if branch { 0u32 } else { 0x8000_0000u32 };
        actions[row] = slots::original(d, &*tree, &*data, node, action) as u32;
        visits[row] = visit;
        // Padding is deterministic even when the model reads a full batch. An omitted live reply fails actor validation.
        for j in 0..h {
            parents[row * h + j] = if action < d.a {
                latent[node * h + j]
            } else {
                S::from_int(0)
            };
            children[row * h + j] = S::from_int(0);
        }
        for p in 0..d.p {
            reward[row * d.p + p] = 0.;
            value[row * d.p + p] = 0.;
        }
        for a in 0..d.a {
            prior[row * d.a + a] = -1.;
        }
        actor[row] = 0xffff_ffffu32;
        discount[row] = 0.;
    }
}

#[cfg(feature = "cuda")]
#[cube(launch)]
pub(crate) fn drive<S: Numeric>(
    round: u32,
    rounds: u32,
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    initial: &[S],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    latent: &mut [S],
    pending: &mut [u32],
    parents: &mut [S],
    actions: &mut [u32],
    visits: &mut [u32],
    children: &mut [S],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
    actor: &mut [u32],
    discount: &mut [f64],
) {
    let row = ABSOLUTE_POS;
    if row < params[0] as usize {
        advance(
            row, round, rounds, params, reals, index, weights, values, initial, tree, data, out,
            scores, latent, pending, parents, actions, visits, children, reward, value, prior,
            actor, discount,
        );
    }
}

#[cfg(test)]
#[path = "round/tests.rs"]
mod tests;
