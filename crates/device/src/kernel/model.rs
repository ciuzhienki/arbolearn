//! Inline a user-provided Rust prediction in the row program.
// CubeCL expresses inclusive bounds as primitive comparisons.
#![allow(clippy::manual_range_contains)]
use super::*;
#[cfg(test)]
use crate::Dynamics;
use crate::kernel::prior::{normalized_prior, scan};
use crate::nn::_latent as network;
use crate::recurrent::{Projection, Request, StateScalar, TypedDynamics};
#[path = "model/batch.rs"]
pub(crate) mod batch;
#[path = "model/driver.rs"]
mod driver;
#[path = "model/group.rs"]
mod group;
#[path = "model/round.rs"]
pub(crate) mod round;
#[path = "model/slots.rs"]
mod slots;
#[cfg(feature = "cuda")]
#[path = "model/warp.rs"]
pub(crate) mod warp;
pub(crate) use group::grouped;

#[cfg_attr(feature = "cuda", cube)]
fn fresh(d: Dims, row: usize, node: usize, projections: usize, visit: u32, tree: &[u32]) -> bool {
    // Only `from_latent` appends projection slots. A node's first outgoing expansion sees exactly one incoming visit. The root starts at visit zero.
    node < projections
        && ((node == row && visit == 0) || (node != row && tree[node + 4 * d.n] == 1))
}

#[cfg_attr(feature = "cuda", cube)]
fn predict<M: TypedDynamics<S>, S: StateScalar, C: Projection<S>>(
    d: Dims,
    request: Request,
    slot: usize,
    projections: usize,
    row: usize,
    node: usize,
    leaf: usize,
    parameters: &[S],
    tree: &mut [u32],
    data: &mut [Real],
    latent: &mut [S],
    child: &mut [S],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) -> bool {
    let h = latent.len() / d.edges;
    let features = row * h;
    let players = row * d.p;
    let actions = row * d.a;
    for j in 0..h {
        child[features + j] = S::from_int(0);
    }
    for p in 0..d.p {
        reward[players + p] = 0.0;
        value[players + p] = 0.0;
    }
    // Only a validated projected latent model can omit the policy head. Custom transitions always write and validate all outputs.
    let pruned = node < projections && leaf >= d.edges && !d.single;
    if !pruned {
        for a in 0..d.a {
            prior[actions + a] = -1.0;
        }
    }
    let (actor, discount) = if node < projections {
        let base = (d.b + node) * h;
        for j in 0..h {
            child[features + j] = child[base + j];
        }
        C::predict(
            request,
            parameters,
            &latent[node * h..node * h + h],
            &mut child[features..features + h],
            &mut reward[players..players + d.p],
            &mut value[players..players + d.p],
            &mut prior[actions..actions + d.a],
            pruned,
        )
    } else {
        M::predict(
            request,
            parameters,
            &latent[node * h..node * h + h],
            &mut child[features..features + h],
            &mut reward[players..players + d.p],
            &mut value[players..players + d.p],
            &mut prior[actions..actions + d.a],
        )
    };
    let mut finite = true;
    for j in 0..h {
        let x = child[features + j];
        finite = finite && x >= S::min_value() && x <= S::max_value();
        if leaf < d.edges {
            latent[leaf * h + j] = x;
        }
    }
    finite
        && install(
            d, slot, row, node, leaf, actor, discount, tree, data, &*reward, &*value, &*prior,
            pruned,
        )
}

// The source row locates the prediction in the current batch or in the cache. All predictors use the same validation and tree layout.
#[cfg_attr(feature = "cuda", cube)]
fn install(
    d: Dims,
    action: usize,
    source_row: usize,
    node: usize,
    leaf: usize,
    actor: usize,
    discount: f64,
    tree: &mut [u32],
    data: &mut [Real],
    reward: &[f64],
    value: &[f64],
    prior: &[f64],
    pruned: bool,
) -> bool {
    let players = source_row * d.p;
    let actions = source_row * d.a;
    let chance = actor == d.p;
    // A live latent leaf at the horizon has all actions. Bounded `tanh` outputs and finite `f32` weights keep each binary64 dot product finite. A single-precision tree must still check every positive normalized prior for underflow, even at the horizon.
    let (valid, support, scale, mass, end) = if pruned {
        let count = if discount > 0. { d.a as u32 } else { 0u32 };
        (true, count, 1.0_f64, 0.0_f64, d.a)
    } else {
        scan(prior, actions, d.a, chance)
    };
    let mut ok =
        valid && (actor < d.p || (chance && d.stochastic)) && discount >= 0.0 && discount <= 1.0;
    for p in 0..d.p {
        // Match `Table::to_f32`. Normalize priors and evaluate the model before rounding only the planes that enter search.
        let r = reward[players + p] as Real;
        let v = value[players + p] as Real;
        ok = ok && r.abs() <= Real::MAX && v.abs() <= Real::MAX;
        data[leaf + (1 + p) * d.n] = v;
        data[leaf + (1 + d.p + p) * d.n] = r;
        data[leaf + (1 + 2 * d.p + p) * d.n] = 0.0;
    }
    if ok {
        tree[node + 6 * d.n + action * d.edges] = leaf as u32;
        tree[leaf + d.n] = node as u32;
        tree[leaf + 2 * d.n] = if chance { 0u32 } else { actor as u32 };
        tree[leaf + 3 * d.n] = if chance { 1u32 } else { 0u32 };
        tree[leaf + 4 * d.n] = 0;
        tree[leaf + 5 * d.n] = support;
        data[leaf] = discount as Real;
    }
    if ok && (leaf < d.edges || d.single) {
        ok = slots::write(
            d, tree, data, leaf, prior, actions, support, scale, mass, end,
        );
    }
    ok
}

// Finish visits to known leaves locally. Both batched drivers request only missing edges. A returned action of `d.a` marks a completed tree.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn seek(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    visit: &mut u32,
) -> (usize, usize, bool) {
    let mut branch = false;
    let mut parent = row;
    let mut action = d.a;
    while *visit < params[HEADER + row + d.b] {
        let (node, slot, old, expandable) =
            descend(d, row, params, reals, &*tree, &*data, out, scores, *visit);
        if old == 0 {
            parent = node;
            action = slot;
            branch = expandable;
            break;
        }
        backup::backup(d, row, params, reals, tree, data, out, scores, old, false);
        *visit = next_visit(d, row, params, reals, tree, &*data, out, scores, *visit);
    }
    (parent, action, branch)
}

// A visit can finish after a grouped projection or a single prediction. Both schedules install the leaf and back up along exactly the same path.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn complete<M: TypedDynamics<S>, S: StateScalar, C: Projection<S>>(
    d: Dims,
    row: usize,
    original_row: usize,
    projections: usize,
    visit: u32,
    parent: usize,
    action: usize,
    old: usize,
    branch: bool,
    params: &[u32],
    reals: &[Real],
    parameters: &[S],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    latent: &mut [S],
    child: &mut [S],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) -> u32 {
    let mut leaf = old;
    let mut valid = true;
    if old == 0 {
        out[row + 2 * d.b] += 1;
        leaf = allocate_node(d, tree, row, branch, out[row + 2 * d.b] as usize);
        let request = Request {
            row: original_row,
            visit,
            action: slots::original(d, &*tree, &*data, parent, action),
            rollout_seed: params[crate::plan::ROLLOUT_SEED],
        };
        valid = predict::<M, S, C>(
            d,
            request,
            action,
            projections,
            row,
            parent,
            leaf,
            parameters,
            tree,
            data,
            latent,
            child,
            reward,
            value,
            prior,
        );
    }
    if valid {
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
        next_visit(d, row, params, reals, tree, &*data, out, scores, visit)
    } else {
        out[row + d.b] = 2;
        params[HEADER + row + d.b]
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn rollout<M: TypedDynamics<S>, S: StateScalar, C: Projection<S>>(
    row: usize,
    original_row: usize,
    projections: usize,
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    parameters: &[S],
    initial: &[S],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    latent: &mut [S],
    child: &mut [S],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) {
    let d = dims(params);
    begin(
        d, row, params, reals, index, weights, values, tree, data, out, scores,
    );
    let h = latent.len() / d.edges;
    let state = params[HEADER + row] as usize;
    for j in 0..h {
        latent[row * h + j] = initial[state * h + j];
    }
    let budget = params[HEADER + row + d.b];
    let mut visit = 0u32;
    while visit < budget {
        let (parent, action, old, branch) =
            descend(d, row, params, reals, &*tree, &*data, out, scores, visit);
        if old == 0 && fresh(d, row, parent, projections, visit, &*tree) {
            let base = (d.b + parent) * h;
            C::project(
                parameters,
                &latent[parent * h..parent * h + h],
                &mut child[base..base + h],
                d.a,
            );
        }
        visit = complete::<M, S, C>(
            d,
            row,
            original_row,
            projections,
            visit,
            parent,
            action,
            old,
            branch,
            params,
            reals,
            parameters,
            tree,
            data,
            out,
            scores,
            latent,
            child,
            reward,
            value,
            prior,
        );
    }
    policy::finish(d, row, &*tree, &*data, out, scores, params, reals);
}

#[cfg(feature = "cuda")]
#[cube(launch)]
pub(crate) fn evaluate<M: TypedDynamics<S>, S: StateScalar, C: Projection<S>>(
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    parameters: &[S],
    initial: &[S],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    latent: &mut [S],
    child: &mut [S],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
    parameter_count: u32,
    projections: u32,
    offset: u32,
) {
    // Empty parameters still need a physical CUDA binding. The launch metadata describes its allocated bytes, so pass the logical slice.
    let row = ABSOLUTE_POS;
    if row < params[0] as usize {
        rollout::<M, S, C>(
            row,
            offset as usize + row,
            projections as usize,
            params,
            reals,
            index,
            weights,
            values,
            &parameters[0..parameter_count as usize],
            initial,
            tree,
            data,
            out,
            scores,
            latent,
            child,
            reward,
            value,
            prior,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Table, TableColumns};

    #[test]
    fn fixed_and_recurrent_rows_agree_on_rounding_at_both_limits() {
        let d = dims(&[1, 3, 1, 2, 2, 0, 0, 1, 0, 2, 2, 0, 2]);
        let big = f64::MAX / 6. * 1.05;
        let tiny = f64::from_bits(1);
        for (a, b, expected) in [
            (big, big * 3. / 13., [0.8125, -1., 0.18749999999999997]),
            (
                tiny,
                5. * tiny,
                [0.16666666666666669, -1., 0.8333333333333334],
            ),
            (0., 0., [0.5, -1., 0.5]),
        ] {
            let weights = [a, -1., b];
            let table = Table::from_columns(TableColumns {
                player: &[0],
                chance: None,
                value: &[0.],
                legal: &[true, false, true],
                priors: &weights,
                child: &[0; 3],
                discount: &[1.; 3],
                reward: &[0.; 3],
            })
            .unwrap();
            let mut tree = [0; 18];
            let mut data = [0.; 14];
            assert!(install(
                d,
                0,
                0,
                0,
                1,
                0,
                1.,
                &mut tree,
                &mut data,
                &[0.],
                &[0.],
                &weights,
                false
            ));
            let actual = [0, 1, 2].map(|action| prob(d, &data, 1, action));
            assert_eq!(actual, expected.map(|x| x as Real));
            assert_eq!(table.priors(0).collect::<Vec<_>>(), expected);
            assert_eq!(tree[1 + 5 * d.n], 2);
        }
    }
}
