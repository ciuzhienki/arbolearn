//! Wide recurrent models on CUDA. One warp owns a tree. Lane zero updates the tree. The other lanes compute independent outputs of the dense layers.
//! Built-in networks and user dynamics share tree selection, validation, and backup.
use super::*;
use crate::kernel::warp::Step;

#[path = "warp/track.rs"]
mod track;

#[cube(launch)]
pub(crate) fn evaluate<M: Step<S>, S: StateScalar>(
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    priors: &[Real],
    values: &[Real],
    weights: &[S],
    initial: &[S],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    latent: &mut [S],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
    projections: &mut [S],
    slots: u32,
    width: u32,
    parameter_count: u32,
    offset: u32,
    #[comptime] groups: usize,
) {
    let d = dims(params);
    // CUDA maps `sync_plane` to `__syncwarp`. All lanes share the same row, expansion, and visit count. No barrier may depend on a different tree.
    let row = ABSOLUTE_POS / 32;
    if row < d.b {
        let leader = UNIT_POS_PLANE == 0;
        if leader {
            begin(
                d, row, params, reals, index, priors, values, tree, data, out, scores,
            );
        }
        let h = width as usize;
        let state = params[HEADER + row] as usize;
        let mut j = UNIT_POS_PLANE as usize;
        while j < h {
            latent[row * h + j] = initial[state * h + j];
            j += 32;
        }
        sync_plane();
        let budget = params[HEADER + row + d.b];
        let mut visit = 0u32;
        while visit < budget {
            let mut parent = 0u32;
            let mut action = 0u32;
            let mut leaf = 0u32;
            let mut fresh = 0u32;
            let (node, slot, old, branch) = if comptime![groups != 0] {
                track::route(
                    d, row, params, reals, &*tree, &*data, out, scores, visit, groups,
                )
            } else if leader {
                descend(d, row, params, reals, &*tree, &*data, out, scores, visit)
            } else {
                (0usize, 0usize, 0usize, false)
            };
            if leader {
                if old == 0 {
                    out[row + 2 * d.b] += 1;
                    parent = node as u32;
                    action = slot as u32;
                    leaf = allocate_node(d, tree, row, branch, out[row + 2 * d.b] as usize) as u32;
                    fresh = 1;
                    if node < slots as usize
                        && ((node == row && visit > 0) || (node != row && tree[node + 4 * d.n] > 1))
                    {
                        fresh = 2;
                    }
                } else {
                    leaf = old as u32;
                }
            }
            let expansion = plane_broadcast(fresh, 0u32);
            let add = expansion > 0;
            let child = plane_broadcast(leaf, 0u32) as usize;
            if add {
                let node = plane_broadcast(parent, 0u32) as usize;
                let slot = plane_broadcast(action, 0u32) as usize;
                let request = Request {
                    row: offset as usize + row,
                    visit,
                    action: slots::original(d, &*tree, &*data, node, slot),
                    rollout_seed: params[crate::plan::ROLLOUT_SEED],
                };
                let (actor, disc, valid, pruned) = M::expand(
                    d,
                    request,
                    row,
                    node,
                    child,
                    &weights[0..parameter_count as usize],
                    latent,
                    projections,
                    reward,
                    value,
                    prior,
                    node < slots as usize,
                    expansion == 2,
                );
                if leader {
                    let installed = install(
                        d, slot, row, node, child, actor, disc, tree, data, &*reward, &*value,
                        &*prior, pruned,
                    );
                    if !valid || !installed {
                        out[row + d.b] = 2;
                    }
                }
            }
            if leader {
                if out[row + d.b] == 2 {
                    visit = budget;
                } else {
                    backup::backup(d, row, params, reals, tree, data, out, scores, child, add);
                    visit = next_visit(d, row, params, reals, tree, &*data, out, scores, visit);
                }
            }
            visit = plane_broadcast(visit, 0u32);
        }
        if leader {
            policy::finish(d, row, &*tree, &*data, out, scores, params, reals);
        }
    }
}
