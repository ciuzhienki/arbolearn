//! Wide latent decisions. Each warp holds one tree, so columns of a
//! decision can share the same reads and reduction order on every lane.

use super::*;

#[cube]
pub(super) fn route(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    visit: u32,
    #[comptime] groups: usize,
) -> (usize, usize, usize, bool) {
    // Keep the complete root policy, including noise, cuts and ties.
    // Only this lane writes tree, score or ranking storage.
    let mut root = 0u32;
    if UNIT_POS_PLANE == 0 {
        root = first_action(d, row, params, reals, tree, data, out, scores, visit) as u32;
    }
    sync_plane();
    let mut node = row;
    let mut action = plane_broadcast(root, 0u32) as usize;
    let mut child = link(d, tree, node, action);
    let mut depth = 1usize;
    while child != 0 && depth < d.depth {
        if tree[child + 5 * d.n] == 0 {
            break;
        }
        node = child;
        action = decision(d, row, node, tree, data, &*scores, groups);
        child = link(d, tree, node, action);
        depth += 1;
    }
    (node, action, child, depth < d.depth)
}

#[cube]
fn decision(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    scores: &[Real],
    #[comptime] groups: usize,
) -> usize {
    let lane = UNIT_POS_PLANE as usize;
    let mut priors = Array::<Real>::new(groups);
    let mut counts = Array::<u32>::new(groups);
    let mut q = Array::<Real>::new(groups);
    let mut peak = policy::lowest();
    let mut most = 0u32;
    let mut missing = 0u32;
    #[unroll]
    for k in 0..groups {
        let a = lane + 32 * k;
        priors[k] = policy::lowest();
        counts[k] = 0;
        q[k] = zero();
        if a < d.a {
            let prior = prob(d, data, node, a);
            let child = link(d, tree, node, a);
            priors[k] = prior;
            peak = peak.max(prior);
            if child != 0 {
                counts[k] = tree[child + 4 * d.n];
                most = most.max(counts[k]);
                q[k] = data[child + (1 + 2 * d.p) * d.n];
            } else if prior >= 0. {
                missing = 1;
            }
        }
    }
    let mut best = plane_max(peak);
    let complete = plane_max(missing) > 0;
    let high = plane_max(most);
    if high > 0 {
        // Keep the exact prior-weighted backup in slot order. The one
        // completed value is shared by every unvisited action.
        let mut mixed = zero();
        if complete && lane == 0 {
            mixed = backup::mixed(d, tree, data, node, 0usize, true);
        }
        let unseen = plane_broadcast(mixed, 0u32);
        let mut lo = -policy::lowest();
        let mut hi = policy::lowest();
        let mut top = policy::lowest();
        #[unroll]
        for k in 0..groups {
            if counts[k] == 0 {
                q[k] = unseen;
            }
            if priors[k] >= 0. {
                lo = lo.min(q[k]);
                hi = hi.max(q[k]);
            }
            if priors[k] > 0. {
                top = top.max(q[k]);
            }
        }
        let (units, scale) = policy::transform(d, row, scores, plane_min(lo), plane_max(hi), high);
        let origin = plane_max(top) * units;
        let mut mass = zero();
        let mut tail = 0.0_f64;
        #[unroll]
        for k in 0..groups {
            let mut weight = zero();
            if priors[k] > 0. {
                weight = policy::tilt::weight(priors[k], (q[k] * units - origin) * scale);
            }
            q[k] = weight;
            // A tree reduction can reverse near ties. Broadcast each
            // rounded weight in ascending slot order before dividing.
            let width = (d.a - 32 * k).min(32);
            for j in 0..width {
                let entry = plane_shuffle(weight, j as u32);
                // The broadcast gives every lane the same sign, so the second shuffle is uniform.
                if policy::tilt::mixed(entry) {
                    tail += policy::tilt::restore(plane_shuffle(priors[k], j as u32), entry);
                } else {
                    mass += entry;
                }
            }
        }
        let parent = count_as_real(tree[node + 4 * d.n]);
        let mut score = policy::lowest();
        #[unroll]
        for k in 0..groups {
            let probability = policy::tilt::probability(priors[k], q[k], mass, tail);
            q[k] = policy::deficit(probability, parent, count_as_real(counts[k]));
            if priors[k] >= 0. {
                score = score.max(q[k]);
            }
        }
        let winner = plane_max(score);
        #[unroll]
        for k in 0..groups {
            if q[k] != winner {
                priors[k] = policy::lowest();
            }
        }
        peak = policy::lowest();
        #[unroll]
        for k in 0..groups {
            peak = peak.max(priors[k]);
        }
        best = plane_max(peak);
    }
    // First visit or tied deficit. Prefer larger prior, then smaller slot.
    let mut selected = d.a as u32;
    #[unroll]
    for k in 0..groups {
        if priors[k] == best {
            selected = selected.min((lane + 32 * k) as u32);
        }
    }
    plane_min(selected) as usize
}
