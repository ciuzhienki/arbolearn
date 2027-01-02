//! Visit independent CPU trees together so that several parents can read each matrix tile in one pass.

use super::*;
use crate::plan::CPU_ROWS;

pub(crate) fn grouped(
    group: crate::plan::Group<'_>,
    projections: usize,
    params: &[u32],
    reals: &[Real],
    index: &[u32],
    weights: &[Real],
    values: &[Real],
    parameters: &[f64],
    initial: &[f64],
    tree: &mut [u32],
    data: &mut [Real],
    out: &mut [u32],
    scores: &mut [Real],
    latent: &mut [f64],
    child: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) {
    let d = dims(params);
    let h = latent.len() / d.edges;
    let mut visits = [0_u32; CPU_ROWS];
    let visits = &mut visits[..d.b];
    for row in 0..d.b {
        begin(
            d, row, params, reals, index, weights, values, tree, data, out, scores,
        );
        let start = params[HEADER + row] as usize * h;
        latent[row * h..(row + 1) * h].copy_from_slice(&initial[start..start + h]);
    }
    // Each tree reaches its next matrix operation at its own visit number.
    // Consume cached expansions, terminal paths and cutoffs immediately.
    // Only a new projection makes a row wait for the other trees. Once
    // resumed, finish that exact descent before choosing another action.
    let mut paths = [None; CPU_ROWS];
    let mut nodes = [0; CPU_ROWS];
    loop {
        let mut pending = 0;
        for (row, visit) in visits.iter_mut().enumerate() {
            while *visit < params[HEADER + row + d.b] {
                let (parent, action, old, branch) = if let Some(path) = paths[row].take() {
                    path
                } else {
                    let path = descend(d, row, params, reals, tree, data, out, scores, *visit);
                    if path.2 == 0 && fresh(d, row, path.0, projections, *visit, tree) {
                        nodes[pending] = path.0;
                        pending += 1;
                        paths[row] = Some(path);
                        break;
                    }
                    path
                };
                *visit = complete::<network::Latent, f64, network::Latent>(
                    d,
                    row,
                    group.original(row),
                    projections,
                    *visit,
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
        }
        if pending == 0 {
            break;
        }
        network::project_rows(
            parameters,
            latent,
            &mut child[d.b * h..],
            h,
            d.a,
            &nodes[..pending],
        );
    }
    for row in 0..d.b {
        policy::finish(d, row, tree, data, out, scores, params, reals);
    }
}
