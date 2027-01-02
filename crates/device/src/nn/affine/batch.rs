//! Share one transition matrix among rows choosing the same action.
//! Accumulate in the same input order as the scalar and warp models.

use super::{Affine, column, decision, matrix_rows};
use crate::{HostBatch, HostDynamics};

// Measured on AArch64. Use the real block length on each worker,
// including the last partial block, rather than the total root count.
pub(super) fn minimum(width: usize, actions: usize) -> Option<usize> {
    match (width, actions) {
        (192.., 1..=16) => Some(8),
        (64.., 1..=16) => Some(16),
        _ => None,
    }
}

// The batch can contain untouched padding, masked actions and finished
// roots. Group by the original action after the tree has decoded its slots.
impl HostDynamics<f64> for Affine {
    fn predict_batch(weights: &[f64], mut batch: HostBatch<'_, f64>) {
        let d = batch.width();
        let a = batch.actions();
        let matrices = matrix_rows(weights.len(), d, d, a, 0, batch.players());
        if matrices == 0 {
            // Leave each active reply invalid, as in Affine::step.
            return;
        }
        let n = d + 1;
        let head = a + matrices * n;
        for start in (0..batch.rows()).step_by(32) {
            let mut open = 0u32;
            for i in 0..(batch.rows() - start).min(32) {
                if let Some(req) = batch.request(start + i) {
                    if weights[req.action] == 0. {
                        batch.predict_row::<Self>(weights, start + i);
                    } else {
                        open |= 1 << i;
                    }
                }
            }
            while open != 0 {
                let first = start + open.trailing_zeros() as usize;
                let action = batch.selected[first] as usize;
                let mut todo = open;
                let mut rows = [0usize; 4];
                let mut count = 0;
                while todo != 0 && count < rows.len() {
                    let i = todo.trailing_zeros() as usize;
                    todo &= todo - 1;
                    if batch.selected[start + i] as usize == action {
                        rows[count] = start + i;
                        count += 1;
                        open &= !(1 << i);
                    }
                }
                let base = a + action * n * n;
                match count {
                    4 => project(&mut batch, weights, base, rows),
                    3 => project(&mut batch, weights, base, [rows[0], rows[1], rows[2]]),
                    2 => project(&mut batch, weights, base, [rows[0], rows[1]]),
                    _ => {
                        batch.predict_row::<Self>(weights, first);
                        continue;
                    }
                }
                for &r in &rows[..count] {
                    let x = &batch.children[r * d..(r + 1) * d];
                    let v = &mut batch.values[r..r + 1];
                    let priors = &mut batch.priors[r * a..(r + 1) * a];
                    if decision(weights, head, x, v, priors) {
                        batch.next_players[r] = 0;
                        batch.discounts[r] = weights[action];
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn project<const N: usize>(
    batch: &mut HostBatch<'_, f64>,
    weights: &[f64],
    base: usize,
    rows: [usize; N],
) {
    let d = batch.width();
    let n = d + 1;
    let x = rows.map(|row| &batch.parents[row * d..(row + 1) * d]);
    let w = &weights[base..base + n * n];
    let (body, bias) = w.split_at(d * n);
    const TILE: usize = 8;
    let end = d - d % TILE;
    // Keep several columns in registers on a cache-resident matrix.
    // Output strips spanning hundreds of pages are expensive. Stream
    // consecutive matrix rows for a large state instead.
    if d >= 192 {
        stream(body, &mut *batch.children, rows, x, bias);
        for r in 0..N {
            batch.rewards[rows[r]] = column(w, 0, x[r], n, d);
        }
        return;
    }
    for j in (0..end).step_by(TILE) {
        let mut acc = [[0.; TILE]; N];
        for (i, coeff) in body.chunks_exact(n).enumerate() {
            let slab = &coeff[j..j + TILE];
            for r in 0..N {
                let scale = x[r][i];
                for k in 0..TILE {
                    acc[r][k] += scale * slab[k];
                }
            }
        }
        for r in 0..N {
            let pos = rows[r] * d + j;
            let y = &mut batch.children[pos..pos + TILE];
            for k in 0..TILE {
                y[k] = acc[r][k] + bias[j + k];
            }
        }
    }
    for r in 0..N {
        for j in end..d {
            batch.children[rows[r] * d + j] = column(w, 0, x[r], n, j);
        }
        batch.rewards[rows[r]] = column(w, 0, x[r], n, d);
    }
}

#[inline(always)]
fn stream<const N: usize>(
    body: &[f64],
    out: &mut [f64],
    rows: [usize; N],
    x: [&[f64]; N],
    bias: &[f64],
) {
    let n = bias.len();
    let d = n - 1;
    let mut groups = body.chunks_exact(4 * n);
    for (q, group) in groups.by_ref().enumerate() {
        let i = q * 4;
        let (wa, rest) = group.split_at(n);
        let (wb, rest) = rest.split_at(n);
        let (wc, wd) = rest.split_at(n);
        for r in 0..N {
            // Four rows of weights fit in L1 while updating all N states.
            let [a, b, c, e] = [x[r][i], x[r][i + 1], x[r][i + 2], x[r][i + 3]];
            let y = &mut out[rows[r] * d..(rows[r] + 1) * d];
            for j in 0..d {
                y[j] = (((y[j] + a * wa[j]) + b * wb[j]) + c * wc[j]) + e * wd[j];
            }
        }
    }
    for r in 0..N {
        let y = &mut out[rows[r] * d..(rows[r] + 1) * d];
        for (v, coeff) in x[r][d - d % 4..]
            .iter()
            .zip(groups.remainder().chunks_exact(n))
        {
            for j in 0..d {
                y[j] += v * coeff[j];
            }
        }
        for j in 0..d {
            y[j] += bias[j];
        }
    }
}

#[test]
fn batch_minimum_is_per_worker_and_bounded_by_action_diversity() {
    assert_eq!(minimum(32, 1), None);
    assert_eq!(minimum(64, 16), Some(16));
    assert_eq!(minimum(128, 4), Some(16));
    assert_eq!(minimum(192, 2), Some(8));
    assert_eq!(minimum(512, 4), Some(8));
    assert_eq!(minimum(512, 17), None);
}
