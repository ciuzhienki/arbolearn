//! Transposes of the three Winograd transforms in the forward pass. Partial output tiles start with a zero derivative outside the board. Overlapping input patches add their derivatives.

use super::super::Lane;

#[inline(always)]
fn expand<const C: usize>([a, b]: [Lane<C>; 2]) -> [Lane<C>; 4] {
    let mut t = [[0.; C]; 4];
    for j in 0..C {
        t[0][j] = a[j];
        t[1][j] = a[j] + b[j];
        t[2][j] = a[j] - b[j];
        t[3][j] = -b[j];
    }
    t
}

#[inline(always)]
pub(super) fn output<const C: usize>(
    grad: &[f32],
    target: &mut [f32],
    [rows, cols, _]: [usize; 3],
    scale: f32,
    groups: usize,
) {
    let source = grad.as_chunks::<C>().0;
    let out = target.as_chunks_mut::<C>().0;
    let stride = out.len() / 16;
    let mut tile = 0;
    for grid in source.chunks_exact(rows * cols * groups) {
        for top in (0..rows).step_by(2) {
            for left in (0..cols).step_by(2) {
                for g in 0..groups {
                    let mut block = [[[0.; C]; 4]; 2];
                    for (i, line) in block.iter_mut().take(rows - top).enumerate() {
                        let mut values = [[0.; C]; 2];
                        for (j, v) in values.iter_mut().take(cols - left).enumerate() {
                            let src = grid[((top + i) * cols + left + j) * groups + g];
                            for c in 0..C {
                                v[c] = src[c] * scale;
                            }
                        }
                        *line = expand(values);
                    }
                    for j in 0..4 {
                        let col = expand([block[0][j], block[1][j]]);
                        for i in 0..4 {
                            out[(i * 4 + j) * stride + tile * groups + g] = col[i];
                        }
                    }
                }
                tile += 1;
            }
        }
    }
}

#[inline(always)]
fn scatter<const C: usize>([a, b, c, d]: [Lane<C>; 4]) -> [Lane<C>; 4] {
    let mut t = [[0.; C]; 4];
    for j in 0..C {
        t[0][j] = a[j];
        t[1][j] = b[j] - c[j] + d[j];
        t[2][j] = b[j] + c[j] - a[j];
        t[3][j] = -d[j];
    }
    t
}

pub(super) fn input<const C: usize>(
    grad: &[f32],
    target: &mut [f32],
    [rows, cols, _]: [usize; 3],
    groups: usize,
) {
    let source = grad.as_chunks::<C>().0;
    let out = target.as_chunks_mut::<C>().0;
    let stride = source.len() / 16;
    let mut tile = 0;
    for grid in out.chunks_exact_mut(rows * cols * groups) {
        for top in (0..rows).step_by(2) {
            for left in (0..cols).step_by(2) {
                for g in 0..groups {
                    let get = |k: usize| source[k * stride + tile * groups + g];
                    let columns: [[Lane<C>; 4]; 4] = std::array::from_fn(|j| {
                        scatter([get(j), get(4 + j), get(8 + j), get(12 + j)])
                    });
                    for i in 0..4 {
                        let r = (top + i).wrapping_sub(1);
                        if r >= rows {
                            continue;
                        }
                        let row =
                            scatter([columns[0][i], columns[1][i], columns[2][i], columns[3][i]]);
                        for (j, v) in row.iter().enumerate() {
                            let col = (left + j).wrapping_sub(1);
                            if col < cols {
                                let pixel = &mut grid[(r * cols + col) * groups + g];
                                for c in 0..C {
                                    pixel[c] += v[c];
                                }
                            }
                        }
                    }
                }
                tile += 1;
            }
        }
    }
}

#[inline(always)]
fn contract([a, b, c, d]: [f32; 4]) -> [f32; 3] {
    let s = 0.5 * (b + c);
    [a + s, 0.5 * (b - c), d + s]
}

pub(super) fn filter(grad: &[f32], input: usize, output: usize, target: &mut [f32]) {
    let stride = input * output;
    for (i, row) in target.as_chunks_mut::<9>().0.iter_mut().enumerate() {
        let get = |j| grad[j * stride + (i % input) * output + i / input];
        let cols: [[f32; 3]; 4] =
            std::array::from_fn(|j| contract([get(j), get(4 + j), get(8 + j), get(12 + j)]));
        for (j, r) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            r.copy_from_slice(&contract([cols[0][j], cols[1][j], cols[2][j], cols[3][j]]));
        }
    }
}
