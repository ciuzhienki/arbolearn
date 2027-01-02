//! CPU projection of a single state. Keep the order of terms within
//! each neuron, including the initial bias. No heap scratch is needed.
use super::{hidden, output_row, width};

pub(in crate::nn) fn predict(
    weights: &[f64],
    inputs: &[f64],
    logits: &mut [f64],
    values: &mut [f64],
) -> bool {
    let h = width(inputs.len(), logits.len(), values.len(), weights.len());
    if h == 0 {
        return false;
    }
    let n = logits.len() + values.len();
    let (first, second) = weights.split_at(output_row(inputs.len(), h, n, 0));
    let (matrix, bias) = second.split_at(h * n);
    let valid = match n {
        2 => narrow::<2>(first, inputs, h, matrix, bias, logits, values),
        3 => narrow::<3>(first, inputs, h, matrix, bias, logits, values),
        4 => narrow::<4>(first, inputs, h, matrix, bias, logits, values),
        8 => narrow::<8>(first, inputs, h, matrix, bias, logits, values),
        _ => {
            let (policy, critic) = bias.split_at(logits.len());
            logits.copy_from_slice(policy);
            values.copy_from_slice(critic);
            emit(first, inputs, h, |k, x| {
                let (policy, critic) = matrix[k * n..(k + 1) * n].split_at(logits.len());
                for (y, &w) in logits.iter_mut().zip(policy) {
                    *y += x * w;
                }
                for (y, &w) in values.iter_mut().zip(critic) {
                    *y += x * w;
                }
            })
        }
    };
    valid && logits.iter().chain(&*values).all(|v| v.is_finite())
}

// Accumulate small policy and value heads together in registers.
#[inline(always)]
fn narrow<const N: usize>(
    first: &[f64],
    inputs: &[f64],
    h: usize,
    matrix: &[f64],
    bias: &[f64],
    logits: &mut [f64],
    values: &mut [f64],
) -> bool {
    let mut sums = [0.; N];
    sums.copy_from_slice(bias);
    let (rows, _) = matrix.as_chunks::<N>();
    let valid = emit(first, inputs, h, |k, x| {
        let row = &rows[k];
        for j in 0..N {
            sums[j] += x * row[j];
        }
    });
    let (policy, critic) = sums.split_at(logits.len());
    logits.copy_from_slice(policy);
    values.copy_from_slice(critic);
    valid
}

// Read contiguous weights for several hidden units at a time. Emit the
// activations in their original order so rounding is independent of H.
#[inline(always)]
fn emit(first: &[f64], inputs: &[f64], h: usize, mut push: impl FnMut(usize, f64)) -> bool {
    const TILE: usize = 16;
    let (matrix, bias) = first.split_at(inputs.len() * h);
    let mut valid = true;
    let (tiles, tail) = bias.as_chunks::<TILE>();
    for (i, &initial) in tiles.iter().enumerate() {
        let from = i * TILE;
        let mut sums = initial;
        for (row, &x) in matrix.chunks_exact(h).zip(inputs) {
            let w = &row[from..from + TILE];
            for j in 0..TILE {
                sums[j] += x * w[j];
            }
        }
        // Validate before clipping (negative infinity is invalid). Keep
        // the independent comparisons separate from the ordered reduction.
        valid &= sums.iter().fold(true, |ok, x| ok & x.is_finite());
        let activations = sums.map(|x| if x > 0. { x } else { 0. });
        for (j, x) in activations.into_iter().enumerate() {
            push(from + j, x);
        }
    }
    for k in h - tail.len()..h {
        let x = hidden(first, inputs, h, k);
        valid &= x.is_finite();
        push(k, x.max(0.));
    }
    valid
}

#[cfg(test)]
mod tests {
    use super::predict;
    use crate::nn::mlp::scalar;

    #[test]
    fn tiled_and_narrow_outputs_match_the_direct_projection_bit_for_bit() {
        let sequence = |count| {
            (0..count)
                .map(|i| ((i * 191 + 17) % 293) as f64 / 101. - 1.5)
                .collect::<Vec<_>>()
        };
        for i in [1, 2, 7, 32, 67] {
            let input = sequence(i);
            for h in [1, 7, 8, 9, 15, 16, 17, 31, 32, 47, 64, 127] {
                for (a, p) in [
                    (1, 1),
                    (2, 1),
                    (1, 3),
                    (2, 2),
                    (3, 1),
                    (3, 2),
                    (7, 1),
                    (8, 2),
                    (65, 1),
                ] {
                    let w = sequence((i + 1 + a + p) * h + a + p);
                    let mut logits = vec![f64::NAN; a];
                    let mut values = vec![f64::NAN; p];
                    let mut l = logits.clone();
                    let mut v = values.clone();
                    assert!(scalar(&w, &input, &mut l, &mut v));
                    assert!(predict(&w, &input, &mut logits, &mut values));
                    for (x, y) in l.iter().chain(&v).zip(logits.iter().chain(&values)) {
                        assert_eq!(x.to_bits(), y.to_bits(), "I={i} H={h} A={a} P={p}");
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_neurons_and_output_overflow_are_rejected() {
        for h in [16, 17] {
            let mut w = vec![1.; h * 4 + 2];
            w[h - 1] = f64::NEG_INFINITY;
            assert!(!predict(&w, &[1.], &mut [0.], &mut [0.]));
            w[h - 1] = 1.;
            w[2 * h] = f64::MAX;
            assert!(!predict(&w, &[1.], &mut [0.], &mut [0.]));
        }
    }
}
