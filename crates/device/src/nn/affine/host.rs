//! Host row-major projections. The last input is the implicit constant.
//! Keep the reward or value in a register, separate from the output slice.

#[inline]
pub(super) fn project(weights: &[f64], base: usize, x: &[f64], out: &mut [f64]) -> f64 {
    let w = &weights[base..];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        // SAFETY: Runtime dispatch only changes the available vector width.
        return unsafe { avx(w, x, out) };
    }
    ordered(w, x, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn avx(w: &[f64], x: &[f64], out: &mut [f64]) -> f64 {
    ordered(w, x, out)
}

#[inline(always)]
fn ordered(w: &[f64], x: &[f64], out: &mut [f64]) -> f64 {
    match out.len() {
        1 => narrow::<1>(w, x, out),
        2 => narrow::<2>(w, x, out),
        3 => narrow::<3>(w, x, out),
        4 => narrow::<4>(w, x, out),
        5 => narrow::<5>(w, x, out),
        6 => narrow::<6>(w, x, out),
        7 => narrow::<7>(w, x, out),
        8 => narrow::<8>(w, x, out),
        _ => rows(w, x, out),
    }
}

// A small action head fits in registers across the whole accumulation.
#[inline(always)]
fn narrow<const A: usize>(w: &[f64], x: &[f64], out: &mut [f64]) -> f64 {
    let (matrix, bias) = w.split_at(x.len() * (A + 1));
    let mut sums = [0.; A];
    let mut tail = 0.;
    for (row, &v) in matrix.chunks_exact(A + 1).zip(x) {
        for j in 0..A {
            sums[j] += v * row[j];
        }
        tail += v * row[A];
    }
    for j in 0..A {
        sums[j] += bias[j];
    }
    out.copy_from_slice(&sums);
    tail + bias[A]
}

// Reuse each loaded accumulator for four inputs. The order in each
// column, including the final bias, is identical to the scalar loop.
#[inline(always)]
fn rows(w: &[f64], x: &[f64], out: &mut [f64]) -> f64 {
    let n = out.len();
    let stride = n + 1;
    let (matrix, bias) = w.split_at(x.len() * stride);
    let (blocks, rest) = x.as_chunks::<4>();
    let mut groups = matrix.chunks_exact(4 * stride);
    let mut tail = 0.;
    out.fill(0.);
    for (&[a, b, c, d], group) in blocks.iter().zip(&mut groups) {
        let (wa, next) = group.split_at(stride);
        let (wb, next) = next.split_at(stride);
        let (wc, wd) = next.split_at(stride);
        for j in 0..n {
            out[j] = (((out[j] + a * wa[j]) + b * wb[j]) + c * wc[j]) + d * wd[j];
        }
        tail = (((tail + a * wa[n]) + b * wb[n]) + c * wc[n]) + d * wd[n];
    }
    for (&v, row) in rest.iter().zip(groups.remainder().chunks_exact(stride)) {
        for j in 0..n {
            out[j] += v * row[j];
        }
        tail += v * row[n];
    }
    for (y, b) in out.iter_mut().zip(bias) {
        *y += b;
    }
    tail + bias[n]
}

#[test]
fn every_projection_preserves_the_scalar_addition_order() {
    for inputs in 1..=19 {
        for outputs in [1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 31, 32, 33, 64, 129] {
            let stride = outputs + 1;
            let base = 5;
            let coefficients = |n| {
                (0..n)
                    .map(|i| f64::from((i * 73 % 101) as u8) / 7. - 6.)
                    .collect::<Vec<_>>()
            };
            let x = coefficients(inputs);
            let w = coefficients(base + stride * (inputs + 1));
            let mut y = vec![f64::NAN; outputs];
            let tail = project(&w, base, &x, &mut y);
            for (j, v) in y.into_iter().chain([tail]).enumerate() {
                let expected = super::column(&w, base, &x, stride, j);
                assert_eq!(
                    v.to_bits(),
                    expected.to_bits(),
                    "{inputs} × {outputs}, output {j}"
                );
            }
        }
    }
}
