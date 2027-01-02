//! Evaluate the hidden activation in independent lanes on the host.
//! The CUDA expansion continues to call the device tanh instruction.

#![allow(clippy::indexing_slicing)]

const LANES: usize = 8;

// The [15/15] Padé approximant to exp(2x) is P(x) / P(-x).
// Taking (exp(2x) - 1) / (exp(2x) + 1) cancels the even and odd
// parts respectively, without subtracting two nearby numbers.
// P_k = (30-k)! / (2^(15-k) (15-k)! k!). All fit in 53 bits.
const COEFFICIENT: [f64; 16] = {
    let mut c = [1.; 16];
    let mut k = 15;
    let mut a = 1_u64;
    while k > 0 {
        a = a * (31 - k) * k / (2 * (16 - k));
        c[k as usize - 1] = a as f64;
        k -= 1;
    }
    c
};

#[inline(always)]
fn block(input: [f64; LANES]) -> [f64; LANES] {
    let mut even = [COEFFICIENT[14]; LANES];
    let mut odd = [COEFFICIENT[15]; LANES];
    let squares = input.map(|x| x * x);
    for i in (0..7).rev() {
        for j in 0..LANES {
            even[j] = even[j].mul_add(squares[j], COEFFICIENT[2 * i]);
            odd[j] = odd[j].mul_add(squares[j], COEFFICIENT[2 * i + 1]);
        }
    }
    std::array::from_fn(|j| input[j] * odd[j] / even[j])
}

#[inline(always)]
fn add(out: &mut [f64], action: &[f64]) {
    let (rows, tail) = out.as_chunks_mut::<LANES>();
    let (biases, rest) = action.as_chunks::<LANES>();
    for (row, bias) in rows.iter_mut().zip(biases) {
        let input = std::array::from_fn(|i| row[i] + bias[i]);
        let mut small = true;
        for x in input {
            small &= x.abs() <= 4.;
        }
        *row = if small {
            block(input)
        } else {
            input.map(f64::tanh)
        };
    }
    for (v, &b) in tail.iter_mut().zip(rest) {
        *v = (*v + b).tanh();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn fused(out: &mut [f64], action: &[f64]) {
    add(out, action);
}

pub(super) fn apply(weights: &[f64], child: &mut [f64], k: usize) {
    let h = child.len();
    let start = 1 + (h + k) * h;
    let action = &weights[start..start + h];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx") {
        // SAFETY: The runtime checks guard both target features. Slice
        // lengths are checked by the same code in either implementation.
        return unsafe { fused(child, action) };
    }
    #[cfg(target_arch = "aarch64")]
    add(child, action);
    #[cfg(not(target_arch = "aarch64"))]
    super::apply_action(weights, child, k);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_equidistant_and_boundary_values_with_the_scalar_function() {
        for i in -8192..8192 {
            let xs = std::array::from_fn(|j| (i * 8 + j as i32) as f64 / 16384.);
            let actual = block(xs);
            for (a, b) in actual.into_iter().zip(xs.map(f64::tanh)) {
                assert!(a.to_bits().abs_diff(b.to_bits()) <= 8, "{a} vs {b}");
                assert!((a - b).abs() < 9e-16);
            }
        }
        let min = f64::from_bits(1);
        let inputs = [-0., 0., min, -min, f64::MIN_POSITIVE, -0.1, -4., 4.];
        for (a, b) in block(inputs).into_iter().zip(inputs.map(f64::tanh)) {
            assert!(a.to_bits().abs_diff(b.to_bits()) <= 4);
        }
        let mut large = [f64::NEG_INFINITY, -5., 8., f64::MAX, 20., 4., 0., 0.1, 0.2];
        let expected = large.map(f64::tanh);
        add(&mut large, &[0.; 9]);
        assert_eq!(large, expected);
    }
}
