//! Read one hidden coordinate per row for all logits and the value. Preserve each dot product's order.

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

#[inline(always)]
fn small<const A: usize>(w: &[f64], child: &[f64], logits: &mut [f64]) -> f64 {
    let width = 3 * A + 1;
    let (matrix, bias) = w.split_at(child.len() * width);
    let mut scores = [0.; A];
    scores.copy_from_slice(&bias[..A]);
    let mut v = bias[A];
    for (row, &x) in matrix.chunks_exact(width).zip(child) {
        for i in 0..A {
            scores[i] += x * row[i];
        }
        v += x * row[A];
    }
    logits.copy_from_slice(&scores);
    v
}

pub(super) fn compute(w: &[f64], head: usize, child: &[f64], logits: &mut [f64]) -> f64 {
    let w = &w[head..];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        // SAFETY: This processor supports AVX. Both paths use the same
        // slices and keep every reduction in input order.
        return unsafe { avx(w, child, logits) };
    }
    ordered(w, child, logits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn avx(w: &[f64], child: &[f64], logits: &mut [f64]) -> f64 {
    ordered(w, child, logits)
}

#[inline(always)]
fn ordered(w: &[f64], child: &[f64], logits: &mut [f64]) -> f64 {
    let a = logits.len();
    // Small discrete policies fit in registers. Larger policies accumulate in the output slice.
    match a {
        1 => small::<1>(w, child, logits),
        2 => small::<2>(w, child, logits),
        3 => small::<3>(w, child, logits),
        4 => small::<4>(w, child, logits),
        5 => small::<5>(w, child, logits),
        6 => small::<6>(w, child, logits),
        7 => small::<7>(w, child, logits),
        8 => small::<8>(w, child, logits),
        _ => {
            let width = 3 * a + 1;
            let (matrix, bias) = w.split_at(child.len() * width);
            logits.copy_from_slice(&bias[..a]);
            let mut v = bias[a];
            for (row, &x) in matrix.chunks_exact(width).zip(child) {
                for (score, &weight) in logits.iter_mut().zip(row) {
                    *score += x * weight;
                }
                v += x * row[a];
            }
            v
        }
    }
}

// A CUDA thread can accumulate a single column in a register without updating global memory on every coordinate.
#[cfg(feature = "cuda")]
pub(super) use columns::expand;

#[cfg(any(test, feature = "cuda"))]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn columns(w: &[f64], head: usize, child: &[f64], logits: &mut [f64]) -> f64 {
    let a = logits.len();
    let width = 3 * a + 1;
    let bias = head + child.len() * width;
    let mut v = w[bias + a];
    for j in 0..child.len() {
        v += child[j] * w[head + j * width + a];
    }
    for i in 0..a {
        let mut x = w[bias + i];
        for j in 0..child.len() {
            x += child[j] * w[head + j * width + i];
        }
        logits[i] = x;
    }
    v
}

#[test]
fn changing_the_loop_order_keeps_every_policy_and_value_coordinate() {
    for h in [1, 7, 16, 129, 512] {
        let child = (0..h).map(|j| (j as f64 * 2.1).cos()).collect::<Vec<_>>();
        for a in (1..=12).chain([17, 65]) {
            let head = 7;
            let w = (0..head + (h + 1) * (3 * a + 1))
                .map(|i| (i as f64 * 0.731).sin())
                .collect::<Vec<_>>();
            let mut expected = vec![f64::NAN; a];
            let mut actual = expected.clone();
            let v = columns(&w, head, &child, &mut expected);
            assert_eq!(v, ordered(&w[head..], &child, &mut actual));
            assert_eq!(actual, expected);
            actual.fill(f64::NAN);
            assert_eq!(v, compute(&w, head, &child, &mut actual));
            assert_eq!(actual, expected);
        }
    }
}
