//! The small Winograd products already have contiguous filter rows.
//! Reuse each row across four tiles without repacking either operand.

pub(super) fn multiply(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) -> bool {
    if n > 16 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("avx") || !std::is_x86_feature_detected!("fma") {
            return false;
        }
        // SAFETY: Both features are available. The kernel uses checked slices.
        unsafe { dispatch(a, b, c, k, n) }
    }
    #[cfg(target_arch = "aarch64")]
    dispatch(a, b, c, k, n)
}

// Hidden layers use a 16 by 16 filter for every Winograd coordinate.
// The input gradient needs the transpose. Pack just that one square on
// the stack and keep the tiles in their original order.
pub(super) fn square<const REVERSE: bool>(a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
    debug_assert_eq!(a.len(), c.len());
    debug_assert_eq!(b.len(), 16 * 16);
    debug_assert!(a.len().is_multiple_of(16));
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("avx") || !std::is_x86_feature_detected!("fma") {
            return false;
        }
        // SAFETY: The CPU supports AVX and FMA. The products use checked slices.
        unsafe { hidden::<REVERSE>(a, b, c) }
    }
    #[cfg(target_arch = "aarch64")]
    hidden::<REVERSE>(a, b, c);
    true
}

// Match the short-dot path in gemm 0.19. The second product also rounds
// before the addition. Fusing it can move a later activation across zero.
#[cfg(target_arch = "aarch64")]
pub(super) fn stem<const N: usize>(a: &[f32], b: &[f32], c: &mut [f32]) {
    let w = b.as_chunks::<N>().0;
    let src = a.as_chunks::<2>().0;
    let dst = c.as_chunks_mut::<N>().0;
    debug_assert_eq!(w.len(), 2);
    debug_assert_eq!(src.len(), dst.len());
    for (&[x, y], out) in src.iter().zip(dst) {
        for (j, value) in out.iter_mut().enumerate() {
            *value = x * w[0][j] + y * w[1][j];
        }
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx,fma"))]
fn hidden<const REVERSE: bool>(a: &[f32], b: &[f32], c: &mut [f32]) {
    if REVERSE {
        let src = b.as_chunks::<16>().0;
        let mut weights = [[0.; 16]; 16];
        for (i, row) in weights.iter_mut().enumerate() {
            for (x, column) in row.iter_mut().zip(src) {
                *x = column[i];
            }
        }
        rows::<16, 16>(a, weights.as_flattened(), c);
    } else {
        rows::<16, 16>(a, b, c);
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx,fma"))]
fn dispatch(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) -> bool {
    match (k, n) {
        (2, 4) => rows::<2, 4>(a, b, c),
        (2, 8) => rows::<2, 8>(a, b, c),
        (2, 16) => rows::<2, 16>(a, b, c),
        (4, 4) => rows::<4, 4>(a, b, c),
        (8, 8) => rows::<8, 8>(a, b, c),
        (16, 16) => rows::<16, 16>(a, b, c),
        _ => return false,
    }
    true
}

#[inline(always)]
fn rows<const K: usize, const N: usize>(a: &[f32], b: &[f32], c: &mut [f32]) {
    let weights = b.as_chunks::<N>().0;
    let source = a.as_chunks::<K>().0;
    let target = c.as_chunks_mut::<N>().0;
    debug_assert_eq!(source.len(), target.len());
    assert_eq!(weights.len(), K);
    let (x, rest) = source.as_chunks::<4>();
    let (y, tail) = target.as_chunks_mut::<4>();
    for (inputs, outputs) in x.iter().zip(y) {
        let mut sums = [[0_f32; N]; 4];
        for (k, row) in weights.iter().enumerate() {
            for i in 0..4 {
                for j in 0..N {
                    sums[i][j] = inputs[i][k].mul_add(row[j], sums[i][j]);
                }
            }
        }
        *outputs = sums;
    }
    for (input, output) in rest.iter().zip(tail) {
        let mut sums = [0_f32; N];
        for (row, &x) in weights.iter().zip(input) {
            for j in 0..N {
                sums[j] = x.mul_add(row[j], sums[j]);
            }
        }
        *output = sums;
    }
}

#[test]
fn every_partial_group_finishes_each_dot_product() {
    for k in [2, 4, 8, 16] {
        for n in [4, 8, 16, 24] {
            let b = (0..k * n)
                .map(|i| (i as f32 * 7.3).cos())
                .collect::<Vec<_>>();
            for m in 1..=11 {
                let a = (0..m * k)
                    .map(|i| (i as f32 * 1.3).sin())
                    .collect::<Vec<_>>();
                let mut c = vec![f32::NAN; m * n];
                if multiply(&a, &b, &mut c, k, n) {
                    for (i, &value) in c.iter().enumerate() {
                        let expected = (0..k)
                            .fold(0., |acc, j| a[i / n * k + j].mul_add(b[j * n + i % n], acc));
                        assert_eq!(value, expected, "m={m}, k={k}, n={n}, i={i}");
                    }
                } else {
                    assert!(c.iter().all(|x| x.is_nan()));
                }
            }
        }
    }
}

#[test]
fn hidden_uses_the_same_dot_order_in_both_directions() {
    let b: Vec<_> = (0..256).map(|i| (0.17 * i as f32).cos()).collect();
    for m in [1, 16, 127, 256] {
        let a: Vec<_> = (0..16 * m).map(|i| (1.37 * i as f32).sin()).collect();
        let mut c = vec![f32::NAN; 16 * m];
        for reverse in [false, true] {
            let used = if reverse {
                square::<true>(&a, &b, &mut c)
            } else {
                square::<false>(&a, &b, &mut c)
            };
            if !used {
                assert!(c.iter().all(|v| v.is_nan()));
                continue;
            }
            for (i, &v) in c.iter().enumerate() {
                let j = i % 16;
                let expected = (0..16).fold(0., |s, k| {
                    a[i - j + k].mul_add(b[if reverse { 16 * j + k } else { 16 * k + j }], s)
                });
                assert_eq!(v, expected);
            }
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn training_stem_rounds_both_products_before_accumulating() {
    fn check<const N: usize>() {
        let a: Vec<_> = (0..2 * 47).map(|i| (0.731 * i as f32).sin()).collect();
        let b: Vec<_> = (0..2 * N).map(|i| (0.031 * i as f32).cos()).collect();
        let mut out = vec![f32::NAN; N * 47];
        super::multiply(&a, &b, &mut out, 47, 2, N);
        let mut differs = false;
        for (i, v) in out.into_iter().enumerate() {
            let j = i % N;
            let u = a[i / N * 2] * b[j];
            let y = a[i / N * 2 + 1];
            assert_eq!(v.to_bits(), (u + y * b[j + N]).to_bits());
            differs |= v != y.mul_add(b[j + N], u);
        }
        assert!(differs);
    }
    check::<4>();
    check::<8>();
    check::<16>();
}
