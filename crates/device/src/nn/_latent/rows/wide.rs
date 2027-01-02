//! Project up to eight independent parents per matrix load. Use the
//! same rounding as the corresponding single-parent loop.

use super::TILE;
use std::arch::x86_64::{
    __m512d, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
    _mm512_storeu_pd,
};

const _: () = assert!(TILE == 16);

#[inline]
#[target_feature(enable = "avx512f")]
fn load(row: &[f64; TILE]) -> [__m512d; 2] {
    // SAFETY: Each half of the row contains eight readable doubles.
    // The unaligned loads accept arbitrary slice alignment.
    unsafe {
        [
            _mm512_loadu_pd(row.as_ptr()),
            _mm512_loadu_pd(row.as_ptr().add(8)),
        ]
    }
}

#[target_feature(enable = "avx512f")]
fn multiply<const N: usize>(
    w: &[f64],
    source: &[f64],
    cache: &mut [f64],
    h: usize,
    a: usize,
    nodes: &[usize; N],
) {
    let inputs = nodes.map(|n| &source[n * h..(n + 1) * h]);
    let bias = 1 + (h + a) * h;
    let tiles = w[1..1 + h * h].chunks_exact(h * TILE);
    let offsets = w[bias..bias + h].as_chunks::<TILE>().0;
    for (i, (tile, initial)) in tiles.zip(offsets).enumerate() {
        let mut sums = [load(initial); N];
        for (j, row) in tile.as_chunks::<TILE>().0.iter().enumerate() {
            let [lo, hi] = load(row);
            for (sum, input) in sums.iter_mut().zip(&inputs) {
                let x = _mm512_set1_pd(input[j]);
                if cfg!(feature = "fused-projections") {
                    sum[0] = _mm512_fmadd_pd(x, lo, sum[0]);
                    sum[1] = _mm512_fmadd_pd(x, hi, sum[1]);
                } else {
                    sum[0] = _mm512_add_pd(sum[0], _mm512_mul_pd(x, lo));
                    sum[1] = _mm512_add_pd(sum[1], _mm512_mul_pd(x, hi));
                }
            }
        }
        for (&n, [lo, hi]) in nodes.iter().zip(sums) {
            let start = n * h + i * TILE;
            let dst = &mut cache[start..start + TILE];
            // SAFETY: The bounds-checked slice reserves both halves.
            unsafe {
                _mm512_storeu_pd(dst.as_mut_ptr(), lo);
                _mm512_storeu_pd(dst.as_mut_ptr().add(8), hi);
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) fn project(
    w: &[f64],
    source: &[f64],
    cache: &mut [f64],
    h: usize,
    a: usize,
    nodes: &[usize],
) {
    // A visit may end at a terminal, or reuse the projection of a sibling.
    // Specialize the remaining short batch so sums stay in registers.
    let (groups, rest) = nodes.as_chunks::<8>();
    for group in groups {
        multiply(w, source, cache, h, a, group);
    }
    macro_rules! tail {
        ($($n:literal),*) => {$(
            if let Ok(group) = <&[usize; $n]>::try_from(rest) {
                return multiply(w, source, cache, h, a, group);
            }
        )*};
    }
    tail!(7, 6, 5, 4, 3, 2, 1);
}
