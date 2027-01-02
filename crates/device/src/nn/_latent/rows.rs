//! Read each tile once for a group of hidden vectors. Preserve the addition order of the single-vector kernel.

use super::{TILE, product, project};

#[cfg(target_arch = "x86_64")]
mod wide;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn avx(w: &[f64], source: &[f64], cache: &mut [f64], h: usize, a: usize, nodes: &[usize]) {
    grouped(w, source, cache, h, a, nodes)
}

#[cfg(all(target_arch = "x86_64", feature = "fused-projections"))]
#[target_feature(enable = "avx,fma")]
fn fma(w: &[f64], source: &[f64], cache: &mut [f64], h: usize, a: usize, nodes: &[usize]) {
    grouped(w, source, cache, h, a, nodes)
}

#[inline]
fn dispatch(w: &[f64], source: &[f64], cache: &mut [f64], h: usize, a: usize, nodes: &[usize]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        #[cfg(feature = "fused-projections")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: Both FMA and AVX are available on this processor.
            return unsafe { fma(w, source, cache, h, a, nodes) };
        }
        // SAFETY: The processor supports AVX and all memory access uses safe slices.
        return unsafe { avx(w, source, cache, h, a, nodes) };
    }
    grouped(w, source, cache, h, a, nodes);
}

// A fused triple needs 24 NEON accumulators. Plain multiply plus add
// needs extra temporaries, so use pairs in that case. Finish each
// tile for the group while its weights are hot.
#[inline(always)]
fn grouped(w: &[f64], source: &[f64], cache: &mut [f64], h: usize, a: usize, nodes: &[usize]) {
    let bias = 1 + (h + a) * h;
    let offsets = w[bias..bias + h].as_chunks::<TILE>().0;
    // Leave two pairs instead of a triple and a lone vector.
    let triples = if cfg!(all(target_arch = "aarch64", feature = "fused-projections")) {
        (nodes.len() / 3).saturating_sub(usize::from(nodes.len() % 3 == 1))
    } else {
        0
    };
    let (front, rest) = nodes.split_at(triples * 3);
    let groups = rest.as_chunks::<2>().0;
    let blocks = w[1..1 + h * h].chunks_exact(h * TILE);
    for (i, (tile, initial)) in blocks.zip(offsets).enumerate() {
        let rows = tile.as_chunks::<TILE>().0;
        for &[x, y, z] in front.as_chunks::<3>().0 {
            let left = &source[x * h..(x + 1) * h];
            let middle = &source[y * h..(y + 1) * h];
            let right = &source[z * h..(z + 1) * h];
            let [mut lo, mut mid, mut hi] = [*initial; 3];
            for (((&l, &m), &r), row) in left.iter().zip(middle).zip(right).zip(rows) {
                for j in 0..TILE {
                    lo[j] = product(l, row[j], lo[j]);
                    mid[j] = product(m, row[j], mid[j]);
                    hi[j] = product(r, row[j], hi[j]);
                }
            }
            for (node, sums) in [(x, lo), (y, mid), (z, hi)] {
                let start = node * h + i * TILE;
                cache[start..start + TILE].copy_from_slice(&sums);
            }
        }
        for &[x, y] in groups {
            let left = &source[x * h..(x + 1) * h];
            let right = &source[y * h..(y + 1) * h];
            let mut lo = *initial;
            let mut hi = *initial;
            for ((&l, &r), row) in left.iter().zip(right).zip(rows) {
                for j in 0..TILE {
                    lo[j] = product(l, row[j], lo[j]);
                    hi[j] = product(r, row[j], hi[j]);
                }
            }
            let l = x * h + i * TILE;
            let r = y * h + i * TILE;
            cache[l..l + TILE].copy_from_slice(&lo);
            cache[r..r + TILE].copy_from_slice(&hi);
        }
    }
}

// The final tile has no padding. Use its exact width for the dot
// products so no synthetic coordinate or bias is ever introduced.
#[inline(always)]
pub(super) fn short(weights: &[f64], parent: &[f64], out: &mut [f64]) {
    #[inline(always)]
    fn accumulate<const N: usize>(w: &[f64], parent: &[f64], out: &mut [f64; N]) {
        let mut sums = *out;
        for (row, &x) in w.as_chunks::<N>().0.iter().zip(parent) {
            for j in 0..N {
                sums[j] = product(x, row[j], sums[j]);
            }
        }
        *out = sums;
    }
    macro_rules! widths {
        ($($n:literal),*) => {$(
            if let Ok(dst) = <&mut [f64; $n]>::try_from(&mut *out) {
                return accumulate(weights, parent, dst);
            }
        )*};
    }
    const _: () = assert!(TILE == 16);
    widths!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

fn remainder(w: &[f64], source: &[f64], cache: &mut [f64], h: usize, a: usize, nodes: &[usize]) {
    let first = h / TILE * TILE;
    if first == h {
        return;
    }
    let bias = 1 + (h + a) * h;
    let weights = &w[1 + first * h..1 + h * h];
    for &n in nodes {
        let out = &mut cache[n * h + first..(n + 1) * h];
        out.copy_from_slice(&w[bias + first..bias + h]);
        // Go through the same CPU feature dispatch as an individual
        // projection. The tiled loop has only its short tail here.
        super::accumulate(weights, &source[n * h..(n + 1) * h], out);
    }
}

pub(crate) fn project_rows(
    w: &[f64],
    source: &[f64],
    cache: &mut [f64],
    h: usize,
    a: usize,
    mut nodes: &[usize],
) {
    #[cfg(target_arch = "x86_64")]
    if nodes.len() >= 2 && std::is_x86_feature_detected!("avx512f") {
        // SAFETY: Every entry point to the wide kernel is guarded by this
        // runtime check.
        unsafe { wide::project(w, source, cache, h, a, nodes) };
        return remainder(w, source, cache, h, a, nodes);
    }
    if nodes.len() >= 2 {
        let grouped_rows = if cfg!(all(target_arch = "aarch64", feature = "fused-projections")) {
            nodes.len()
        } else {
            nodes.len() / 2 * 2
        };
        let (group, rest) = nodes.split_at(grouped_rows);
        remainder(w, source, cache, h, a, group);
        dispatch(w, source, cache, h, a, group);
        nodes = rest;
    }
    if let &[n] = nodes {
        project(
            w,
            &source[n * h..(n + 1) * h],
            &mut cache[n * h..(n + 1) * h],
            a,
        );
    }
}

#[test]
fn partial_groups_only_write_the_requested_projections() {
    for width in [16, 17, 24, 31, 48, 97, 191, 192, 255, 512] {
        let actions = 3;
        let p: Vec<_> = (0..(width + actions + 1) * width)
            .map(|i| ((i * 19 % 503) as f32 - 253.) / 1023.)
            .collect();
        let weights = super::parameters(&p, width, 0.9);
        let indices: [usize; 17] = std::array::from_fn(|i| (i * 7) % 17);
        let source: Vec<_> = (0..width * indices.len())
            .map(|i| (i as f64 * 0.13).cos())
            .collect();
        let mut expected = vec![-42.; source.len()];
        for size in 0..=indices.len() {
            if size > 0 {
                let start = indices[size - 1] * width;
                project(
                    &weights,
                    &source[start..start + width],
                    &mut expected[start..start + width],
                    actions,
                );
            }
            let mut actual = vec![-42.; source.len()];
            project_rows(
                &weights,
                &source,
                &mut actual,
                width,
                actions,
                &indices[..size],
            );
            assert_eq!(actual, expected, "width {width}, size {size}");
        }
    }
}
