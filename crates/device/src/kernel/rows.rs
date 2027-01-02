//! Spread independent tree traversals across the device with one kernel shape.
//! Use only for kernels where each thread owns a row and needs no warp collectives.

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

pub(crate) const WIDTH: u32 = 32;

// Aim for two warps per multiprocessor before filling more lanes. Independent
// trees often follow different branches. Without a multiprocessor count use the fewest blocks.
pub(crate) fn blocks(rows: usize, multiprocessors: Option<u32>) -> usize {
    let groups = multiprocessors.unwrap_or_default() as usize;
    let span = if groups == 0 {
        WIDTH as usize
    } else {
        rows.div_ceil(groups.saturating_mul(2))
            .clamp(1, WIDTH as usize)
    };
    rows.div_ceil(span)
}

#[cfg(feature = "cuda")]
#[cube]
pub(crate) fn row(rows: usize) -> usize {
    index(rows, CUBE_COUNT, CUBE_POS, UNIT_POS as usize)
}

// For n > 0 and g = ceil(n / span), width = ceil(n / g) fits in a warp.
// Each block owns a contiguous chunk. Lanes beyond its width return n.
// The row < n guard rejects those lanes and any overhang in the final block.
// The validated output dimensions leave headroom for up to 31 extra indices.
#[cfg_attr(feature = "cuda", cube)]
fn index(rows: usize, blocks: usize, block: usize, lane: usize) -> usize {
    let width = (rows - 1) / blocks + 1;
    let mut row = rows;
    if lane < width {
        row = block * width + lane;
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_every_row_once_with_one_warp_per_block() {
        for sm in [None, Some(0), Some(1), Some(30), Some(132), Some(u32::MAX)] {
            for n in (1..=257).chain([479, 480, 481, 1919, 1920, 1921, 4096, 10001]) {
                let grid = blocks(n, sm);
                assert!((n.div_ceil(WIDTH as usize)..=n).contains(&grid));
                let actual = (0..grid).flat_map(|block| {
                    (0..WIDTH as usize)
                        .map(move |lane| index(n, grid, block, lane))
                        .filter(move |&row| row < n)
                });
                assert!(actual.eq(0..n), "rows {n}, multiprocessors {sm:?}");
            }
        }
    }

    #[test]
    fn spread_small_batches_and_pack_large_ones() {
        assert_eq!(blocks(0, Some(30)), 0);
        assert_eq!(blocks(60, Some(30)), 60);
        assert_eq!(blocks(61, Some(30)), 31);
        assert_eq!(blocks(60, None), 2);
        assert_eq!(blocks(60, Some(0)), 2);
        assert_eq!(blocks(4097, Some(30)), 129);
    }
}
