//! Only the staged benchmark can override the launch or record its dimensions.

use super::{Client, CubeCount, CubeDim};
use std::cell::Cell;

thread_local! {
    static ARM: Cell<u32> = const { Cell::new(0) };
    static LAST: Cell<[u32; 5]> = const { Cell::new([0;5]) };
}

pub fn choose(arm: u32) {
    assert!(matches!(arm, 0 | 4 | 8 | 32 | 64));
    ARM.set(arm);
    LAST.set([0; 5]);
}

pub fn dimensions() -> [u32; 5] {
    LAST.get()
}

pub(crate) fn original() -> bool {
    ARM.get() == 64
}

pub(super) fn launch(c: &Client, rows: usize) -> (CubeCount, CubeDim) {
    let arm = ARM.get();
    let (grid, dim) = match arm {
        0 => super::traversal(c, rows),
        64 => (
            CubeCount::Static(rows.div_ceil(64) as u32, 1, 1),
            CubeDim::new(c, 64),
        ),
        _ => (
            CubeCount::Static(rows.div_ceil(arm as usize) as u32, 1, 1),
            CubeDim::new_1d(32),
        ),
    };
    let sm = c
        .properties()
        .hardware
        .num_streaming_multiprocessors
        .unwrap_or_default();
    let CubeCount::Static(blocks, 1, 1) = grid else {
        panic!("unexpected grid");
    };
    let width = dim.num_elems();
    assert_eq!(width, if original() { 64 } else { 32 });
    let calls = LAST.get()[0];
    let next = [calls + 1, rows as u32, sm, blocks, width];
    if calls > 0 {
        assert_eq!(&next[1..], &LAST.get()[1..]);
    }
    LAST.set(next);
    (grid, dim)
}
