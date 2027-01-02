//! The next maximum node size is at most ceil((k-1) * max_a p_a).
//! This static launch count uses no trajectory or optimal-value information.

use crate::layout::Table;

pub fn height(t: &Table, budget: usize) -> usize {
    assert!((1..=4096).contains(&budget));
    assert!(t.edges > 0 && t.edges.is_multiple_of(t.width));
    let mut ratio = (0usize, 1usize);
    for row in t.table[t.edges..2 * t.edges].chunks_exact(t.width) {
        let total = row.iter().map(|&w| w as usize).sum::<usize>();
        let largest = *row.iter().max().unwrap() as usize;
        assert!(largest > 0 && largest < total);
        if ratio.0 * total < largest * ratio.1 {
            ratio = (largest, total);
        }
    }
    let mut credits = budget + 1;
    let mut depth = 0;
    while credits > 1 {
        credits = ((credits - 1) * ratio.0).div_ceil(ratio.1);
        depth += 1;
    }
    depth
}
