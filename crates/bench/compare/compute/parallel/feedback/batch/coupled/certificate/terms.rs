//! Form the degree-four coefficients of the polarized six-index expression.
use super::poly::{Layers, Terms};

fn prefix(i: usize) -> u8 {
    (2 << i) - 1
}

/// Each mask represents a sum of variables. The variable at bit zero is the first score. The other five are consecutive gaps in sorted order.
fn knot(k: usize, i: usize) -> (u8, u8, u8, u8) {
    if k == 7 {
        return (prefix(5), 0, prefix(5), 0);
    }
    let t = prefix(i);
    let r = (1 << k) - 1;
    (r | t, r & t, r & !t, t & !r)
}

fn q(knot_id: usize, i: usize, j: usize, k: usize) -> [[u8; 2]; 2] {
    let (_, _, low, _) = knot(knot_id, i);
    let (_, _, _, high) = knot(knot_id, j);
    [[low, prefix(j)], [high, prefix(k)]]
}

/// Base four, one digit per unordered edge, in triangular order.
fn w(i: usize, j: usize) -> u32 {
    assert_ne!(i, j);
    let (a, b) = (i.min(j), i.max(j));
    1 << (b * (b - 1) + 2 * a)
}

fn permutations(order: &mut [usize; 6], depth: usize, visit: &mut impl FnMut([usize; 6])) {
    if depth == order.len() {
        visit(*order);
        return;
    }
    for i in depth..order.len() {
        order.swap(i, depth);
        permutations(order, depth + 1, visit);
        order.swap(i, depth);
    }
}

pub fn initial(layers: &Layers, left: usize, right: usize) -> Terms {
    assert!(left <= right && right <= 7);
    let mut terms = Terms::new();
    let mut add = |edge: u32, weight: i128, masks: [u8; 4]| {
        if !masks.contains(&0) {
            let out = terms.entry(edge).or_insert_with(|| layers.zeros(4));
            layers.expand(0, &masks, weight, out);
        }
    };
    let mut count = 0;
    permutations(&mut [0, 1, 2, 3, 4, 5], 0, &mut |[a, b, c, d, e, f]| {
        count += 1;
        let [ta, tb, tc, td, te, tf] = [a, b, c, d, e, f].map(prefix);
        let ab = 2 * w(a, b);
        let tri = ab + 2 * (w(a, c) + w(b, c));
        // Keep both orders even for a square. The polynomial is twice the symmetric bilinear form throughout.
        for (l, r) in [(left, right), (right, left)] {
            let he = knot(l, e).0;
            let hf = knot(r, f).0;
            let sa = knot(l, a).1;
            let sb = knot(r, b).1;
            add(ab, 456, [tb, td, he, hf]);
            add(ab, -192, [tc, td, he, hf]);
            add(ab, -48, [ta, tb, he, hf]);
            add(tri, 64, [tc, td, he, hf]);
            add(tri, 32, [tb, tc, he, hf]);
            // Clear the extra denominator eight from the Jensen remainder.
            add(ab + 2 * w(c, d), 27, [tb, td, he, hf]);
            add(ab, -216, [sa, sb, te, tf]);
            for [p, y] in q(r, b, c, d) {
                add(w(a, c) + w(b, a), -432, [sa, p, y, tf]);
            }
            for [p, y] in q(l, a, b, e) {
                for [z, v] in q(r, c, d, f) {
                    add(w(a, d) + w(c, b), -216, [p, y, z, v]);
                }
            }
        }
    });
    assert_eq!(count, 720);
    terms
}
