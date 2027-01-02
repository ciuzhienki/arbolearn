//! Internal slot order for a recurrent decision. A sparse prediction
//! has room in the unused prior columns for a reverse map. Keep every
//! legal action, including zero weights, in original order. Neither a
//! larger tree nor an extra per-edge read on every descent is needed.

use super::*;

#[cfg_attr(feature = "cuda", cube)]
fn packable(width: usize, support: usize) -> bool {
    // The largest encoded index plus one must be exact even in f32.
    width >= 16 && width <= 16_777_216 && support != 0 && support <= width / 2
}

// Resolve only newly expanded actions. The tree itself and its links
// use packed indices. Root slots and padding queries remain unchanged.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn original(d: Dims, tree: &[u32], data: &[Real], node: usize, action: usize) -> usize {
    let mut index = action;
    if d.a >= 16 && action < d.a && node >= d.b && tree[node + 5 * d.n] >= 0xc000_0000u32 {
        index = (-prob(d, data, node, d.a - 1 - action)) as usize - 1;
    }
    index
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn write(
    d: Dims,
    tree: &mut [u32],
    data: &mut [Real],
    leaf: usize,
    prior: &[f64],
    offset: usize,
    support: u32,
    scale: f64,
    mass: f64,
    end: usize,
) -> bool {
    let mut ok = true;
    let base = leaf + (1 + 3 * d.p) * d.n;
    let count = support as usize;
    if end != count && leaf < d.edges && packable(d.a, count) {
        let mut next = 0usize;
        for a in 0..d.a {
            tree[leaf + 6 * d.n + a * d.edges] = 0;
            if a >= count && a < d.a - count {
                data[base + a * d.edges] = -one();
            }
            let raw = prior[offset + a];
            if raw >= 0.0_f64 {
                let w = normalized_prior(raw, scale, mass, support);
                let rounded = w as Real;
                ok = ok && (w <= 0.0_f64 || rounded > zero());
                // Tail codes are strictly negative. A replay that
                // scans all slots still sees only the first count priors.
                data[base + next * d.edges] = rounded;
                data[base + (d.a - 1 - next) * d.edges] = zero() - count_as_real(a as u32 + 1);
                next += 1;
            }
        }
        tree[leaf + 5 * d.n] = support | 0xc000_0000u32;
    } else {
        for a in 0..d.a {
            let w = normalized_prior(prior[offset + a], scale, mass, support);
            let rounded = w as Real;
            ok = ok && (w <= 0.0_f64 || rounded > zero());
            if leaf < d.edges {
                tree[leaf + 6 * d.n + a * d.edges] = 0;
                data[base + a * d.edges] = rounded;
            }
        }
        tree[leaf + 5 * d.n] = support_word(d.a, support, end);
    }
    ok
}
