//! Compare UCT and PUCT indices on CPU and CUDA.

use super::*;

const PUCT_SCALE: Real = 1.0 / 131072.0;

// UCT and PUCT compare exploration indices only during search.
// Reporting, chance allocation and policy tracking need no Q reads here.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn explore(
    d: Dims,
    node: usize,
    tree: &[u32],
    data: &[Real],
    reals: &[Real],
    parent: Real,
) -> usize {
    let player = tree[node + 2 * d.n] as usize;
    // Match alloc::Index for both tree precisions. Scale the two terms
    // before multiplying. Even sqrt(ln(2^31)) is less than five.
    let mut scale = zero() + 1.0;
    let mut factor = zero();
    // UCT gives all unseen legal actions priority. PUCT stores the
    // first-play score once and reuses it for subsequent unseen slots.
    let mut unseen = false;
    if d.rule == 1 {
        if reals[0] > LARGE {
            scale = 0.0625;
        }
        factor = (reals[0] * scale) * parent.ln().sqrt();
    }
    let mut first = zero();
    if d.rule == 2 {
        let (unit, bonus) = parameters(reals, parent);
        scale = unit;
        factor = bonus;
    }
    let mut action = d.a;
    let mut best = lowest();
    let mut weight = lowest();
    for a in 0..action_span(d, tree, node) {
        let prior = prob(d, data, node, a);
        let count = visits(d, tree, node, a);
        let n = count_as_real(count);
        let mut valid = prior >= 0.0;
        let mut x = zero();
        if valid {
            if d.rule == 1 && count == 0 {
                // A finite sentinel can tie an observed maximum.
                if !unseen {
                    best = lowest();
                    weight = lowest();
                    unseen = true;
                }
                x = -lowest();
            } else if d.rule == 1 && unseen {
                valid = false;
            } else {
                let q = if count > 0 {
                    let child = link(d, tree, node, a);
                    data[child + (1 + 2 * d.p + player) * d.n] * scale
                } else {
                    // Every unseen PUCT edge has the same first-play value.
                    if !unseen {
                        first = backup::first_play(d, tree, data, node, player, scale, reals[1]);
                        unseen = true;
                    }
                    first
                };
                x = if d.rule == 1 {
                    q + factor / n.sqrt()
                } else {
                    puct_score(q, factor, prior, n)
                };
            }
        }
        if valid && better(x, prior, best, weight) {
            best = x;
            weight = prior;
            action = a;
        }
    }
    action
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn parameters(reals: &[Real], parent: Real) -> (Real, Real) {
    // Both a count and a sum of unit priors fit in 2^31.
    // Multiplying by 2^-17 leaves room for both square roots,
    // the evaluation and rounding in either tree precision.
    let scale = if reals[0] > LARGE || reals[1].abs() > LARGE {
        PUCT_SCALE
    } else {
        one()
    };
    (scale, (reals[0] * scale) * parent.sqrt())
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn puct_score(q: Real, factor: Real, prior: Real, n: Real) -> Real {
    q + factor * prior / (1.0 + n)
}

#[inline]
pub(super) fn puct<const A: usize>(
    reals: &[Real],
    parent: Real,
    seen: backup::Children,
    completion: Option<Real>,
    len: usize,
    counts: &[u32; A],
    priors: &[Real; A],
    q: &[Real; A],
) -> usize {
    let (scale, factor) = parameters(reals, parent);
    let first = completion.map_or_else(zero, |value| {
        backup::first_value(value, scale, reals[1], seen)
    });
    let mut winner = len;
    let mut best = lowest();
    let mut weight = lowest();
    for a in 0..len {
        if priors[a] >= 0. {
            let value = if counts[a] > 0 { q[a] * scale } else { first };
            let x = puct_score(value, factor, priors[a], count_as_real(counts[a]));
            if better(x, priors[a], best, weight) {
                best = x;
                weight = priors[a];
                winner = a;
            }
        }
    }
    winner
}
