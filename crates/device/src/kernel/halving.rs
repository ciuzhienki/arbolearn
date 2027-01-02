//! Sequential halving only visits the initial shortlist. The report reuses its storage for visit counts after the last decision.
use super::*;
use crate::kernel::precise;

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn candidate(d: Dims, row: usize, out: &[u32], width: usize, index: usize) -> usize {
    if width < d.a {
        out[row + (3 + index) * d.b] as usize
    } else {
        index
    }
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn ahead(x: Real, p: Real, a: usize, best: Real, weight: Real, b: usize) -> bool {
    x > best || (x == best && (p > weight || (p == weight && a < b)))
}

#[cfg_attr(feature = "cuda", cube)]
pub(super) fn noise(d: Dims, row: usize, reals: &[Real], a: usize) -> Real {
    if d.noisy {
        reals[3 + row + a * d.b]
    } else {
        zero()
    }
}

// As in search::_root::Ranking, an affine tie after one rounding can
// conceal a strict order. Accumulate just the signed difference. The
// largest slope is sqrt(u32::MAX) / 1e-8 < 2^43, within precise::END.
#[allow(
    clippy::unnecessary_cast,
    reason = "the f32 kernel widens the operands"
)]
#[cfg_attr(feature = "cuda", cube)]
fn affine_tie(x: Real, qa: Real, y: Real, qb: Real, scale: Real, tie: bool) -> bool {
    if qa == qb || scale == 0. {
        x > y || (x == y && tie)
    } else if x == y {
        qa > qb
    } else {
        let mut delta = precise::zero();
        let mut bit = 0u32;
        while bit < precise::END {
            let mut total = 0i64;
            let mut next = 0xffff_ffffu32;
            for i in 0..4u32 {
                let factor = if i < 2 { 1.0_f64 } else { scale as f64 };
                let value = if i == 0 {
                    x
                } else if i == 1 {
                    -y
                } else if i == 2 {
                    qa
                } else {
                    -qb
                };
                let (digit, slot) = precise::term(factor, value as f64, bit);
                total += digit;
                next = next.min(slot);
            }
            precise::push(&mut delta, total, bit, next);
            bit = next;
        }
        delta.carry >= 0 && (delta.window != 0 || tie)
    }
}

#[test]
fn affine_score_rounds_the_product_and_base_together() {
    // A separate multiplication rounds the product to one.
    let e = Real::EPSILON;
    assert_eq!(affine_score(1. + e, 1. - e, -1.), -(e * e));
}

#[test]
fn rounded_affine_scores_keep_the_exact_order_before_the_edge_tie() {
    let tiny = Real::from_bits(1);
    // Opposite base and Q preferences. Rounding alone makes all
    // three left scores indistinguishable from the right score.
    for tie in [false, true] {
        assert!(!affine_tie(-tiny, 0.25, -1., 0.5, 4., tie));
        assert_eq!(affine_tie(0., 0.25, -1., 0.5, 4., tie), tie);
        assert!(affine_tie(tiny, 0.25, -1., 0.5, 4., tie));
    }
    let m = Real::MAX;
    assert!(affine_tie(-1., m, 0., m.next_down(), 4., false));
    assert!(!affine_tie(0., -m, -1., -m.next_down(), 4., true));
}

// A strict ordering of fused scores is already exact. Read the original
// Qs only on a rounded tie. A tie in the exact comparison uses the
// host's stable edge order (decreasing prior, then input position).
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn prefers(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    reals: &[Real],
    scale: Real,
    score: Real,
    p: Real,
    a: usize,
    best: Real,
    prior: Real,
    b: usize,
) -> bool {
    let mut first = ahead(score, p, a, best, prior, b);
    if d.standard && score == best && a != b && b < d.a {
        let left = link(d, tree, node, a);
        let right = link(d, tree, node, b);
        // At equal visit counts both candidates either have a Q or
        // share the same completion, which cancels from the comparison.
        if left != 0 && right != 0 {
            let player = tree[node + 2 * d.n] as usize;
            let offset = (1 + 2 * d.p + player) * d.n;
            let qa = data[left + offset];
            let qb = data[right + offset];
            if !d.noisy && p == prior {
                if qa != qb && scale > 0. {
                    first = qa > qb;
                }
            } else {
                let x = p.ln() + noise(d, row, reals, a);
                let y = prior.ln() + noise(d, row, reals, b);
                first = affine_tie(x, qa, y, qb, scale, first);
            }
        }
    }
    first
}

// After the first round the visit planes only need the current survivors.
// Keep the flags for all initial candidates until the final recommendation.
#[cfg_attr(feature = "cuda", cube)]
fn compact(d: Dims, row: usize, tree: &[u32], out: &mut [u32], width: usize, minimum: u32) {
    let mut next = 0usize;
    for i in 0..width {
        let a = candidate(d, row, &*out, width, i);
        let slot = row + (3 + d.a + a) * d.b;
        if minimum != 0 && visits(d, tree, row, a) < minimum {
            out[slot] = 2;
        }
        if out[slot] == 1 {
            out[row + (3 + next) * d.b] = a as u32;
            next += 1;
        }
    }
}

// At the last visit of a complete round exactly one positive-prior
// survivor trails the others by one visit. No Q or score can change it.
#[cfg_attr(feature = "cuda", cube)]
fn last(d: Dims, row: usize, tree: &[u32], out: &[u32], width: usize) -> usize {
    let mut action = candidate(d, row, out, width, 0usize);
    let first = visits(d, tree, row, action);
    for i in 1..width {
        let a = candidate(d, row, out, width, i);
        let count = visits(d, tree, row, a);
        if count != first {
            if count < first {
                action = a;
            }
            break;
        }
    }
    action
}

// Each cut starts after a whole number of rounds at the previous width.
// The first selection at an immediate cut must also rank all survivors.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn allocate(
    d: Dims,
    row: usize,
    params: &[u32],
    reals: &[Real],
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    initial: u32,
    visit: u32,
) -> usize {
    let mut live = initial;
    let mut start = 0u32;
    let mut keep = 0u32;
    for level in 0..d.levels {
        let pos = HEADER + row + (3 + 2 * level) * d.b;
        let end = params[pos];
        if visit < end {
            break;
        }
        let next = params[pos + d.b];
        if d.reconsider {
            // During the first narrower round the old set is still live.
            if visit - end < next {
                break;
            }
            if visit - end == next {
                keep_leaders(d, row, tree, out, live as usize);
            }
        } else if visit == end {
            keep = next;
            break;
        }
        start = end;
        live = next;
    }
    let width = live as usize;
    let position = (visit - start) % live;
    if keep == 0 && position == live - 1 {
        last(d, row, tree, &*out, width)
    } else if keep == 0 && position == 0 && d.standard {
        round_leader(d, row, tree, data, &*out, &*scores, reals, width)
    } else {
        rank(d, row, tree, data, out, scores, reals, width, keep)
    }
}

// At the start of a complete round every live candidate has the same
// positive count. A standard transform needs only this count and the
// cached row scale. Without a cut nobody reads the per-action scores.
// Read each active Q directly and leave the output scratch untouched.
#[cfg_attr(feature = "cuda", cube)]
fn round_leader(
    d: Dims,
    row: usize,
    tree: &[u32],
    data: &[Real],
    out: &[u32],
    scores: &[Real],
    reals: &[Real],
    width: usize,
) -> usize {
    let first = candidate(d, row, out, width, 0usize);
    let count = visits(d, tree, row, first);
    let (units, scale) = policy::transform(d, row, scores, zero(), zero(), count);
    let slope = scale * units;
    let player = tree[row + 2 * d.n] as usize;
    let offset = (1 + 2 * d.p + player) * d.n;
    let mut winner = d.a;
    let mut best = policy::lowest();
    let mut weight = policy::lowest();
    for i in 0..width {
        let a = candidate(d, row, out, width, i);
        let prior = prob(d, data, row, a);
        if prior > 0. {
            let q = data[link(d, tree, row, a) + offset];
            let base = prior.ln() + noise(d, row, reals, a);
            let score = affine_score(slope, q, base);
            if prefers(
                d, row, row, tree, data, reals, slope, score, prior, a, best, weight, winner,
            ) {
                winner = a;
                best = score;
                weight = prior;
            }
        }
    }
    winner
}

// Rank the affine score on the original Q. Subtracting the leader
// can erase the difference at a later cut.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn affine_score(slope: Real, q: Real, base: Real) -> Real {
    backup::fused(slope, q, base).clamp(policy::lowest(), Real::MAX)
}

// Eliminated counts never exceed the maximum live count. A range
// transform still reads every legal Q in policy::improve.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn rank(
    d: Dims,
    row: usize,
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    reals: &[Real],
    width: usize,
    keep: u32,
) -> usize {
    let (winner, most, _) =
        policy::improve(d, row, row, tree, data, &*out, scores, reals, width, false);
    if keep != 0 {
        let mut slope = zero();
        if d.standard {
            let (units, scale) = policy::transform(d, row, &*scores, zero(), zero(), most);
            slope = scale * units;
        }
        cut(
            d, row, tree, data, reals, out, &*scores, width, keep, winner, slope,
        );
        compact(d, row, tree, out, width, 0u32);
    }
    winner
}

// The prefix contains exactly the old survivors until every comparison
// completes. Updating a flag cannot remove a contender from this scan.
#[cfg_attr(feature = "cuda", cube)]
fn cut(
    d: Dims,
    row: usize,
    tree: &[u32],
    data: &[Real],
    reals: &[Real],
    out: &mut [u32],
    scores: &[Real],
    width: usize,
    keep: u32,
    winner: usize,
    scale: Real,
) {
    for index in 0..width {
        let a = candidate(d, row, &*out, width, index);
        let i = row + (3 + d.a + a) * d.b;
        if a != winner && keep == 1 {
            out[i] = 2;
        } else if a != winner {
            let mut before = 0u32;
            let p = prob(d, data, row, a);
            for other_index in 0..width {
                let b = candidate(d, row, &*out, width, other_index);
                let j = row + (3 + d.a + b) * d.b;
                if prefers(
                    d,
                    row,
                    row,
                    tree,
                    data,
                    reals,
                    scale,
                    scores[j],
                    prob(d, data, row, b),
                    b,
                    scores[i],
                    p,
                    a,
                ) {
                    before += 1;
                    if before == keep {
                        out[i] = 2;
                        break;
                    }
                }
            }
        }
    }
}

// After one round at the narrower width, exactly the actions selected
// in that round lead by one. Drop the others during compaction.
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn keep_leaders(d: Dims, row: usize, tree: &[u32], out: &mut [u32], width: usize) {
    let mut most = 0u32;
    for index in 0..width {
        let a = candidate(d, row, &*out, width, index);
        most = most.max(visits(d, tree, row, a));
    }
    compact(d, row, tree, out, width, most);
}
