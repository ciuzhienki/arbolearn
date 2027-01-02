//! A short host decision has already gathered counts, priors and Q.
//! Only the source of the second pass changes. Preserve slot order,
//! scaling, fused accumulation and recovery from near cancellation.
use super::*;

#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn only(initial: Real, seen: Children, mass: Real, both: bool) -> (Real, Real) {
    // A visited move with zero prior still counts in the empirical mean.
    let q = if both || mass > 0.0 {
        single_child(initial, seen.last_q, seen.total)
    } else {
        initial
    };
    (if mass > 0.0 { q } else { initial }, q)
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn units(peak: Real) -> Real {
    if tiny(peak) { lift() } else { one() * 0.25 }
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
fn add(delta: Real, diff: Real, w: Real, mass: Real) -> Real {
    fused(diff, w / mass, delta)
}

#[cfg_attr(feature = "cuda", cube)]
#[inline(always)]
fn finish(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    weighted: bool,
    both: bool,
    uniform: bool,
    seen: Children,
    origin: Real,
    mass: Real,
    delta: Real,
    empirical: Real,
) -> (Real, Real) {
    let peak = seen.peak;
    let lifted = tiny(peak);
    let total = seen.total;
    let n = count_as_real(total);
    let share = n / (1.0 + n);
    let mut first = restore(fused(delta, share, origin), lifted);
    let bound = peak * ((count_as_real(seen.visited) + 8.0) * Real::EPSILON);
    let sensitive = seen.visited > 1 && peak > 0.0;
    if sensitive && mass > 0.0 && first.abs() <= bound {
        first = recover(d, tree, data, node, p, total, peak, mass, weighted, uniform);
    }
    let mut second = if both {
        restore(fused(empirical, share, origin), lifted)
    } else {
        first
    };
    if both && sensitive && second.abs() <= bound {
        second = recover(d, tree, data, node, p, total, peak, n, false, false);
    }
    (first, second)
}

#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn blend(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    weighted: bool,
    both: bool,
    uniform: bool,
    seen: Children,
) -> (Real, Real) {
    let initial = data[node + (1 + p) * d.n];
    let n = count_as_real(seen.total);
    let mass = if weighted { seen.mass } else { n };
    if seen.visited == 1 {
        only(initial, seen, mass, both)
    } else {
        let scale = units(seen.peak);
        let origin = initial * scale;
        let mut delta = zero();
        let mut empirical = zero();
        if seen.visited > 1 {
            for a in 0..action_span(d, tree, node) {
                let child = link(d, tree, node, a);
                if child != 0 && tree[child + 4 * d.n] > 0 {
                    let count = count_as_real(tree[child + 4 * d.n]);
                    let q = data[child + (1 + 2 * d.p + p) * d.n];
                    let diff = q * scale - origin;
                    if mass > 0.0 {
                        let w = if weighted {
                            reference(prob(d, data, node, a), uniform)
                        } else {
                            count
                        };
                        delta = add(delta, diff, w, mass);
                    }
                    if both {
                        empirical = add(empirical, diff, count, n);
                    }
                }
            }
        }
        finish(
            d, tree, data, node, p, weighted, both, uniform, seen, origin, mass, delta, empirical,
        )
    }
}

// Partial decisions only need one of the two means. Revisit the tree
// solely when the shared cancellation check requests exact recovery.
#[inline(always)]
pub(in super::super) fn cached<const A: usize>(
    d: Dims,
    tree: &[u32],
    data: &[Real],
    node: usize,
    p: usize,
    weighted: bool,
    seen: Children,
    len: usize,
    counts: &[u32; A],
    priors: &[Real; A],
    q: &[Real; A],
) -> Real {
    let initial = data[node + (1 + p) * d.n];
    let mass = if weighted {
        seen.mass
    } else {
        count_as_real(seen.total)
    };
    if seen.visited == 1 {
        return only(initial, seen, mass, false).0;
    }
    let scale = units(seen.peak);
    let origin = initial * scale;
    let mut delta = zero();
    if seen.visited > 1 && mass > 0.0 {
        for a in 0..len {
            if counts[a] > 0 {
                let w = if weighted {
                    priors[a]
                } else {
                    count_as_real(counts[a])
                };
                delta = add(delta, q[a] * scale - origin, w, mass);
            }
        }
    }
    finish(
        d,
        tree,
        data,
        node,
        p,
        weighted,
        false,
        false,
        seen,
        origin,
        mass,
        delta,
        zero(),
    )
    .0
}

#[test]
fn local_completion_matches_tree_bits_with_cancellation_and_zero_priors() {
    let d = dims(&[1, 5, 2, 6, 2, 0, 0, u32::MAX, 0, 6, 6, 0, 6]);
    let mut tree = vec![0; (6 + d.a) * d.n];
    let mut data = vec![Real::NAN; (7 + d.a) * d.n];
    let priors = [0.25, 0.25, 0., -1., 0.5];
    for player in 0..d.p {
        for scale in [Real::MAX, 1., Real::from_bits(1)] {
            let q = [scale, -scale, scale, Real::NAN, Real::NAN];
            for counts in [
                [0, 0, 0, 0, 0],
                [0, 0, 3, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [16_777_217, 16_777_216, 0, 0, 0],
            ] {
                let initial = Real::from_bits(1);
                data[(1 + player) * d.n] = initial;
                let mut seen = empty(initial);
                for a in 0..d.a {
                    let child = a + 1;
                    tree[(6 + a) * d.n] = child as u32;
                    tree[child + 4 * d.n] = counts[a];
                    data[(7 + a) * d.n] = priors[a];
                    data[child + (5 + player) * d.n] = q[a];
                    if counts[a] > 0 {
                        include(&mut seen, counts[a], q[a], priors[a]);
                    }
                }
                for weighted in [true, false] {
                    let expected = means(d, &tree, &data, 0, player, weighted, false, false).0;
                    let actual = cached(
                        d, &tree, &data, 0, player, weighted, seen, d.a, &counts, &priors, &q,
                    );
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{counts:?}, weighted={weighted}"
                    );
                }
            }
        }
    }
}
