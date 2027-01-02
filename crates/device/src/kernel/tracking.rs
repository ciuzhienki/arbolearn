//! Use the same allocation rules at the root and below it.
//! Tracking and PUCT share the same bounded host gather and completion.

use super::*;

#[inline]
pub(in super::super) fn allocate(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    reals: &[Real],
    visit: u32,
) -> usize {
    if (d.rule == 0 || d.rule == 2)
        && d.a > 2
        && next_count(d, row, node, tree, visit) > 1
        && tree[node + 3 * d.n] == 0
    {
        match action_span(d, tree, node) {
            3 => return decide::<3>(d, row, node, tree, data, scores, reals, visit),
            4 => return decide::<4>(d, row, node, tree, data, scores, reals, visit),
            5 => return decide::<5>(d, row, node, tree, data, scores, reals, visit),
            6 => return decide::<6>(d, row, node, tree, data, scores, reals, visit),
            7 => return decide::<7>(d, row, node, tree, data, scores, reals, visit),
            8 => return decide::<8>(d, row, node, tree, data, scores, reals, visit),
            9..=32 => return decide::<32>(d, row, node, tree, data, scores, reals, visit),
            33..=128 => return decide::<128>(d, row, node, tree, data, scores, reals, visit),
            _ => {}
        }
    }
    general(d, row, node, tree, data, out, scores, reals, visit)
}

fn decide<const A: usize>(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    scores: &[Real],
    reals: &[Real],
    visit: u32,
) -> usize {
    // Keep the short, constant-sized loops. Larger rows use a bounded
    // stack buffer so reading an action does not revisit each strided
    // tree plane for the normalization and tie break.
    let len = if A <= 8 {
        A
    } else {
        action_span(d, tree, node).min(A)
    };
    let player = tree[node + 2 * d.n] as usize;
    let pos = (1 + 2 * d.p + player) * d.n;
    let mut counts = [0; A];
    let mut priors = [zero(); A];
    let mut q = [zero(); A];
    let mut lo = -lowest();
    let mut hi = lowest();
    let mut top = lowest();
    let mut seen = backup::empty(data[node + (1 + player) * d.n]);
    let mut most = 0;
    let mut missing = false;
    for i in 0..len {
        let p = prob(d, data, node, i);
        let child = link(d, tree, node, i);
        let n = if child == 0 { 0 } else { tree[child + 4 * d.n] };
        priors[i] = p;
        counts[i] = n;
        most = most.max(n);
        if n > 0 {
            q[i] = data[child + pos];
            backup::include(&mut seen, n, q[i], p);
        }
        missing |= n == 0 && p >= 0.;
    }
    // The actor and visited slots are identical for both allocation
    // rules. Tracking completes by prior, PUCT by visit count.
    let completion = missing.then(|| {
        backup::cached(
            d,
            tree,
            data,
            node,
            player,
            d.rule == 0,
            seen,
            len,
            &counts,
            &priors,
            &q,
        )
    });
    if d.rule == 2 {
        let parent = count_as_real(next_count(d, row, node, tree, visit));
        return index::puct(reals, parent, seen, completion, len, &counts, &priors, &q);
    }
    let parent = count_as_real(seen.total + 1);
    let unseen = completion.unwrap_or_else(zero);
    for i in 0..len {
        if counts[i] == 0 {
            q[i] = unseen;
        }
        if priors[i] >= 0. {
            lo = lo.min(q[i]);
            hi = hi.max(q[i]);
        }
        if priors[i] > 0. {
            top = top.max(q[i]);
        }
    }
    let (units, scale) = transform(d, row, scores, lo, hi, most);
    let mut mass = zero();
    let mut least = zero();
    let mut weights = [zero(); A];
    // Unvisited edges have one completed score even when their priors
    // differ. Their common exponential is independent of input order.
    let mut unknown = None;
    for i in 0..len {
        if priors[i] > 0. {
            let factor = || {
                let gap = (q[i] * units - top * units) * scale;
                (gap, if gap == 0. { 1. } else { gap.exp() })
            };
            let (gap, multiplier) = if counts[i] == 0 {
                *unknown.get_or_insert_with(factor)
            } else {
                factor()
            };
            weights[i] = tilt::product(priors[i], gap, multiplier);
            mass += weights[i];
            least = least.min(weights[i]);
        }
    }
    if tilt::mixed(least) {
        tilt::normalize(&mut weights, 0, 1, len, &priors, 0, 1, false);
        mass = one();
    }
    let denominator = if mass > 0. { mass } else { one() };
    let mut action = len;
    let mut best = lowest();
    let mut weight = lowest();
    for i in 0..len {
        let probability = weights[i] / denominator;
        let score = deficit(probability, parent, count_as_real(counts[i]));
        if priors[i] >= 0. && better(score, priors[i], best, weight) {
            best = score;
            weight = priors[i];
            action = i;
        }
    }
    action
}

#[test]
fn short_rows_match_the_full_policy_in_both_precisions() {
    let mut rng = arbolearn::rng::Rng::new(61103);
    let row = 1;
    let node = 3;
    for actions in [3, 4, 5, 6, 7, 8, 9, 17, 33, 65, 128] {
        for standard in [false, true] {
            let d = dims(&[
                2,
                actions,
                2,
                2 * (actions + 2),
                2,
                0,
                u32::from(standard),
                u32::MAX,
                1,
                actions + 2,
                2 * (actions + 2),
                0,
                2 * (actions + 2),
            ]);
            let mut tree = vec![0; (6 + d.a) * d.n];
            let mut data = vec![0.; (7 + d.a) * d.n];
            let mut out = vec![0; (3 + 2 * d.a) * d.b];
            let mut scores = vec![0.; out.len() + d.b];
            for sample in 0..512 {
                let player = sample % 2;
                let scale = match sample % 13 {
                    0 => Real::MAX,
                    1 => Real::from_bits(1),
                    _ => 1.,
                };
                let draw = |x: u64| scale * ((x % 9) as Real * 0.25 - 1.);
                tree[node + 2 * d.n] = player as u32;
                data[node + (1 + player) * d.n] = draw(rng.next_u64());
                scores[row] = if scale > LARGE { RESCALE } else { 1. };
                scores[row + d.b] = (sample % 17) as Real;
                scores[row + 2 * d.b] = (sample % 61) as Real;
                backup::refresh_scale(d, row, &mut scores);
                let mut visits = 1;
                let mut mass = 0.;
                for a in 0..d.a {
                    let prior = if a == 0 {
                        1.
                    } else {
                        (rng.next_u64() % 7) as Real - 1.
                    };
                    mass += prior.max(0.);
                    data[node + (7 + a) * d.n] = prior;
                    let child = 5 + 2 * a;
                    let count = if prior <= 0. || a > 0 && sample % 4 == 0 {
                        0
                    } else {
                        (rng.next_u64() % 7) as u32
                    };
                    visits += count;
                    tree[node + (6 + a) * d.n] = if count == 0 && sample % 3 == 0 {
                        0
                    } else {
                        child as u32
                    };
                    tree[child + 4 * d.n] = count;
                    data[child + (5 + player) * d.n] = draw(rng.next_u64());
                }
                tree[node + 4 * d.n] = visits;
                for a in 0..d.a {
                    let p = &mut data[node + (7 + a) * d.n];
                    if *p >= 0. {
                        *p /= mass;
                    }
                }
                let reals = match sample % 7 {
                    0 => [Real::MAX, Real::MAX],
                    1 => [0., 0.],
                    _ => [1.25, 0.2],
                };
                for rule in [0, 2] {
                    let d = Dims { rule, ..d };
                    let expected = general(
                        d,
                        row,
                        node,
                        &tree,
                        &data,
                        &mut out,
                        &mut scores,
                        &reals,
                        visits,
                    );
                    let result = allocate(
                        d,
                        row,
                        node,
                        &tree,
                        &data,
                        &mut out,
                        &mut scores,
                        &reals,
                        visits,
                    );
                    assert_eq!(
                        result, expected,
                        "{actions} actions, rule={rule}, standardized={standard}, trial {sample}"
                    );
                }
            }
        }
    }
}

// A fixed-size implementation computes the integer visit sum and
// normalized probabilities independently of the general selection loop.
// Use it as a reference for wide rows too, including the root path.
#[test]
fn tracking_matches_explicit_normalization_and_summed_counts() {
    fn compare<const A: usize>() {
        let mut rng = arbolearn::rng::Rng::new(892736 + A as u64);
        let row = 1;
        let mut params = vec![0u32; HEADER + 6];
        let nodes = 2 * (A + 2);
        params[..11].copy_from_slice(&[
            2,
            A as u32,
            2,
            nodes as u32,
            3,
            0,
            0,
            u32::MAX,
            0,
            (A + 2) as u32,
            nodes as u32,
        ]);
        let mut tree = vec![0; (6 + A) * nodes];
        let mut data = vec![0.; (7 + A) * nodes];
        let mut out = vec![0; (3 + 2 * A) * 2];
        let mut scores = vec![0.; out.len() + 2];
        for sample in 0..256 {
            params[6] = sample % 2;
            let d = dims(&params);
            let node = if sample % 4 < 2 { row } else { row + d.b };
            let actor = (sample / 4 % 2) as usize;
            tree[node + 2 * nodes] = actor as u32;
            let scale = match sample % 17 {
                0 => Real::MAX,
                1 => Real::from_bits(1),
                _ => 1.,
            };
            let value = |x: u64| scale * ((x % 17) as Real * 0.125 - 1.);
            data[node + (1 + actor) * nodes] = value(rng.next_u64());
            scores[row] = if scale > LARGE { RESCALE } else { 1. };
            scores[row + d.b] = (sample % 31) as Real;
            scores[row + 2 * d.b] = (sample % 7) as Real;
            backup::refresh_scale(d, row, &mut scores);
            let mut count = 0;
            let mut mass = zero();
            for a in 0..A {
                let p = if a == 0 {
                    1.
                } else {
                    (rng.next_u64() % 8) as Real - 1.
                };
                data[node + (7 + a) * nodes] = p;
                mass += p.max(0.);
                let child = row + (2 + a) * d.b;
                let n = if p <= 0. || sample % 9 == 0 {
                    0
                } else if a == 0 && sample % 5 == 0 {
                    1 << 24
                } else {
                    (rng.next_u64() % 4) as u32
                };
                count += n;
                tree[node + (6 + a) * nodes] = if n == 0 && a % 2 == 0 {
                    0
                } else {
                    child as u32
                };
                tree[child + 4 * nodes] = n;
                data[child + (5 + actor) * nodes] = value(rng.next_u64());
            }
            for a in 0..A {
                let p = &mut data[node + (7 + a) * nodes];
                if *p >= 0. {
                    *p /= mass;
                }
            }
            tree[node + 4 * nodes] = if node == row { 0 } else { 1 + count };
            let visit = if node == row { count } else { count + 97 };
            let expected = decide::<A>(d, row, node, &tree, &data, &scores, &[], visit);
            {
                let actual = allocate(
                    d,
                    row,
                    node,
                    &tree,
                    &data,
                    &mut out,
                    &mut scores,
                    &[],
                    visit,
                );
                assert_eq!(actual, expected, "scratch width={A}, trial={sample}");
            }
            let action = choose(
                d,
                row,
                node,
                &tree,
                &data,
                &mut out,
                &mut scores,
                &params,
                &[],
                visit,
                false,
            );
            assert_eq!(
                action, expected,
                "actions={A}, trial={sample}, visits={count}"
            );
        }
    }
    compare::<2>();
    compare::<4>();
    compare::<9>();
    compare::<16>();
    compare::<32>();
    compare::<33>();
    compare::<65>();
    compare::<128>();
}

// At a binary decision tracking needs only two deficits, one exponential, and no scratch writes. Keep the general arithmetic and ties.
#[cfg_attr(feature = "cuda", cube)]
#[inline]
pub(super) fn binary(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    scores: &[Real],
    parent: u32,
) -> usize {
    let left = prob(d, data, node, 0);
    let right = prob(d, data, node, 1);
    let mut action = if right > left { 1usize } else { 0usize };
    if parent > 1 && left > 0.0 && right > 0.0 {
        let n0 = visits(d, tree, node, 0);
        let n1 = visits(d, tree, node, 1);
        let mut p0 = left;
        let mut p1 = right;
        if tree[node + 3 * d.n] == 0 {
            let player = tree[node + 2 * d.n] as usize;
            let pos = (1 + 2 * d.p + player) * d.n;
            let initial = data[node + (1 + player) * d.n];
            let mut q0 = initial;
            let mut q1 = initial;
            if n0 > 0 {
                q0 = data[link(d, tree, node, 0) + pos];
            }
            if n1 > 0 {
                q1 = data[link(d, tree, node, 1) + pos];
            }
            if n0 == 0 && n1 > 0 {
                q0 = backup::single_child(initial, q1, n1);
            } else if n1 == 0 && n0 > 0 {
                q1 = backup::single_child(initial, q0, n0);
            }
            let (units, scale) = transform(d, row, scores, q0.min(q1), q0.max(q1), n0.max(n1));
            if q0 < q1 {
                p0 = tilt::weight(left, (q0 * units - q1 * units) * scale);
            } else if q1 < q0 {
                p1 = tilt::weight(right, (q1 * units - q0 * units) * scale);
            }
            let (first, second) = tilt::pair(left, right, p0, p1);
            p0 = first;
            p1 = second;
        }
        let x = deficit(p0, count_as_real(parent), count_as_real(n0));
        let y = deficit(p1, count_as_real(parent), count_as_real(n1));
        action = if better(y, right, x, left) {
            1usize
        } else {
            0usize
        };
    }
    action
}
