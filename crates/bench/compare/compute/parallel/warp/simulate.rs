//! Replay the three reverse passes on the same grown tree. Expose missing writes and overlapping lists.

use crate::{
    algebra,
    layout::{Buffer, Table},
    stage,
};
use std::array;

const N: usize = 129;
const W: usize = 32;

// Match the lane zero result of five XOR exchanges starting with the lowest bit.
fn reduce(mut x: [f64; W]) -> f64 {
    for stride in [1, 2, 4, 8, 16] {
        for i in (0..W).step_by(stride * 2) {
            x[i] += x[i + stride];
        }
    }
    x[0]
}

#[derive(Clone, Copy, Default)]
struct Node {
    depth: usize,
    direction: f64,
    estimate: f64,
    reward: f64,
}

fn backup(
    slot: usize,
    node: Node,
    c: f64,
    meta: &[u32],
    children: &[usize],
    q: &mut [f64],
    policy: &mut [f64],
) -> f64 {
    let mut weight = [0.; W];
    let mut value = [0.; W];
    let mut best = -f64::MAX;
    for (lane, &child) in children.iter().enumerate() {
        assert!(q[child].is_finite());
        value[lane] = q[child];
        weight[lane] = f64::from(stage::weight(meta[child]));
        best = best.max(node.direction * value[lane]);
    }
    let total = reduce(weight);
    let size = stage::size(meta[slot]);
    let penalty = c / ((size - 1) as f64).sqrt();
    let mut gap = [0.; W];
    let mut winners = 0.;
    for lane in 0..children.len() {
        let score = node.direction * value[lane];
        if score == best {
            winners += weight[lane];
        }
        gap[lane] = (best - score) / penalty;
    }
    let mass_terms = |d: f64| array::from_fn(|i| weight[i] / (d + gap[i]));
    let mut d = winners / total;
    for _ in 0..48 {
        if d >= 1. {
            break;
        }
        let p = mass_terms(d);
        let mass = reduce(p);
        if mass <= (1. + 2e-14) * total {
            break;
        }
        let slope = reduce(array::from_fn(|i| p[i] / (d + gap[i])));
        d = (d + (mass - total) / slope).min(1.);
    }
    let p = mass_terms(d);
    let mass = reduce(p);
    let expected = reduce(array::from_fn(|i| p[i] * value[i])) / mass;
    let v = (node.estimate + (size - 1) as f64 * expected) / size as f64;
    if slot == 0 {
        for (lane, &child) in children.iter().enumerate() {
            let a = stage::action(meta[child]);
            assert_eq!(policy[a], 0.);
            policy[a] = p[lane] / mass;
        }
        policy[W] = expected;
        q[slot] = v;
    } else {
        q[slot] = v + node.reward;
    }
    (mass / total - 1.).abs()
}

// Preserve all tree words. Discard prior outputs even if the preceding pass used the same mode.
pub fn replay(t: &Table, b: &mut Buffer, c: f64, variant: u32) {
    let lanes = b.lanes;
    let n = b.tree.len() / 5;
    let capacity = n / lanes;
    assert!(matches!(t.width, 4 | 32) && (33..=N).contains(&capacity));
    assert!((1e-6..=1e6).contains(&c) && variant <= 2);
    assert_eq!(b.policies.len(), (t.width + 1) * lanes);
    let propagate = if variant == 2 {
        algebra::propagate
    } else {
        stage::propagate
    };
    for root in 0..lanes {
        let id = |slot: usize| root + slot * lanes;
        let mut nodes = [Node::default(); N];
        let mut meta = [0; N];
        let mut height = 0;
        for slot in 0..capacity {
            let i = id(slot);
            let size = b.tree[i];
            assert!(size > 0 && slot + size as usize <= capacity);
            let state = b.tree[n + i] as usize;
            let edge = b.tree[2 * n + i] as usize;
            let prior = t.table[t.edges + edge];
            assert!((1..=32767).contains(&prior));
            meta[slot] = stage::pack(size, prior, (edge % t.width) as u32);
            let depth = (b.tree[3 * n + i] + b.tree[4 * n + i]) as usize - 1;
            assert!(depth < capacity && (slot == 0) == (depth == 0));
            height = height.max(depth);
            nodes[slot] = Node {
                depth,
                direction: if t.table[2 * t.edges + state] == 0 {
                    1.
                } else {
                    -1.
                },
                estimate: t.data[t.edges + state],
                reward: t.data[edge],
            };
        }
        let mut q = [f64::NAN; N];
        let mut policy = [0.; W + 1];
        let policy = &mut policy[..=t.width];
        for level in (0..=height).rev() {
            let mut masks = [0u32; N.div_ceil(W)];
            let mut degree = [0; N];
            let mut children = [usize::MAX; N];
            for (slot, &node) in nodes[..capacity].iter().enumerate() {
                if node.depth != level {
                    continue;
                }
                assert!(q[slot].is_nan());
                let size = stage::size(meta[slot]);
                if variant == 1 && t.width == W && size >= 9 {
                    masks[slot / W] |= 1 << (slot % W);
                    let mut child = slot + 1;
                    while child < slot + size {
                        let pos = slot + degree[slot];
                        assert_eq!(children[pos], usize::MAX);
                        assert_eq!(nodes[child].depth, level + 1);
                        children[pos] = child;
                        child += stage::size(meta[child]);
                        degree[slot] += 1;
                    }
                    assert_eq!(child, slot + size);
                    assert!((1..=W).contains(&degree[slot]));
                } else {
                    b.values[n + id(slot)] = propagate(
                        slot,
                        c,
                        node.direction,
                        node.estimate,
                        node.reward,
                        &meta,
                        &mut q,
                        policy,
                    );
                }
            }
            for (warp, mut mask) in masks.into_iter().enumerate() {
                while mask != 0 {
                    let slot = W * warp + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let list = &children[slot..slot + degree[slot]];
                    b.values[n + id(slot)] =
                        backup(slot, nodes[slot], c, &meta, list, &mut q, policy);
                }
            }
        }
        for (slot, &value) in q[..capacity].iter().enumerate() {
            assert!(value.is_finite() && b.values[n + id(slot)] <= 1e-11);
            b.values[id(slot)] = value;
        }
        for (a, &probability) in policy.iter().enumerate() {
            b.policies[id(a)] = probability;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Solve for unit mass with normalized priors, scalar sums, and a fixed bisection count.
    fn bisect(scores: &[f64], weights: &[u32], c: f64) -> (f64, Vec<f64>) {
        let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total = f64::from(weights.iter().sum::<u32>());
        let scale = (scores.len() as f64).sqrt() / c;
        let probabilities = |d: f64| {
            scores.iter().zip(weights).map(move |(&score, &weight)| {
                (f64::from(weight) / total) / (d + (best - score) * scale)
            })
        };
        let (mut lo, mut hi) = (0., 1.);
        for _ in 0..80 {
            let mid = (lo + hi) * 0.5;
            if probabilities(mid).sum::<f64>() > 1. {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let d = (lo + hi) * 0.5;
        (d, probabilities(d).collect())
    }

    fn check_backup(direction: f64, scores: &[f64], weights: &[u32], c: f64) -> f64 {
        let (d, p) = bisect(scores, weights, c);
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-11);
        let mean = p
            .iter()
            .zip(scores)
            .map(|(p, s)| p * s * direction)
            .sum::<f64>();
        let degree = scores.len();
        let mut expected = [0.; W + 1];
        let action = |lane: usize| (13 * lane + 7) % W;
        for (lane, &probability) in p.iter().enumerate() {
            expected[action(lane)] = probability;
        }
        expected[W] = mean;
        for slot in [0, 33] {
            let node = Node {
                direction,
                estimate: 0.375,
                reward: -0.125,
                ..Node::default()
            };
            let mut q = [f64::NAN; N];
            let mut meta = [0; N];
            let mut policy = [0.; W + 1];
            let children: Vec<_> = (slot + 1..=slot + degree).collect();
            meta[slot] = stage::pack((degree + 1) as u32, 1, 0);
            for (lane, &child) in children.iter().enumerate() {
                meta[child] = stage::pack(1, weights[lane], action(lane) as u32);
                q[child] = direction * scores[lane];
            }
            let residual = backup(slot, node, c, &meta, &children, &mut q, &mut policy);
            // The test before division can round differently from the reported ratio.
            assert!(residual <= 2e-14 + f64::EPSILON, "mass error {residual:e}");
            let value = (node.estimate + degree as f64 * mean) / (degree + 1) as f64;
            if slot == 0 {
                assert!((q[slot] - value).abs() < 1e-11);
                for (actual, target) in policy.iter().zip(expected) {
                    assert!((actual - target).abs() < 1e-11);
                }
            } else {
                assert!((q[slot] - (value + node.reward)).abs() < 1e-11);
                assert_eq!(policy, [0.; W + 1]);
            }
        }
        d
    }

    #[test]
    fn warp_posterior_matches_bisection() {
        for degree in 9usize..=W {
            for (direction, best) in [(1., -2.), (-1., -2.), (-1., 2.)] {
                for heavy in [false, true] {
                    let weights: Vec<_> = (0..degree)
                        .map(|i| if (i == 0) == heavy { 32767 } else { 1 })
                        .collect();
                    for (ties, step) in [(1, 0.03125), (2, 0.03125), (degree, 0.), (1, 1e-14)] {
                        let scores: Vec<_> = (0..degree)
                            .map(|i| best - i.saturating_sub(ties - 1) as f64 * step)
                            .collect();
                        for c in [1e-6, 0.25, 1e6] {
                            let d = check_backup(direction, &scores, &weights, c);
                            if step == 1e-14 && c == 0.25 {
                                assert!((1. - 1e-9..=1.).contains(&d));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_fields() {
        for count in [1, 32, 33, 127, 128, 129] {
            for prior in [1, 32767] {
                for action in [0, 3, 31] {
                    let word = stage::pack(count, prior, action);
                    assert_eq!(stage::size(word), count as usize);
                    assert_eq!(stage::weight(word), prior);
                    assert_eq!(stage::action(word), action as usize);
                }
            }
        }
    }

    #[test]
    fn same_tree() {
        for width in [4, W] {
            let mut t = Table::new(4, width);
            for state in 0..4 {
                let active = [1, 12, 32, 7][state];
                let moves: Vec<_> = (0..width)
                    .map(|a| {
                        let weight = if a < active { 32767 } else { 1 };
                        let child = if state == 3 { 3 } else { (state + a) % 3 };
                        let reward = if state == 3 {
                            0.
                        } else {
                            (a as f64 - 19.) / 32.
                        };
                        (weight, child as u32, reward)
                    })
                    .collect();
                t.row(state, (state % 2) as u32, state as f64 / 8., &moves);
            }
            let starts = [(0, 0), (1, 27), (2, 1), (3, u32::MAX)];
            for budget in [32, 128] {
                for c in [1e-6, 0.75, 1e6] {
                    let mut reference = Buffer::new(width, budget, &starts);
                    reference.cpu(&t, c);
                    let mut candidate = Buffer::new(width, budget, &starts);
                    candidate.tree.copy_from_slice(&reference.tree);
                    for variant in 0..=2 {
                        candidate.values.fill(f64::NAN);
                        candidate.policies.fill(f64::NAN);
                        replay(&t, &mut candidate, c, variant);
                        assert_eq!(candidate.tree, reference.tree);
                        for (&v, &r) in candidate
                            .values
                            .iter()
                            .chain(&candidate.policies)
                            .zip(reference.values.iter().chain(&reference.policies))
                        {
                            if variant == 0 {
                                assert_eq!(v.to_bits(), r.to_bits());
                            }
                            assert!((v - r).abs() <= 1e-11);
                        }
                        for root in 0..starts.len() {
                            assert_eq!(
                                candidate.output(&t, root).action,
                                reference.output(&t, root).action
                            );
                        }
                    }
                }
            }
        }
    }
}
