//! A fixed tree independent of the search schedule.

use super::*;
use crate::targets::parameters;
use arbolearn::root::Rule;

#[test]
fn revisiting_the_same_forest_uses_chance_mass_and_the_acting_player() {
    let params: [u32; crate::plan::HEADER] = [1, 3, 2, 7, 3, 0, 0, 1, 0, 7, 7, 0, 7];
    let d = dims(&params);
    let mut tree = vec![0; 9 * d.n];
    let mut data = vec![0.; 10 * d.n];
    // Root -> decision by player 1 -> chance or either of two terminal actions.
    // Chance priors are .1/.4/.5, with 4/1/0 visits. Only the first two are covered.
    let connect = |tree: &mut [u32], s: usize, a: usize, t: u32| tree[s + (6 + a) * d.n] = t;
    for (s, a, t) in [
        (0, 0, 1),
        (1, 0, 2),
        (1, 1, 3),
        (1, 2, 4),
        (2, 0, 5),
        (2, 1, 6),
    ] {
        connect(&mut tree, s, a, t);
    }
    tree[1 + 2 * d.n] = 1;
    tree[2 + 3 * d.n] = 1;
    tree[4 * d.n..5 * d.n].copy_from_slice(&[0, 11, 6, 3, 1, 4, 1]);
    tree[5 * d.n..5 * d.n + 3].fill(1);
    for (a, w) in [0.1, 0.4, 0.5].into_iter().enumerate() {
        data[2 + (7 + a) * d.n] = w;
    }
    for (node, v) in [
        [0., 0.],
        [99., 99.],
        [50., 50.],
        [-2., 0.],
        [0., 1.],
        [-2., 2.],
        [8., -8.],
    ]
    .into_iter()
    .enumerate()
    {
        data[node] = if node <= 2 { 0.5 } else { 1. };
        for p in 0..2 {
            data[node + (1 + p) * d.n] = v[p];
        }
    }
    data[1 + 3 * d.n] = 1.;
    data[1 + 4 * d.n] = -1.;
    data[2 + 3 * d.n] = 1.;
    data[2 + 4 * d.n] = 1.;
    // V(chance)=(6,-6). Player 1 sees Q of -2,0,1 where player 0 sees 4,-2,0.
    let z = 1. + 2f64.exp() + 3f64.exp();
    for (rule, values) in [
        (Rule::Visits, [1.9, -1.55]),
        (Rule::GREEDY, [1., -0.5]),
        (Rule::Argmax, [1., -0.5]),
        (Rule::EpsilonGreedy(0.5), [7. / 6., -5. / 6.]),
        (Rule::Elite(2), [0.5, -0.75]),
        (Rule::Elite(3), [4. / 3., -7. / 6.]),
        (
            Rule::Boltzmann(1.),
            [(3. + 3f64.exp()) / z, -1. + (3f64.exp() - 2.) / (2. * z)],
        ),
        (Rule::Visits, [1.9, -1.55]),
    ] {
        let (kind, scale, k) = parameters(rule).unwrap();
        for (p, v) in values.into_iter().enumerate() {
            let mut dst = [0.; 3];
            assert_eq!(
                row(
                    &params,
                    0,
                    6,
                    &tree,
                    &[],
                    &mut data,
                    p,
                    settings(kind, scale, k, 1., -1.),
                    settings(kind, scale, k, 1., -1.),
                    &mut dst
                ),
                0
            );
            assert!((dst[0] - v).abs() < 1e-13, "{rule:?} {p} {dst:?} vs {v}");
        }
    }
}

#[test]
fn retained_report_views_use_only_the_original_counts_q_and_actor() {
    let rows = 3;
    let actions = 67;
    let players = 2;
    let mut result = vec![0u32; rows * (6 + 2 * actions)];
    let mut scores = vec![f64::NAN; rows * (3 + 2 * actions + (2 + actions) * players)];
    let mut pi = vec![0.; rows * actions];
    let mut v = vec![0.; rows * players];
    let mut inputs = vec![];
    for r in 0..rows {
        let mut q = vec![];
        let mut visits = vec![];
        result[r + (3 + actions) * rows] = (r % players) as u32;
        for a in 0..actions {
            let count = ((a + r) % 5) as u32;
            result[r + (3 + a) * rows] = count;
            visits.push(count);
            for p in 0..players {
                let x = if count == 0 {
                    f64::NAN
                } else {
                    (((1 + r + p) * a) % 11) as f64 - 5.
                };
                scores[r + (3 + 2 * actions + (2 + a) * players + p) * rows] = x;
                q.push(x);
            }
        }
        inputs.push((q, visits));
    }
    for rule in [
        Rule::GREEDY,
        Rule::Argmax,
        Rule::Visits,
        Rule::Elite(33),
        Rule::Boltzmann(2.),
        Rule::EpsilonGreedy(0.5),
    ] {
        let (mode, t, k) = parameters(rule).unwrap();
        for (r, (q, counts)) in inputs.iter().enumerate() {
            let mut expected = vec![0.; actions];
            let mut value = vec![0.; players];
            rule.write_visited_targets(r % players, q, counts, &mut expected, &mut value)
                .unwrap();
            assert_eq!(
                reported(
                    rows,
                    actions,
                    players,
                    r,
                    &result,
                    &mut scores,
                    mode,
                    t,
                    k,
                    u32::MAX,
                    &mut pi,
                    &mut v
                ),
                0
            );
            for (&x, &y) in pi[r * actions..(r + 1) * actions]
                .iter()
                .zip(&expected)
                .chain(v[r * players..(r + 1) * players].iter().zip(&value))
            {
                assert!((x - y).abs() < 1e-12, "{rule:?} {r} {x} {y}");
            }
        }
    }
}

#[test]
fn query_normalizes_rounded_labels_in_slot_order_and_ignores_unused_scratch() {
    use arbolearn::root::Selection;

    let mut result = [0u32; 14];
    let visits = [1, 0, 3, 5];
    result[3..7].copy_from_slice(&visits);
    let mut scores = [f64::NAN; 17];
    scores[13..].copy_from_slice(&[1., f64::NAN, 3., 5.]);
    let (mode, t, k) = parameters(Rule::Visits).unwrap();
    let mut run = |request, policy: &mut [f64], value: &mut [f64]| {
        assert_eq!(
            reported(
                1,
                4,
                1,
                0,
                &result,
                &mut scores,
                mode,
                t,
                k,
                request,
                policy,
                value
            ),
            0
        );
    };
    let mut labels = [0.; 4];
    let mut baseline = [0.];
    run(u32::MAX, &mut labels, &mut baseline);
    assert_eq!(labels, [1. / 9., 0., 3. / 9., 5. / 9.]);
    let mut probability = [0.];
    let mut pair = [0.; 2];
    run(2, &mut probability, &mut pair);
    let sample = Selection::Sample;
    let expected = sample.probability(labels.into_iter(), 2).unwrap();
    assert_ne!(expected, labels[2]);
    assert_ne!(
        Some(expected),
        sample.probability(visits.into_iter().map(f64::from), 2)
    );
    assert_eq!(probability, [expected]);
    assert_eq!(pair, [baseline[0], 3.]);
}

#[test]
fn correction_handles_large_opposite_values_and_tiny_weights() {
    let d = dims(&[1, 2, 1, 3, 3, 0, 0, 1, 0, 3, 3, 0, 3]);
    let mut tree = vec![0; 8 * d.n];
    let mut data = vec![0.; 6 * d.n];
    let node = 1;
    let child = 2;
    tree[node + 6 * d.n] = child as u32;
    let start = weights_start(branches(d, 0), node);
    data[start] = 0.25;
    data[start + d.edges] = 0.75;
    data[child] = 1.;
    data[child + d.n] = -f64::MAX;
    data[payoff(branches(d, 0), child, 0)] = f64::MAX;
    assert!(completion::missing_outcome(
        branches(d, 0),
        &tree,
        &data,
        node
    ));
    assert_eq!(
        completion::corrected(d, branches(d, 0), &tree, &[], &data, node, 0),
        f64::MAX * 0.5
    );
    data[node + d.n] = f64::MAX;
    assert!(!completion::corrected(d, branches(d, 0), &tree, &[], &data, node, 0).is_finite());
    data[node + d.n] = 0.;
    data[child + d.n] = 0.;
    data[start] = f64::from_bits(1);
    assert_eq!(
        completion::corrected(d, branches(d, 0), &tree, &[], &data, node, 0),
        f64::MAX * f64::from_bits(1)
    );
    data[start] = 1.;
    data[start + d.edges] = f64::from_bits(1);
    assert!(completion::missing_outcome(
        branches(d, 0),
        &tree,
        &data,
        node
    ));
    data[start + d.edges] = 0.;
    assert!(!completion::missing_outcome(
        branches(d, 0),
        &tree,
        &data,
        node
    ));
}

#[test]
fn empty_prior_and_no_children_have_distinct_outcomes() {
    let params: [u32; crate::plan::HEADER] = [1, 2, 1, 3, 3, 0, 0, 1, 0, 3, 3, 0, 3];
    let d = dims(&params);
    let mut tree = vec![0; 8 * d.n];
    let mut data = vec![0.; 6 * d.n];
    let node = 1;
    tree[6 * d.n] = node as u32;
    tree[node + 4 * d.n] = 2;
    tree[node + 5 * d.n] = 2;
    data[node] = 1.;
    data[node + d.n] = 9.;
    data[node + 5 * d.n] = 1.;
    let mut dst = [0.; 2];
    let run = |tree: &[u32], data: &mut [f64], dst: &mut [f64]| {
        let rule = settings(5, 1., 0, 1., -1.);
        row(&params, 0, 2, tree, &[], data, 0, rule, rule, dst)
    };
    assert_eq!(run(&tree, &mut data, &mut dst), 0);
    assert_eq!(dst[0], 9.);
    tree[node + 6 * d.n] = 2;
    // The sole visited child carries no prior mass. A positive
    // unvisited sibling cannot make the conditional update valid.
    assert_eq!(run(&tree, &mut data, &mut dst), 3);
    data[node + 4 * d.n] = 0.5;
    assert_eq!(run(&tree, &mut data, &mut dst), 0);
    assert_eq!(dst[0], 0.);
}

#[test]
fn retained_policies_use_original_counts_only_for_the_visit_rule() {
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    for (counts, payoffs) in [
        ([1, 3, 6], [3., -1., 0.]),
        ([1, 3, 6], [3., -1., tiny]),
        ([1, 2, 1], [max, 1., -max]),
        ([1, 2, 1], [-max, -tiny, max]),
        ([1, 1, 1], [tiny, max, -max]),
        ([1, 9, 2], [-0., 0., -0.]),
        ([u32::MAX, 1, u32::MAX], [max, 7., -max]),
    ] {
        let mut result = vec![0; 12];
        result[3..6].copy_from_slice(&counts);
        let mut scores = vec![0.; 19];
        let mut q = Vec::new();
        for (a, x) in payoffs.into_iter().enumerate() {
            scores[14 + a * 2] = x;
            q.extend([0., x]);
        }
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::Elite(3),
            Rule::Boltzmann(1.),
        ] {
            let (mode, t, k) = parameters(rule).unwrap();
            let mut expected = [0.; 2];
            let mut policy = [0.; 3];
            rule.write_visited_targets(0, &q, &counts, &mut policy, &mut expected)
                .unwrap();
            let mut actual = [0.; 2];
            let mut pi = [0.; 3];
            assert_eq!(
                reported(
                    1,
                    3,
                    2,
                    0,
                    &result,
                    &mut scores,
                    mode,
                    t,
                    k,
                    u32::MAX,
                    &mut pi,
                    &mut actual
                ),
                0
            );
            assert_eq!(pi, policy);
            assert_eq!(
                actual.map(f64::to_bits),
                expected.map(f64::to_bits),
                "{rule:?} {counts:?} {payoffs:?}"
            );
        }
    }
}
