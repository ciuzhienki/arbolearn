//! Check work, values, decisions, and the schedule without taking measurements.

use super::*;

#[test]
fn streets() {
    model::check_grid();
    let case = CASES[0];
    let matrix = Street::new(13).distances(case);
    for row in 0..case.hubs {
        for col in 0..case.hubs {
            let d = matrix[row * case.hubs + col];
            assert_eq!(d == 0, row == col);
            for k in 0..case.hubs {
                assert!(d <= matrix[row * case.hubs + k] + matrix[k * case.hubs + col]);
            }
        }
    }
}

fn checked(graph: &Graph) -> (joint::Work, joint::Work) {
    let mut expected = slots(graph, 4);
    evaluate(graph, 4, &mut expected).unwrap();
    for arm in 0..8 {
        let mut got = slots(graph, arm);
        poison(&mut got);
        evaluate(graph, arm, &mut got).unwrap();
        check(&expected, arm, &got);
    }
    let mut out: [Output; 4] = std::array::from_fn(|_| graph.output());
    poison(&mut out);
    let plain = joint::solve::<{ joint::SEPARATE }, true>(graph, &mut out).unwrap();
    assert_eq!(plain, joint::Work::default());
    check(&expected, 5, &out);
    poison(&mut out);
    let last = joint::solve::<{ joint::SUFFIX }, true>(graph, &mut out).unwrap();
    check(&expected, 6, &out);
    poison(&mut out);
    let equal = joint::solve::<{ joint::EQUAL }, true>(graph, &mut out).unwrap();
    check(&expected, 7, &out);
    (last, equal)
}

#[test]
fn fleet_shapes() {
    for case in CASES {
        let prices = Street::new(5).distances(case);
        let rows = Rows::build(case, &prices, 5);
        let graph = rows.graph().unwrap();
        let (last, equal) = checked(&graph);
        assert_eq!(last.probes, 0);
        let (_, a, e) = case.shape();
        let (suffix, terms) = match case.name {
            "local" => (144, 144),
            "fleet" | "last" => (4096, 32768),
            "depot" => (4160, 32832),
            "mixed" => (2080, 16416),
            _ => unreachable!(),
        };
        assert_eq!((last.actions, last.outcomes), (suffix, terms));
        if case.name == "mixed" {
            // Every start from 0 through 24 sends all eight outcomes to a forced move.
            assert!(equal.actions >= suffix + 25 * 64);
            assert!(equal.outcomes >= terms + 25 * 64 * 8);
        }
        if case.forced == case.hubs || case.depth == 1 {
            assert_eq!((equal.actions, equal.outcomes), (a, e));
            assert_eq!(equal.probes, e - last.outcomes);
        } else {
            assert!(equal.outcomes < e);
            assert!(equal.probes > 0);
        }
        let separate = finish(rows, 8).unwrap();
        let mut expected = slots(&graph, 4);
        evaluate(&graph, 4, &mut expected).unwrap();
        check(&expected, 8, &separate);
    }
}

#[test]
fn mixed_levels() {
    let graph = Graph::new(
        &[0, 1, 3, 4],
        &[
            (0., 0., 1., 2),
            (-0., 1., 1., 3),
            (1., 0., 1., 5),
            (-0., 1., 1., 5),
        ],
        &[(1., 2), (3., 3), (2., 4), (1., 5), (1., 6)],
        &[
            (1., 0., 1., 1),
            (2., 0., 0., 3),
            (1., -2., -1., 2),
            (1., -0., 1., 3),
            (1., 1., -1., 3),
            (1., 0., 1., 3),
        ],
    )
    .unwrap();
    let (last, equal) = checked(&graph);
    assert_eq!((last.actions, last.outcomes), (3, 3));
    assert_eq!((equal.actions, equal.outcomes, equal.probes), (4, 5, 3));
    let leaf = Graph::new(&[0, 1], &[(-0., 1., 1., 0)], &[], &[]).unwrap();
    assert_eq!(
        checked(&leaf),
        (joint::Work::default(), joint::Work::default())
    );
}

#[test]
fn boundaries() {
    let bad = Graph::new(
        &[0, 1, 2],
        &[(0., 0., 1., 1), (f64::MAX, 1., 1., 1)],
        &[(1., 1)],
        &[(1., f64::MAX, 1., 1)],
    )
    .unwrap();
    for arm in 0..8 {
        assert!(evaluate(&bad, arm, &mut slots(&bad, arm)).is_err());
    }
    let mut out: [Output; 4] = std::array::from_fn(|_| bad.output());
    out[2].q.clear();
    assert!(joint::solve::<{ joint::EQUAL }, false>(&bad, &mut out).is_err());
}

#[test]
fn schedule() {
    for (i, rule) in Rule::ALL.into_iter().enumerate() {
        assert_eq!(rule.name(), ARMS[i]);
    }
    for scene in 0..CASES.len() {
        for entry in 0..3 {
            let mut balance = [[0; 8]; 8];
            for epoch in 0..24 {
                let mut positions = order(epoch, scene, entry);
                assert_eq!(
                    positions.iter().filter(|&&x| x == 8).count(),
                    usize::from(entry > 0)
                );
                positions.retain(|&a| a != 8);
                for (i, a) in positions.iter().enumerate() {
                    balance[i][*a] += 1;
                }
            }
            assert_eq!(balance, [[3; 8]; 8]);
        }
    }
}

#[test]
fn signed_zeros_prevent_runtime_sharing() {
    // Mixing a negative zero prediction at weight one with opposite-signed policy returns can leave +0 or -0. They compare numerically equal at the parent.
    let graph = Graph::new(
        &[0, 1, 2, 3],
        &[(0., 0., 1., 1), (-0., 1., 1., 3), (0., 1., 1., 3)],
        &[(1., 1), (1., 2), (1., 3)],
        &[(1., -0., 1., 1), (1., -3., 1., 2), (1., 1., 1., 2)],
    )
    .unwrap();
    let prior = graph.solve(Rule::Prior).unwrap();
    let maximum = graph.solve(Rule::Max).unwrap();
    assert_eq!(prior.q[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(maximum.q[0].to_bits(), 0);
    let (_, equal) = checked(&graph);
    assert_eq!((equal.actions, equal.probes), (2, 1));
}

#[test]
fn matching_best_does_not_guarantee_equal_values() {
    // Both cases prefer action zero. Only an actual tie makes the four values agree.
    for (second_score, shared) in [(1., 3), (0., 2)] {
        let graph = Graph::new(
            &[0, 1, 2, 3],
            &[(0., 0., 1., 1), (0., 0., 1., 3), (0., 1., 1., 3)],
            &[(1., 1), (1., 2), (1., 3)],
            &[(1., 0., 1., 1), (1., 1., 1., 2), (1., second_score, 1., 2)],
        )
        .unwrap();
        let prior = graph.solve(Rule::Prior).unwrap();
        let maximum = graph.solve(Rule::Max).unwrap();
        assert_eq!(prior.best, maximum.best);
        assert_eq!(prior.q[0], (1. + second_score) * 0.5);
        assert_eq!(maximum.q[0], 1.);
        let (last, equal) = checked(&graph);
        assert_eq!((last.actions, equal.actions, equal.probes), (2, shared, 1));
    }
}
