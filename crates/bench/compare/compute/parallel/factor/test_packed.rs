//! Standalone synthetic checks for the packed CPU implementation.

mod packed;
use packed::{Graph, Rule};

const GRAPH: &str = "\
3 5 5 6
0 2 3 5
4 .25 .75 2
-1 1 2 3
6 .5 1 5
2 1 1 5
-2 1 1 5
1 2
3 3
2 4
1 5
3 6
1 3 -1 2
3 2 -.5 4
1 1 0 3
1 -2 1 2
1 2 1 3
1 0 -1 4
";

fn menu(q: &[f64], p: &[f64], t: f64) -> Graph {
    let priors: Vec<_> = p.iter().enumerate().map(|(i, &x)| (x, i + 1)).collect();
    let edges: Vec<_> = q.iter().map(|&x| (1., x, 0., 1)).collect();
    Graph::new(
        &[0, 1, 2],
        &[(0., 0., t, q.len()), (0., 1., 1., q.len())],
        &priors,
        &edges,
    )
    .unwrap()
}

fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 16. * f64::EPSILON * y.abs().max(f64::MIN_POSITIVE),
        "{x:e} vs {y:e}"
    );
}

#[test]
fn signed_transitions_shared_children_and_local_slots() {
    let graph = Graph::parse(GRAPH).unwrap();
    let prior = graph.solve(Rule::Prior).unwrap();
    assert_eq!(prior.values, [1.92578125, -1., 4.25, 2., -2.]);
    assert_eq!(prior.q, [1.9375, 1., 2.25, 4., 2.]);
    assert_eq!(prior.best, [0, 0, 0, -1, -1]);
    assert_eq!(prior.mode, [1, 0, 1, -1, -1]);
    let max = graph.solve(Rule::Max).unwrap();
    assert_eq!(max.q, [1.75, 1., 3., 4., 2.]);
    assert_eq!(max.values, [2.3125, -1., 5., 2., -2.]);
    assert_eq!(max.policy, [1., 0., 1., 1., 0.]);
    assert_eq!(max.mode, max.best);
}

#[test]
fn solves_share_only_the_immutable_graph() {
    let graph = Graph::parse(GRAPH).unwrap();
    let mut out = graph.output();
    let ptr = (out.values.as_ptr(), out.policy.as_ptr());
    for rule in Rule::ALL.into_iter().rev() {
        out.values.fill(f64::NAN);
        out.policy.fill(f64::INFINITY);
        out.best.fill(42);
        out.mode.fill(5);
        graph.solve_into(rule, &mut out).unwrap();
        assert_eq!(out, graph.solve(rule).unwrap());
        assert_eq!(ptr, (out.values.as_ptr(), out.policy.as_ptr()));
    }
    out.q.clear();
    assert!(graph.solve_into(Rule::Prior, &mut out).is_err());
    let leaves = Graph::parse("1 2 0 0\n0 2\n1 1 1 0\n2 1 3 0").unwrap();
    for rule in Rule::ALL {
        let leaf = leaves.solve(rule).unwrap();
        assert_eq!(leaf.values, [1., 2.]);
        assert_eq!(leaf.mode, [-1, -1]);
        assert!(leaf.q.is_empty() && leaf.policy.is_empty());
    }
}

#[test]
fn first_tied_local_maximum() {
    let graph = menu(&[2., 2., 2.], &[1., 4., 4.], 2.);
    for rule in Rule::ALL {
        let s = graph.solve(rule).unwrap();
        assert_eq!(s.best[0], 0);
        assert_eq!(s.mode[0], if rule == Rule::Max { 0 } else { 1 });
        assert_eq!(s.values[0], 2.);
    }
}

#[test]
fn raw_payoff_propagates_without_the_kl_penalty() {
    let graph = menu(&[1., 0.], &[1., 1.], 1.);
    for (rule, value) in [
        (Rule::Prior, 0.5),
        (Rule::Max, 1.),
        (Rule::Forward, 1. / (1. + (-1_f64).exp())),
        (Rule::Reverse, std::f64::consts::FRAC_1_SQRT_2),
    ] {
        let s = graph.solve(rule).unwrap();
        close(s.values[0], value);
        close(s.policy[0], value);
        close(s.policy[1], 1. - value);
    }
}

#[test]
fn residuals_obey_independent_stationarity_conditions() {
    let q = [-1., 2., 3., 0.25, -5., 3.];
    let p = [1., 2., 4., 8., 15., 2.];
    let t = 0.75;
    for rule in [Rule::Forward, Rule::Reverse] {
        let out = menu(&q, &p, t).solve(rule).unwrap();
        let x = out.policy;
        let condition = |i: usize| {
            if rule == Rule::Reverse {
                q[i] + t * p[i] / (32. * x[i])
            } else {
                q[i] - t * (32. * x[i] / p[i]).ln()
            }
        };
        for i in 0..q.len() {
            close(condition(i), condition(0));
        }
        assert_eq!(out.best[0], 2);
        close(x.iter().sum::<f64>(), 1.);
        let translated: Vec<_> = q.iter().map(|v| 8. * v + 123.).collect();
        let scaled = menu(&translated, &p, 8. * t).solve(rule).unwrap();
        assert_eq!(x, scaled.policy);
        close(scaled.values[0], out.values[0] * 8. + 123.);
    }
}

#[test]
fn positive_mass_and_subnormal_dual_variable() {
    let tiny = f64::from_bits(1);
    let graph = menu(&[1.6, 0.], &[tiny, 1.], 1.);
    // With a tiny winning prior, z tends to zero and the losing mass tends to 1/1.6.
    let out = graph.solve(Rule::Reverse).unwrap();
    close(out.policy[0], 0.375);
    close(out.policy[1], 0.625);
    let balanced = menu(&[1., 0.], &[tiny, 1.], 1.)
        .solve(Rule::Reverse)
        .unwrap();
    close(balanced.policy[0], tiny.sqrt());
    // The first two masses satisfy `x + x / (1 + x/2) = 3/8` to working precision.
    let close_gap = menu(&[0., -tiny, -3.2], &[tiny, tiny, 1.], 2.)
        .solve(Rule::Reverse)
        .unwrap();
    let x = 12. / (1033_f64.sqrt() + 29.);
    close(close_gap.policy[0], x);
    close(close_gap.policy[1], 0.375 - x);
    close(close_gap.policy[2], 0.625);
    let extreme = menu(&[0., 1000.], &[tiny, 1.], 1.);
    assert_eq!(extreme.solve(Rule::Forward).unwrap().policy, [0., 1.]);
    assert!(extreme.solve(Rule::Reverse).is_err());
    let competition = menu(&[0., 1000.], &[1., tiny], 1.);
    assert!(competition.solve(Rule::Forward).unwrap().policy[1] > 0.99);
}

#[test]
fn signed_cancellation_and_extreme_mass() {
    let graph = Graph::new(
        &[0, 1, 2],
        &[(0., 0., 1., 1), (0., 1., 1., 1)],
        &[(1., 3)],
        &[
            (f64::MAX, 1e20, 0., 1),
            (f64::MAX, 3., 0., 1),
            (f64::MAX, -1e20, 0., 1),
        ],
    )
    .unwrap();
    assert_eq!(graph.solve(Rule::Forward).unwrap().values[0], 1.);
    let graph = menu(&[f64::MAX, -f64::MAX], &[1., 1.], 1.);
    assert_eq!(graph.solve(Rule::Forward).unwrap().policy, [1., 0.]);
    assert_eq!(
        graph.solve(Rule::Reverse).unwrap().policy,
        [1., 0.25 / f64::MAX]
    );
    assert_eq!(graph.solve(Rule::Prior).unwrap().values[0], 0.);
    let graph = Graph::parse("2 2 1 1\n0 1 2\n0 0 1 1\n1e308 1 1 1\n1 1\n1 1e308 1 1").unwrap();
    assert!(graph.solve(Rule::Max).is_err());
}

#[test]
fn normalization_precedes_rounding_subnormal_priors() {
    let u = f64::from_bits(1);
    let graph = menu(&[744., 0.], &[3. * u, 2.], 1.);
    let out = graph.solve(Rule::Forward).unwrap();
    assert_eq!(out.mode[0], 1);
    assert!((out.policy[0] - 0.4913491600410469).abs() < 1e-13);
    let graph = menu(&[1.6, 1.6, 0.], &[3. * u, 2. * u, 2.], 1.);
    let out = graph.solve(Rule::Reverse).unwrap();
    for (&x, y) in out.policy.iter().zip([0.225, 0.15, 0.625]) {
        assert!((x - y).abs() < 1e-13);
    }
    assert!(
        Graph::parse(
            "2 2 3 3\n0 1 2\n0 0 1 3\n0 1 1 3\n5e-324 1\n1.5 2\n1 3\n1 0 0 1\n1 0 0 1\n1 0 0 1"
        )
        .is_err()
    );
    let sharp = menu(&[1., 0.], &[1., 1.], 1e-310);
    assert_eq!(sharp.solve(Rule::Forward).unwrap().policy, [1., 0.]);
    assert_eq!(
        sharp.solve(Rule::Reverse).unwrap().policy,
        [1., 0.5 * 1e-310]
    );
}

#[test]
fn sum_before_averaging_equal_outcomes() {
    let mut edges = vec![(1., 0.3, 0., 1)];
    for i in 0..10 {
        edges.push((1., f64::from(i < 3), 0., 1));
    }
    let tied = Graph::new(
        &[0, 1, 2],
        &[(0., 0., 2_f64.powi(-54), 2), (0., 1., 1., 2)],
        &[(1., 1), (1., 11)],
        &edges,
    )
    .unwrap();
    assert_eq!(tied.solve(Rule::Max).unwrap().best[0], 0);
    assert_eq!(tied.solve(Rule::Forward).unwrap().policy, [0.5, 0.5]);
    let offset = Graph::new(
        &[0, 1, 2],
        &[(0., 0., 1., 2), (1., 1., 1., 2)],
        &[(1., 2), (1., 3)],
        &[(1., 1e16, 1., 1), (1., -1e16, 0., 1), (1., 0.25, 0., 1)],
    )
    .unwrap();
    assert_eq!(offset.solve(Rule::Max).unwrap().q, [0.5, 0.25]);
}

#[test]
fn scale_before_subtracting_opposite_extremes() {
    let huge = menu(&[f64::MAX, -f64::MAX], &[1., 1.], f64::MAX);
    let small = menu(&[1., -1.], &[1., 1.], 1.);
    for rule in Rule::ALL {
        let reference = small.solve(rule).unwrap();
        let scaled = huge.solve(rule).unwrap();
        assert_eq!(scaled.policy, reference.policy);
        assert_eq!(scaled.best, reference.best);
        assert_eq!(scaled.mode, reference.mode);
        assert!((scaled.values[0] / f64::MAX - reference.values[0]).abs() < 1e-15);
    }
}

#[test]
fn rejects_invalid_segments_fields_and_edges() {
    for (from, to) in [
        ("3 5 5 6", "3 5 5 7"),
        ("3 5 5 6", "0 0 0 0"),
        ("3 5 5 6", "2 18446744073709551615 1 1"),
        ("0 2 3 5", "1 2 3 5"),
        ("0 2 3 5", "0 3 3 5"),
        ("0 2 3 5", "0 2 3 4"),
        ("4 .25 .75 2", "4 .25 .75 2 1"),
        ("4 .25 .75 2", "4 .25 .75"),
        ("4 .25 .75 2", "4 nan .75 2"),
        ("4 .25 .75 2", "inf .25 .75 2"),
        ("4 .25 .75 2", "4 1.01 .75 2"),
        ("4 .25 .75 2", "4 .25 0 2"),
        ("4 .25 .75 2", "4 .25 inf 2"),
        ("4 .25 .75 2", "4 .25 .75 4"),
        ("2 1 1 5", "2 0 1 5"),
        ("\n1 2\n", "\n-1 2\n"),
        ("\n1 2\n", "\n0 2\n"),
        ("\n1 2\n", "\n5e-324 2\n"),
        ("\n1 2\n", "\n1 0\n"),
        ("\n1 2\n", "\n1 3\n"),
        ("1 3 -1 2", "5e-324 3 -1 2"),
        ("1 3 -1 2", "0 3 -1 2"),
        ("1 3 -1 2", "NaN 3 -1 2"),
        ("1 3 -1 2", "1 3 0 2"),
        ("1 3 -1 2", "1 3 1.01 2"),
        ("1 3 -1 2", "1 3 -1 1"),
        ("1 3 -1 2", "1 3 -1 5"),
        ("1 3 -1 2", "1 -inf -1 2"),
        ("1 0 -1 4", "1 0 -1 2"),
    ] {
        let s = GRAPH.replacen(from, to, 1);
        assert_ne!(s, GRAPH);
        assert!(Graph::parse(&s).is_err(), "{from:?} -> {to:?}");
    }
    assert!(Graph::parse(&(GRAPH.to_owned() + "extra\n")).is_err());
}
