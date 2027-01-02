//! No GPU, archived data, external crates, or input files.
use super::*;

fn run<F: Number>(g: &Graph, joint: bool) -> Result<Report> {
    let d = g.shape()?;
    let image = g.image::<F>()?;
    let mut work = Buffers::new(&d);
    simulate::solve(&image, &d, &mut work, joint);
    let mut result = std::array::from_fn(|_| g.output());
    work.unpack(&d, &mut result)?;
    g.verify::<F>(&result)?;
    Ok(result)
}

fn fixture(scores: &[f64], t: f64) -> Graph {
    let n = scores.len();
    let states = [(0., 0., t, n), (0., 1., 1., n)];
    let actions: Vec<_> = (1..=n).map(|i| (1., i)).collect();
    let outcomes: Vec<_> = scores.iter().map(|&r| (1., r, 0., 1)).collect();
    Graph::new(&[0, 1, 2], &states, &actions, &outcomes).unwrap()
}

fn check(g: &Graph) {
    let rows = run::<f64>(g, true).unwrap();
    assert!(matches(&rows, &run::<f64>(g, false).unwrap()));
    assert!(matches(
        &run::<f32>(g, true).unwrap(),
        &run::<f32>(g, false).unwrap()
    ));
    for (entry, rule) in rows.iter().zip(RULES) {
        let reference = g.solve(rule).unwrap();
        assert_eq!(entry.best, reference.best);
        assert_eq!(entry.mode, reference.mode);
        for (x, y) in [
            (&entry.values, &reference.values),
            (&entry.q, &reference.q),
            (&entry.policy, &reference.policy),
        ] {
            for (&v, &w) in x.iter().zip(y) {
                assert!((v - w).abs() <= 4e-14 * (1. + w.abs()), "{v} {w}");
            }
        }
    }
}

#[test]
fn wide_ties() {
    for n in [1, 2, 31, 32, 33, 64, 65, 129, 2049] {
        let mut scores = vec![-2.; n];
        let first = (n - 1).min(31);
        scores[first] = 5.;
        scores[n - 1] = 5.;
        let g = fixture(&scores, 1.);
        check(&g);
        let [prior, max, forward] = run::<f64>(&g, true).unwrap();
        assert_eq!(prior.mode[0], 0);
        assert_eq!(max.best[0], first as isize);
        assert_eq!(forward.mode[0], first as isize);
    }
}

#[test]
fn shared_children_and_skipped_levels() {
    let g = Graph::parse(
        "3 5 6 8
0 2 3 5
3 0.25 1 2
2 0.125 0.5 4
1 0 1 6
-1 1 1 6
3 1 1 6
1 3
2 4
1 5
1 6
1 7
3 8
1 -1 -1 2
2 0 0.5 2
4 1 0.25 4
1 2 -1 3
1 1 1 2
1 -1 0 4
1 0 1 3
1 0 1 4",
    )
    .unwrap();
    check(&g);
    let [p, m, f] = run::<f64>(&g, true).unwrap();
    assert_eq!(p.values[2], 2.);
    assert_eq!(m.values[2], 3.);
    assert!(f.values[2] > 2. && f.values[2] < 3.);
    assert!((p.q[0] - 6. / 7.).abs() <= f64::EPSILON);
    assert_eq!(m.q[2], 4.);
}

#[test]
fn leaves_and_constants() {
    let g = Graph::parse("1 2 0 0\n0 2\n-0 1 1 0\n8 1 2 0").unwrap();
    check(&g);
    let g = fixture(&[0.1; 257], 1.);
    check(&g);
    let [p, _, f] = run::<f64>(&g, true).unwrap();
    assert_eq!(p, f);
    assert_eq!(p.values[0], 0.1);
}

#[test]
fn computed_ties_and_tiny_tails() {
    let g = fixture(&[1., 1. + 1e-8, -120.], 1.);
    let f = run::<f32>(&g, false).unwrap();
    let d = run::<f64>(&g, true).unwrap();
    assert_eq!(d[1].best[0], 1);
    assert_eq!(f[1].best[0], 0);
    assert!(d[2].policy[2] > 0.);
    assert_eq!(f[2].policy[2], 0.);
    assert_eq!(
        run::<f64>(&fixture(&[-1000., 1.], 1.), true).unwrap()[2].policy[0],
        0.
    );
}

#[test]
fn rejected_projection_and_gap_overflow() {
    for (p, m) in [(1e-40, 0.), (1e-300, 0.), (1., 1. - 1e-10)] {
        let g = Graph::new(
            &[0, 1, 2],
            &[(2., m, 1., 2), (1., 1., 1., 2)],
            &[(p, 1), (1., 2)],
            &[(1., 2., 0., 1), (1., 3., 0., 1)],
        )
        .unwrap();
        assert!(run::<f32>(&g, true).is_err());
        run::<f64>(&g, true).unwrap();
    }
    let g = fixture(&[1e308, -1e308], 1e308);
    assert!(run::<f32>(&g, true).is_err());
    let f = run::<f64>(&g, true).unwrap();
    assert!((f[2].policy[0] - 1. / (1. + (-2_f64).exp())).abs() < 1e-15);
    assert!(run::<f64>(&fixture(&[1e308, -1e308], 1.), true).is_err());
}

#[test]
fn invalid_workspace_and_dimensions() {
    let g = fixture(&[1., 2.], 1.);
    let d = g.shape().unwrap();
    let mut report = run::<f64>(&g, true).unwrap();
    assert!(Buffers::<f64>::new(&d).unpack(&d, &mut report).is_err());
    report[0].mode[0] = 1;
    assert!(g.verify::<f64>(&report).is_err());
    for bad in [u32::MAX as usize, usize::MAX] {
        assert!(
            Shape {
                levels: vec![0, 1],
                s: bad,
                a: 0,
                e: 0
            }
            .check()
            .is_err()
        );
    }
}
