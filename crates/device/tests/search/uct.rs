//! UCT allocation is independent of a zero prior. Targets must be able
//! to teach that move. Explicit prior search still obeys its support.
use super::*;

fn rows() -> Vec<State> {
    let edge = |prior, reward| {
        Some(Edge {
            child: 1,
            prior,
            reward: vec![reward, -reward],
            discount: 0.,
        })
    };
    vec![
        State {
            player: 0,
            chance: false,
            value: vec![0.; 2],
            actions: vec![edge(1., -1.), edge(9., 2.), edge(0., 4.), None],
        },
        State {
            player: 0,
            chance: false,
            value: vec![0.; 2],
            actions: vec![None; 4],
        },
    ]
}

fn roots() -> [Root; 5] {
    let mut roots = [0, 2, 3, 0, 3].map(|n| {
        let mut r = Root::new(0);
        r.budget = Some(n);
        r
    });
    for r in roots.iter_mut().skip(3) {
        r.exclude.push(1);
    }
    roots
}

fn check(out: &[arbolearn_device::Outcome]) {
    let [fresh, partial, full, masked, searched] = out else {
        unreachable!()
    };
    assert_eq!(fresh.action, Some(1));
    for &p in fresh.improved.iter().take(3) {
        assert!((p - 1. / 3.).abs() < 1e-6);
    }
    assert_eq!(fresh.improved.last(), Some(&0.));
    assert_eq!(partial.visits, [1, 1, 0, 0]);
    // (0 + 2 * mean(-1, 2)) / 3 for the missing action.
    for (&value, expected) in partial
        .qvalues
        .get(2)
        .unwrap()
        .iter()
        .zip([1. / 3., -1. / 3.])
    {
        assert!((value - expected).abs() < 1e-6);
    }
    assert_eq!(full.visits, [1, 1, 1, 0]);
    assert!(full.improved.get(2).unwrap() > &0.5);
    assert_eq!(masked.improved, [0.5, 0., 0.5, 0.]);
    assert_eq!(searched.improved.get(1), Some(&0.));
    assert!(searched.improved.get(2).unwrap() > &0.5);
}

#[test]
fn allocation_and_label_reference_are_distinct() {
    let table = Table::new(&rows()).unwrap();
    let single = arbolearn_device::F32Table::new(&rows()).unwrap();
    for transform in [Transform::Standardized, Transform::Gumbel] {
        let cfg = Config {
            budget: 3,
            rule: Rule::Uct { c: 2. },
            root: Some(RootPolicy::Interior),
            transform,
            ..Default::default()
        };
        let batch = roots();
        check(&table.search(&batch, cfg).unwrap());
        check(&single.search(&batch, cfg).unwrap());
        #[cfg(feature = "cuda")]
        check(&table.cuda(0).search(&batch, cfg).unwrap());
        let ranked = Config {
            root: Some(RootPolicy::Halving { candidates: 3 }),
            ..cfg
        };
        let found = table.search(&batch, ranked).unwrap();
        for row in found {
            assert_eq!(row.improved.get(2), Some(&0.));
        }
    }
}
