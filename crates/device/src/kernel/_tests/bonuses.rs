//! Compare exploration bonuses at the finite limits of both tree precisions.

use super::*;

pub(super) fn equal_arms(rule: impl Fn(f64) -> Rule) {
    let world = [State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions: (0..4)
            .map(|_| {
                Some(Edge {
                    prior: 1.,
                    child: 0,
                    reward: vec![0.],
                    discount: 0.,
                })
            })
            .collect(),
    }];
    let roots = [Root::new(0)];
    let config = |c| Config {
        budget: 12,
        max_depth: Some(1),
        rule: rule(c),
        root: Some(RootPolicy::Interior),
        ..Config::default()
    };
    let f64 = Table::new(&world).unwrap();
    let f32 = crate::F32Table::new(&world).unwrap();
    assert_eq!(
        f64.search(&roots, config(f64::MAX)).unwrap()[0].visits,
        vec![3; 4]
    );
    assert_eq!(
        f32.search(&roots, config(f64::from(f32::MAX))).unwrap()[0].visits,
        vec![3; 4]
    );
    #[cfg(feature = "cuda")]
    {
        assert_eq!(
            f64.cuda(0).search(&roots, config(f64::MAX)).unwrap()[0].visits,
            vec![3; 4]
        );
        assert_eq!(
            f32.cuda(0)
                .search(&roots, config(f64::from(f32::MAX)))
                .unwrap()[0]
                .visits,
            vec![3; 4]
        );
    }
}
