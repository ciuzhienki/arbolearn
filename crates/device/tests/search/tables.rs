//! Tables that exercise scheduling, masks, delayed elimination, and overflow.

use arbolearn_device::{Edge, State, Table};

pub(super) fn model(chance: bool) -> Table {
    let states = (0..12)
        .map(|i| State {
            player: i % 2,
            chance: chance && i % 3 == 1,
            value: vec![i as f64 * 0.25, (12 - i) as f64 * 0.25],
            actions: (0..4)
                .map(|a| {
                    (i > 0 && (i != 2 || a == 1)).then(|| Edge {
                        prior: (a + 1) as f64,
                        child: (i * 3 + a) % 12,
                        reward: vec![a as f64 * 0.25, -0.25],
                        discount: 0.75,
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    Table::new(&states).unwrap()
}

pub(super) fn bandit(width: usize) -> Table {
    let rows = (0..2)
        .map(|i| State {
            player: 0,
            chance: false,
            value: vec![0.0],
            actions: (0..width)
                .map(|a| {
                    (i == 0).then(|| Edge {
                        prior: 1.0 + (a % 4) as f64,
                        child: 1,
                        reward: vec![(a as f64 - 3.0) / 8.0],
                        discount: 1.0,
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    Table::new(&rows).unwrap()
}

pub(super) fn tied() -> Table {
    let edge = |prior, child| {
        Some(Edge {
            prior,
            child,
            reward: vec![0.],
            discount: 1.,
        })
    };
    let state = |value, actions| State {
        player: 0,
        chance: false,
        value: vec![value],
        actions,
    };
    let row = |value| state(value, vec![edge(1., 4), None, None]);
    Table::new(&[
        state(
            0.,
            vec![edge(1., 1), edge((-2.8_f64).exp(), 2), edge(1., 3)],
        ),
        row(1.),
        row(0.5),
        row(0.),
        state(0., vec![None; 3]),
    ])
    .unwrap()
}

pub(super) fn cycle(peak: f64) -> Table {
    let branch = State {
        player: 0,
        chance: false,
        value: vec![peak],
        actions: vec![
            Some(Edge {
                child: 0,
                prior: 0.5,
                reward: vec![peak],
                discount: 0.75,
            });
            2
        ],
    };
    let done = State {
        value: vec![0.],
        actions: vec![None; 2],
        ..branch.clone()
    };
    Table::new(&[branch, done]).unwrap()
}
