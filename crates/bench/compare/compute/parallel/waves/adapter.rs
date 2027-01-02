//! Convert the same rewards, probabilities and initial predictions once.
//! A game with an opponent uses two opposite utility coordinates.

use crate::layout::Table;
use arbolearn_device::{Config, Edge, Root, RootPolicy, Rule, State, Table as Packed, Transform};

pub fn pack(t: &Table) -> Packed {
    let duel = t.table[2 * t.edges..].contains(&1);
    let vector = |v| if duel { vec![v, -v] } else { vec![v] };
    let states = (0..t.edges / t.width)
        .map(|s| State {
            player: t.table[2 * t.edges + s] as usize,
            chance: false,
            value: vector(t.data[t.edges + s]),
            actions: (s * t.width..(s + 1) * t.width)
                .map(|e| {
                    Some(Edge {
                        prior: f64::from(t.table[t.edges + e]),
                        child: t.table[e] as usize,
                        reward: vector(t.data[e]),
                        discount: 1.,
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    Packed::new(&states).unwrap()
}

pub fn plan(starts: &[(u32, u32)], budget: usize) -> (Vec<Root>, Config) {
    let roots = starts.iter().map(|x| Root::new(x.0 as usize)).collect();
    let config = Config {
        budget: budget as u32,
        ..Config::default()
    };
    assert_eq!(config.root, Some(RootPolicy::HALVING));
    assert_eq!(config.rule, Rule::Tracking);
    assert_eq!(config.transform, Transform::Standardized);
    assert_eq!(config.gumbel_scale, 0.);
    (roots, config)
}
