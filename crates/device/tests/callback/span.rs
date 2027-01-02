//! Move every interior action one slot to the right. The new gap disables
//! prefix pruning, but the legal ordering and all observations stay fixed.

use super::*;
use arbolearn::root::{Rule as Target, TreeRule};

fn chain(width: usize, count: usize, shift: usize) -> Vec<State> {
    (0..=4)
        .map(|depth| {
            let chance = depth == 2;
            let mut actions = vec![None; width];
            let (start, len) = match depth {
                0 => (0, 4),
                4 => (0, 0),
                _ => (shift, count),
            };
            for (i, slot) in actions.iter_mut().skip(start).take(len).enumerate() {
                // Preserving the difference between absent and legal
                // zero-prior actions matters for UCT and replay.
                let prior = if i == 1 { 0. } else { (1 + i % 3) as f64 };
                *slot = Some(Edge {
                    child: depth + 1,
                    prior,
                    reward: vec![(i % 5) as f64 - 1., (i % 7) as f64 - 4.],
                    discount: 0.75,
                });
            }
            State {
                player: depth % 2,
                chance,
                value: vec![1.25, -2.75],
                actions,
            }
        })
        .collect()
}

#[test]
fn legal_prefix_and_shifted_support_give_identical_search_and_replay() {
    let roots = [5, 41, 132].map(|budget| {
        let mut root = Root::new(0);
        root.budget = Some(budget);
        root.seed = Some(708 + u64::from(budget));
        root.exclude = vec![2];
        root
    });
    for (width, count) in [
        (17, 1),
        (17, 2),
        (17, 3),
        (17, 7),
        (17, 8),
        (17, 9),
        (17, 16),
        (65, 32),
        (65, 33),
        (65, 64),
        (130, 128),
        (130, 129),
    ] {
        let compact = chain(width, count, 0);
        let shifted = chain(width, count, 1);
        let gap = Table::new(&shifted).unwrap();
        let prefix = Table::new(&compact).unwrap();
        let model = BatchedModel::new(vec![prediction(&compact, 0)])
            .unwrap()
            .with_chance();
        for rule in [
            Rule::Tracking,
            Rule::Uct { c: 1. },
            Rule::Puct { c: 1.3, fpu: 0.2 },
        ] {
            let config = Config {
                rule,
                budget: 132,
                gumbel_scale: 0.4,
                ..Config::default()
            };
            let mut reference = gap.search_forest(&roots, config, 1).unwrap();
            let mut table = prefix.search_forest(&roots, config, 1).unwrap();
            let mut callbacks = model
                .search_forest(&roots, config, |batch, out| {
                    out.extend(batch.iter().map(|query| expand(&compact, query)));
                    Ok::<_, ()>(())
                })
                .unwrap();
            let mut mapped = model
                .search_forest_cached(
                    &roots,
                    config,
                    |state| state.0,
                    |batch, out| {
                        out.extend(batch.iter().map(|query| expand(&shifted, query)));
                        Ok::<_, ()>(())
                    },
                )
                .unwrap();
            for actual in [&mut table, &mut callbacks, &mut mapped] {
                assert_eq!(
                    actual.columns(),
                    reference.columns(),
                    "{width} {count} {rule:?}"
                );
                for target in [Target::Visits, Target::GREEDY] {
                    for keep_prediction in [false, true] {
                        let replay = TreeRule {
                            keep_prediction,
                            ..target.into()
                        };
                        for player in 0..2 {
                            assert_eq!(
                                actual.revalue(player, replay).unwrap(),
                                reference.revalue(player, replay).unwrap(),
                                "{width} {count} {rule:?} {replay:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
