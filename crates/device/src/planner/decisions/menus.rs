//! Sparse action lists must preserve selection, randomness and allocation limits.

use super::*;

#[test]
fn sparse_menus_keep_the_same_candidates_draws_and_predictions() {
    use crate::{Edge, State, plan::Plan, table::cpu::Cpu};

    fn check<F: Cpu>(table: &PackedTable<F>) {
        let mut slots: Vec<_> = (0..table.actions())
            .filter(|&a| !matches!(a, 1 | 6))
            .collect();
        slots.reverse();
        let full = Discrete::new(0, slots);
        for gumbel_scale in [0., f64::EPSILON, 0.875] {
            let config = Config {
                budget: 37,
                gumbel_scale,
                ..Config::default()
            };
            let options = Decisions {
                config,
                target: Target::Improved,
                play: Play::Recommended,
            };
            let mut roots = Vec::new();
            for row in 0..4 {
                let rng = Rng::new(99 + row as u64);
                let root = options.root(table, row, 0, &full, &rng).unwrap();
                assert!(root.exclude.is_empty());
                assert_eq!(
                    root.seed,
                    (gumbel_scale > 0.).then(|| rng.clone().next_u64() ^ config.seed)
                );
                roots.push(root);
            }

            // The previous planner excluded every slot absent from the observation.
            let mut old = roots.clone();
            for r in &mut old {
                r.exclude = vec![1, 6];
            }
            let direct = Plan::new(table, &roots, config).unwrap();
            let masked = Plan::new(table, &old, config).unwrap();
            assert_eq!(direct.params, masked.params);
            let (shared, prior) = masked.reals.split_at(direct.reals.len());
            let bits = |v: &f64| v.to_bits();
            assert!(shared.iter().map(bits).eq(direct.reals.iter().map(bits)));
            assert!(
                prior.iter().map(bits).eq(table
                    .priors(0)
                    .flat_map(|v| std::iter::repeat_n(v.to_bits(), roots.len())))
            );
            assert_eq!(
                table.search(&roots, config).unwrap(),
                table.search(&old, config).unwrap()
            );

            for (missing, excluded) in [(2, [1, 2, 6]), (31, [1, 6, 31]), (39, [1, 6, 39])] {
                let mut subset = full.clone();
                subset.actions.retain(|&slot| slot != missing);
                let restricted = options.root(table, 1, 0, &subset, &Rng::new(100)).unwrap();
                assert_eq!(restricted.exclude, excluded);
            }
            let mut duplicate = full.clone();
            duplicate.actions.pop();
            duplicate.actions.push(3);
            assert!(matches!(
                options.root(table, 3, 0, &duplicate, &Rng::new(1)),
                Err(Error::Root { row: 3 })
            ));

            // Omitting even one legal zero must retain the caller's mask.
            let mut strict = full.clone();
            strict.actions.retain(|&a| a != 4);
            let restricted = options.root(table, 2, 0, &strict, &Rng::new(101)).unwrap();
            assert_eq!(restricted.exclude, [1, 4, 6]);
            old[2] = restricted.clone();
            roots[2] = restricted;
            assert_eq!(
                table.search(&roots, config).unwrap(),
                table.search(&old, config).unwrap()
            );
        }
    }

    // A tie spans the shortlist boundary. One prior stands out only in double precision. A smaller positive weight survives both.
    let state = State {
        player: 0,
        chance: false,
        value: vec![0.5],
        actions: (0..40)
            .map(|a| {
                (!matches!(a, 1 | 6)).then(|| Edge {
                    child: 0,
                    discount: 0.95,
                    reward: vec![f64::from(a) / 40.],
                    prior: match a {
                        2 => -0.,
                        4 => 0.,
                        31 => 1. + f64::EPSILON,
                        39 => 2f64.powi(-130),
                        _ => 1.,
                    },
                })
            })
            .collect(),
    };
    let table = Table::new(&[state]).unwrap();
    check(&table);
    let single = table.to_f32().unwrap();
    check(&single);
    check(&single.with_compensated_backups());
}

#[test]
fn sparse_menus_preserve_large_block_checks_without_allocating_a_tree() {
    use crate::{Edge, State};

    let edge = || {
        Some(Edge {
            child: 0,
            discount: 1.,
            reward: vec![0.],
            prior: 1.,
        })
    };
    let state = |right| State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions: vec![edge(), None, right],
    };
    let mut table = Table::new(&[state(edge()), state(None)]).unwrap();
    let options = Decisions {
        config: Config {
            budget: 150_000_000,
            ..Config::default()
        },
        target: Target::Improved,
        play: Play::Recommended,
    };
    // Without this mask, two repeated rows could be reduced to one.
    let obs = Discrete::new(0, vec![2, 0]);
    let root = options.root(&table, 0, 0, &obs, &Rng::new(0)).unwrap();
    assert_eq!(root.exclude, [1]);
    assert!(matches!(
        crate::plan::Plan::new(&table, &[root.clone(), root], options.config),
        Err(Error::Dimensions)
    ));
    let small = Decisions {
        config: Config::default(),
        ..options
    };
    assert!(
        small
            .root(&table, 0, 0, &obs, &Rng::new(0))
            .unwrap()
            .exclude
            .is_empty()
    );
    // A single exclusion keeps the whole batch out of compaction.
    let single = Discrete::new(1, vec![0]);
    let rng = Rng::new(0);
    let one = small.root(&table, 1, 1, &single, &rng).unwrap();
    assert_eq!(one.exclude, [1, 2]);
    let shallow = Decisions {
        config: Config {
            max_depth: Some(1),
            budget: 2,
            ..small.config
        },
        ..small
    };
    assert_eq!(shallow.root(&table, 0, 0, &obs, &rng).unwrap().exclude, [1]);
    // Eight active rows of 65,536 parents each would exceed the hidden
    // state index range at this width. Only build roots here.
    table.state_bytes = 4096 * size_of::<f64>();
    let hidden = Decisions {
        config: Config {
            budget: 65_535,
            ..small.config
        },
        ..small
    };
    assert_eq!(hidden.root(&table, 0, 0, &obs, &rng).unwrap().exclude, [1]);
    for slots in [vec![0, 0], vec![1], vec![3], vec![]] {
        let invalid = Discrete::new(0, slots);
        assert!(matches!(
            small.root(&table, 7, 0, &invalid, &Rng::new(1)),
            Err(Error::Root { row: 7 })
        ));
    }
}
