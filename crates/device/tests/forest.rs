//! Revalue the explored tree independently of root choice, without further model calls.

use arbolearn::root::Rule;
use arbolearn_device::{Config, Edge, Error, Root, State, Table};

#[path = "forest/completion.rs"]
mod completion;

#[path = "forest/horizon.rs"]
mod horizon;

#[path = "forest/critic.rs"]
mod critic;

#[path = "forest/estimates.rs"]
mod estimates;

#[path = "forest/joint.rs"]
mod joint;

#[path = "forest/prior.rs"]
mod prior;

#[path = "forest/ranked.rs"]
mod ranked;

#[path = "forest/stored.rs"]
mod stored;

#[path = "forest/single.rs"]
mod single;

#[path = "forest/span.rs"]
mod span;

const RETURNS: [[f64; 2]; 4] = [[8., 4.], [-6., 7.], [2., 7.], [4., -1.]];
const INITIAL: [f64; 2] = [99., -18.];
const REWARD: [f64; 2] = [1., -1.];

fn table(chance: bool) -> Table {
    table_with_actor(chance, 0)
}

fn table_with_actor(chance: bool, root_player: usize) -> Table {
    let edge = |child, prior, reward: [f64; 2], discount| {
        Some(Edge {
            child,
            prior,
            reward: reward.to_vec(),
            discount,
        })
    };
    let mut states = vec![
        State {
            player: root_player,
            chance: false,
            value: vec![0.; 2],
            actions: vec![None, edge(1, 1., REWARD, 0.5), None, None],
        },
        State {
            player: 1,
            chance,
            value: INITIAL.to_vec(),
            actions: [1., 3., 1., 3.]
                .into_iter()
                .enumerate()
                .map(|(i, p)| edge(i + 2, p, [0.; 2], 1.))
                .collect(),
        },
    ];
    states.extend(RETURNS.map(|v| State {
        player: 0,
        chance: false,
        value: v.to_vec(),
        actions: vec![None; 4],
    }));
    Table::new(&states).unwrap()
}

fn config() -> Config {
    Config {
        budget: 48,
        search_single_action: true,
        rule: arbolearn_device::Rule::Uct { c: 3. },
        ..Config::default()
    }
}

#[test]
fn decision_rules_keep_their_own_player_and_the_original_tree() {
    let roots = (0..73)
        .map(|i| {
            let mut r = Root::new(0);
            r.budget = Some(12 + i % 35);
            r
        })
        .collect::<Vec<_>>();
    for trace_decay in [0., 0.5, 1.] {
        let config = Config {
            trace_decay,
            ..config()
        };
        let model = table(false);
        let actual = model.search_columns(&roots, config, 2).unwrap();
        let mut forest = model.search_forest(&roots, config, 4).unwrap();
        #[cfg(feature = "cuda")]
        let mut device = model.cuda(0).search_forest(&roots, config).unwrap();
        drop(model);
        assert!(forest.tree_bytes() > 0);
        assert_eq!(forest.columns(), &actual);
        for rule in [
            Rule::Visits,
            Rule::Argmax,
            Rule::GREEDY,
            Rule::Elite(1),
            Rule::Elite(2),
            Rule::Elite(3),
            Rule::Boltzmann(0.7),
            Rule::EpsilonGreedy(0.5),
            Rule::Visits,
        ] {
            for player in 0..2 {
                let first = forest.revalue_parallel(player, rule, 3).unwrap();
                assert_eq!(first, forest.revalue(player, rule).unwrap());
                let values = first.values(Rule::Visits, 1).unwrap();
                for (i, &v) in values.iter().enumerate() {
                    let mut targets = [0.; 2];
                    // A node's first visit uses INITIAL. Later visits reach one of the terminals.
                    let expected = if rule == Rule::Visits {
                        let n = actual.visits[4 * i + 1] as f64;
                        let q = actual.qvalues[8 * i + 2 + player];
                        (n * q - REWARD[player] - 0.5 * INITIAL[player]) / (n - 1.)
                    } else {
                        rule.write_vector_targets(
                            1,
                            &RETURNS,
                            None,
                            None,
                            &mut [0.; 4],
                            &mut targets,
                        )
                        .unwrap();
                        REWARD[player]
                            + 0.5
                                * ((1. - trace_decay) * INITIAL[player]
                                    + trace_decay * targets[player])
                    };
                    assert!(
                        (v - expected).abs() < 1e-11,
                        "{trace_decay} {i} {rule:?} {player} {v} {expected}"
                    );
                    assert_eq!(
                        &first.eligible[4 * i..4 * i + 4],
                        &[false, true, false, false]
                    );
                    assert_eq!(first.visits[4 * i + 1], actual.visits[4 * i + 1]);
                }
                #[cfg(feature = "cuda")]
                {
                    let mut stored = device.revalue(player, rule).unwrap();
                    for (gpu, cpu) in stored
                        .values(Rule::Visits)
                        .unwrap()
                        .into_iter()
                        .zip(&values)
                    {
                        assert!((gpu - cpu).abs() < 1e-11, "{gpu} {cpu} {rule:?}");
                    }
                }
            }
        }
        #[cfg(feature = "cuda")]
        {
            assert!(device.tree_bytes() > 0);
            assert_eq!(device.columns().unwrap().visits, actual.visits);
        }
        assert_eq!(forest.into_columns(), actual);
    }
}

#[test]
fn first_maximum_keeps_the_other_players_payoff_across_readouts() -> Result<(), Error> {
    let model = table(false);
    let rows = [Root::new(0)];
    let mut forest = model.search_forest(&rows, config(), 1)?;
    let original = forest.columns().clone();
    #[cfg(feature = "cuda")]
    let mut device = model.cuda(0).search_forest(&rows, config())?;
    // Player one ties at seven. Player zero gets -6 at the first maximum and 2 at the second. These values precede reward and discount.
    for (rule, other) in [
        (Rule::Argmax, -2.),
        (Rule::GREEDY, 0.),
        (Rule::Elite(1), 0.),
        (Rule::Argmax, -2.),
    ] {
        let target = forest.targets(rule, Rule::Argmax)?;
        assert_eq!(target.policy, [0., 1., 0., 0.]);
        assert_eq!(target.value, [other, 2.5]);
        assert_eq!(forest.columns(), &original);
        #[cfg(feature = "cuda")]
        assert_eq!(device.targets(rule, Rule::Argmax)?, target);
    }
    Ok(())
}

#[test]
fn chance_and_forced_moves_keep_covered_mass_and_original_predictions() {
    for (budget, depth) in [(1, None), (2, None), (48, None), (48, Some(1))] {
        let config = Config {
            budget,
            max_depth: depth,
            ..config()
        };
        let mut forest = table(true)
            .search_forest(&[Root::new(0)], config, 1)
            .unwrap();
        #[cfg(feature = "cuda")]
        let mut device = table(true)
            .cuda(0)
            .search_forest(&[Root::new(0)], config)
            .unwrap();
        for player in 0..2 {
            let v = if depth.is_some() || budget == 1 {
                INITIAL[player]
            } else if budget == 2 {
                RETURNS[1][player]
            } else {
                RETURNS
                    .iter()
                    .zip([1., 3., 1., 3.])
                    .map(|(v, w)| v[player] * w / 8.)
                    .sum()
            };
            // No interior decision has to accommodate the large elite count.
            let rule = Rule::Elite(99);
            let expected = [REWARD[player] + 0.5 * v];
            assert_eq!(
                forest
                    .revalue(player, rule)
                    .unwrap()
                    .values(Rule::Visits, 1)
                    .unwrap(),
                expected
            );
            #[cfg(feature = "cuda")]
            assert_eq!(
                device
                    .revalue(player, rule)
                    .unwrap()
                    .values(Rule::Visits)
                    .unwrap(),
                expected
            );
        }
    }
}

#[test]
fn reject_invalid_inputs_and_recover_without_another_search() {
    let model = table(false);
    let mut forest = model.search_forest(&[Root::new(0)], config(), 1).unwrap();
    let first = forest.revalue(1, Rule::GREEDY).unwrap();
    assert_eq!(
        forest.revalue(2, Rule::GREEDY).unwrap_err(),
        Error::Dimensions
    );
    assert_eq!(
        forest.revalue_parallel(1, Rule::Visits, 0).unwrap_err(),
        Error::Config
    );
    for rule in [
        Rule::Boltzmann(f64::NAN),
        Rule::Elite(0),
        Rule::Elite(5),
        Rule::Elite(usize::MAX),
    ] {
        assert_eq!(forest.revalue(0, rule).unwrap_err(), Error::Config);
    }
    assert_eq!(forest.revalue(1, Rule::GREEDY).unwrap(), first);
    let mut roots = vec![Root::new(0); 19];
    roots[11].budget = Some(0);
    let mut empty = model.search_forest(&roots, config(), 3).unwrap();
    assert_eq!(
        empty.revalue(0, Rule::Visits).unwrap_err(),
        Error::Root { row: 11 }
    );
    #[cfg(feature = "cuda")]
    {
        let mut gpu = model
            .cuda(0)
            .search_forest(&[Root::new(0)], config())
            .unwrap();
        let mut previous = gpu.revalue(1, Rule::GREEDY).unwrap();
        assert!(matches!(
            gpu.revalue(2, Rule::Visits),
            Err(Error::Dimensions)
        ));
        assert!(matches!(gpu.revalue(1, Rule::Elite(5)), Err(Error::Config)));
        let mut after = gpu.revalue(1, Rule::GREEDY).unwrap();
        drop(gpu);
        assert_eq!(
            previous.values(Rule::Visits).unwrap(),
            after.values(Rule::Visits).unwrap()
        );
        let mut empty = model.cuda(0).search_forest(&roots, config()).unwrap();
        assert!(matches!(
            empty.revalue(0, Rule::Visits),
            Err(Error::Root { row: 11 })
        ));
    }
}

fn wide(width: usize, player: usize, actions: Vec<Option<Edge>>, chance: Option<State>) -> Table {
    let mut initial = vec![None; width];
    initial[0] = Some(Edge {
        child: 1,
        prior: 1.,
        reward: vec![0.; 2],
        discount: 1.,
    });
    let mut rows = vec![
        State {
            player: 0,
            chance: false,
            value: vec![0.; 2],
            actions: initial,
        },
        State {
            player,
            chance: false,
            value: vec![0.; 2],
            actions,
        },
        State {
            player: 0,
            chance: false,
            value: vec![-0.; 2],
            actions: vec![None; width],
        },
    ];
    rows.extend(chance);
    Table::new(&rows).unwrap()
}

fn terminal([x, y]: [f64; 2]) -> Option<Edge> {
    Some(Edge {
        child: 2,
        prior: 1.,
        reward: vec![x, y],
        discount: 0.,
    })
}

#[test]
fn wide_elite_thresholds_keep_fractional_ties_across_zero() {
    const N: usize = 151;
    let values: Vec<_> = (0..N)
        .map(|i| {
            let j = i * 43 % N;
            let score = match j {
                0..=100 => (j + 1) as f64,
                101 | 102 => -0.,
                103..=105 => 0.,
                _ => 105. - j as f64,
            };
            [(j * j) as f64, score]
        })
        .collect();
    let table = wide(N, 1, values.iter().copied().map(terminal).collect(), None);
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: N as u32 + 1,
        ..config()
    };
    let mut trees = table.search_forest(&roots, cfg, 1).unwrap();
    #[cfg(feature = "cuda")]
    let mut device = table.cuda(0).search_forest(&roots, cfg).unwrap();
    for k in [1, 28, 65, 66, 88, 102, 103, 104, 105, 106, 107, 149, N] {
        let rule = Rule::Elite(k);
        let mut expected = [0.; 2];
        rule.write_vector_targets(1, &values, None, None, &mut [0.; N], &mut expected)
            .unwrap();
        for (player, want) in expected.into_iter().enumerate() {
            let got = trees.revalue(player, rule).unwrap().scores[0];
            assert!((got - want).abs() < 1e-9, "{k} {player} {got} {want}");
            #[cfg(feature = "cuda")]
            {
                let got = device
                    .revalue(player, rule)
                    .unwrap()
                    .values(Rule::Visits)
                    .unwrap()[0];
                assert!((got - want).abs() < 1e-9, "{k} {player} {got} {want}");
            }
        }
    }
}

#[test]
fn constant_returns_preserve_a_tie_for_the_acting_player() {
    // Rounding the last bit for player zero changes the other player's value from four to zero or eight.
    let widths = [true, false]
        .into_iter()
        .flat_map(|nature| [6, 7, 9, 10, 11, 15, 21, 23, 31].map(|n| (nature, n, 1., 1., 4.)));
    let near = [
        (false, 3, 7., 7., 4.),
        (false, 3, 7., 7f64.next_up(), 0.),
        (false, 3, 7f64.next_up(), 7., 8.),
        (true, 3, 7., 7f64.next_up(), 0.),
    ];
    for (nature, width, common, alternative, expected) in widths.chain(near) {
        let mut choices = vec![None; width];
        choices[0] = Some(Edge {
            child: 3,
            prior: 1.,
            reward: vec![0.; 2],
            discount: 1.,
        });
        choices[1] = terminal([alternative, 0.]);
        let chance = State {
            player: 0,
            chance: nature,
            value: vec![common, 8.],
            actions: vec![terminal([common, 8.]); width],
        };
        let table = wide(width, 0, choices, Some(chance));
        let roots = [Root::new(0)];
        let cfg = Config {
            budget: 128,
            ..config()
        };
        let mut forest = table.search_forest(&roots, cfg, 1).unwrap();
        assert_eq!(
            forest.revalue(1, Rule::GREEDY).unwrap().scores[0],
            expected,
            "width {width}, {common} vs {alternative}"
        );
        #[cfg(feature = "cuda")]
        assert_eq!(
            table
                .cuda(0)
                .search_forest(&roots, cfg)
                .unwrap()
                .revalue(1, Rule::GREEDY)
                .unwrap()
                .values(Rule::GREEDY)
                .unwrap(),
            [expected],
            "CUDA width {width}, {common} vs {alternative}"
        );
    }
}

#[test]
fn a_shared_report_outlives_the_forest_and_keeps_only_immutable_results() {
    let mut forest = table(false)
        .search_forest(&[Root::new(0), Root::new(1)], config(), 2)
        .unwrap();
    let before = forest.shared_columns();
    let expected = before.as_ref().clone();
    assert!(std::ptr::eq(forest.columns(), before.as_ref()));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for _ in 0..16 {
                assert_eq!(*before, expected);
            }
        });
        forest
            .targets_parallel(Rule::GREEDY, Rule::Visits, 2)
            .unwrap();
    });
    assert!(std::sync::Arc::ptr_eq(&before, &forest.shared_columns()));
    let mut owned = forest.into_columns();
    assert_eq!(owned, expected);
    owned.visits.fill(0);
    assert_eq!(*before, expected);
    assert_ne!(*before, owned);
}
