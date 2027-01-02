//! Compare direct packing with materializing each scalar reward in a separate vector.

use super::*;
use crate::{Edge, F32Table, State, Table};
use arbolearn::rl::mdp::Branch;
use std::time::Instant;

fn allocated(model: &FiniteModel) -> Result<Table, Error> {
    let mut states = Vec::with_capacity(model.nodes().len());
    for node in model.nodes() {
        let mut actions = vec![None; model.width()];
        for edge in &node.edges {
            *actions.get_mut(edge.action).ok_or(Error::Dimensions)? = Some(Edge {
                prior: edge.prior,
                child: edge.next,
                reward: vec![edge.reward],
                discount: edge.discount,
            });
        }
        states.push(State {
            player: 0,
            chance: node.chance,
            value: vec![node.value],
            actions,
        });
    }
    Table::new(&states)
}

fn task(states: usize, width: usize) -> Mdp {
    let rows = (0..states)
        .map(|s| {
            let stochastic = (0..width)
                .map(|i| Branch::new(1. / width as f64, (s + i + 1) % states, i as f64 - 2.))
                .collect::<Vec<_>>();
            vec![
                Vec::new(),
                stochastic.clone(),
                Vec::new(),
                vec![Branch::new(1., states, s as f64)],
                stochastic,
                Vec::new(),
            ]
        })
        .chain([vec![vec![]; 6]])
        .collect();
    Mdp::new(0, rows).unwrap()
}

fn fixture(states: usize, width: usize) -> FiniteModel {
    let task = task(states, width);
    let values: Vec<_> = (0..=states).map(|s| s as f64 * 0.5).collect();
    FiniteModel::new(&task, 0.875, Some(&values)).unwrap()
}

#[test]
fn sparse_moves_and_wide_outcomes_match_the_explicit_table() {
    for width in [1, 2, 4, 8, 32] {
        let model = fixture(9, width);
        for model in [model.clone(), model.center_chance().unwrap()] {
            let old = allocated(&model).unwrap();
            let new = Table::from_finite(&model).unwrap();
            assert_eq!(new.states(), old.states());
            assert_eq!(new.players(), old.players());
            assert_eq!(new.actions(), old.actions());
            assert_eq!(new.stochastic, old.stochastic);
            assert_eq!(new.index, old.index);
            assert_eq!(new.data, old.data);
            assert_eq!(new.weights, old.weights);
            assert_eq!(new.values, old.values);
            let direct = F32Table::from_finite(&model).unwrap();
            let rounded = old.to_f32().unwrap();
            assert_eq!(direct.index, rounded.index);
            assert_eq!(direct.data, rounded.data);
            assert_eq!(direct.weights, rounded.weights);
            assert_eq!(direct.values, rounded.values);
        }
    }
}

#[test]
#[ignore = "paired release timing of a finite model conversion"]
fn compare_finite_packing() {
    let builders = [allocated, Table::from_finite];
    for width in [1, 4, 16] {
        let model = fixture(1024, width);
        let mut samples = [Vec::new(), Vec::new()];
        for turn in 0..26 {
            for i in [turn % 2, 1 - turn % 2] {
                let start = Instant::now();
                let table = std::hint::black_box(builders[i](&model).unwrap());
                let elapsed = start.elapsed();
                if turn >= 3 {
                    samples[i].push(elapsed);
                }
                assert_eq!(table.states(), model.nodes().len());
            }
        }
        let [rows, direct] = samples.map(|mut times| {
            times.sort_unstable();
            times[times.len() / 2]
        });
        println!(
            "outcomes={width} nodes={} rows={rows:?} direct={direct:?}",
            model.nodes().len()
        );
    }
}

#[test]
fn refreshing_decision_values_also_updates_the_afterstates_for_search() {
    use crate::{Config, Root};
    for width in [1, 4, 16] {
        let task = task(9, width);
        let mut model = FiniteModel::new(&task, 0.875, None).unwrap();
        let old = Table::from_finite(&model).unwrap();
        let estimates: Vec<_> = (0..=9).map(|s| s as f64 - 4.).collect();
        let values = model.update_values(&estimates).unwrap();
        let next = old.with_values(&values).unwrap();
        let rebuilt = Table::from_mdp(&task, 0.875, Some(&estimates)).unwrap();
        assert_eq!(next.values(), rebuilt.values());
        assert_eq!(next.values()[9], 0.);
        let roots: Vec<_> = (0..next.states()).map(Root::new).collect();
        let cfg = Config {
            budget: 12,
            ..Config::default()
        };
        assert_eq!(
            next.search(&roots, cfg).unwrap(),
            rebuilt.search(&roots, cfg).unwrap()
        );
        assert_ne!(old.values(), next.values());
    }
}

#[test]
#[ignore = "paired release timing including recomputation of all afterstates"]
fn compare_finite_packing_after_critic_updates() {
    for width in [1, 4, 16] {
        let task = task(1024, width);
        let mut model = FiniteModel::new(&task, 0.875, None).unwrap();
        let table = Table::from_finite(&model).unwrap();
        let estimates =
            [-0.25, 0.5].map(|scale| (0..=1024).map(|s| s as f64 * scale).collect::<Vec<_>>());
        let mut samples = [Vec::new(), Vec::new()];
        for turn in 0..28 {
            let values = &estimates[turn % 2];
            let mut reference = None;
            let first = (turn / 2) % 2;
            for i in [first, 1 - first] {
                let start = Instant::now();
                let next = std::hint::black_box(if i == 0 {
                    Table::from_mdp(&task, 0.875, Some(values)).unwrap()
                } else {
                    table
                        .with_values(&model.update_values(values).unwrap())
                        .unwrap()
                });
                let elapsed = start.elapsed();
                if turn >= 4 {
                    samples[i].push(elapsed);
                }
                if let Some(expected) = &reference {
                    assert_eq!(next.values(), expected);
                } else {
                    reference = Some(next.values().to_vec());
                }
            }
        }
        let [full, update] = samples.map(|mut times| {
            times.sort_unstable();
            (times[11] + times[12]) / 2
        });
        println!("refresh outcomes={width} rebuild={full:?} update={update:?}");
    }
}

#[test]
fn feeding_tree_targets_back_preserves_frozen_transitions_and_matches_fresh_tables() {
    use crate::{Config, Root};
    use arbolearn::{rl::control::EpsilonGreedy, root::TrainingTargets};
    for width in [2, 9] {
        let mut model = fixture(4, width).center_chance().unwrap();
        let original = Table::from_finite(&model).unwrap();
        let roots = [0, 1, 2, 3].map(Root::new);
        let cfg = Config {
            budget: 13,
            max_depth: Some(3),
            ..Config::default()
        };
        let mut active = original.clone();
        for epsilon in [0.1, 0., 1.] {
            let labels = active
                .search(&roots, cfg)
                .unwrap()
                .into_iter()
                .map(TrainingTargets::<usize>::try_from)
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            model
                .update_targets(
                    labels.iter().enumerate(),
                    EpsilonGreedy::new(epsilon).unwrap(),
                )
                .unwrap();
            let updated = active.with_finite_predictions(&model).unwrap();
            let rebuilt = Table::from_finite(&model).unwrap();
            let single = active.to_f32().unwrap().with_compensated_backups();
            let changed = single.with_finite_predictions(&model).unwrap();
            let compact = rebuilt.to_f32().unwrap().with_compensated_backups();
            assert!(changed.compensated);
            assert_eq!(changed.weights, compact.weights);
            assert_eq!(changed.values(), compact.values());
            assert!(std::sync::Arc::ptr_eq(&single.index, &changed.index));
            assert!(std::sync::Arc::ptr_eq(&single.data, &changed.data));
            assert_eq!(
                changed.search(&roots, cfg).unwrap(),
                compact.search(&roots, cfg).unwrap()
            );
            #[cfg(feature = "cuda")]
            assert_eq!(
                single
                    .cuda(0)
                    .with_finite_predictions(&model)
                    .unwrap()
                    .search(&roots, cfg)
                    .unwrap(),
                compact.cuda(0).search(&roots, cfg).unwrap()
            );
            assert_eq!(updated.weights, rebuilt.weights);
            assert_eq!(updated.values, rebuilt.values);
            assert!(std::sync::Arc::ptr_eq(&original.data, &updated.data));
            assert!(std::sync::Arc::ptr_eq(&original.index, &updated.index));
            let expected = rebuilt.search(&roots, cfg).unwrap();
            assert_eq!(updated.search(&roots, cfg).unwrap(), expected);
            #[cfg(feature = "cuda")]
            assert_eq!(
                active
                    .cuda(0)
                    .with_finite_predictions(&model)
                    .unwrap()
                    .search(&roots, cfg)
                    .unwrap(),
                rebuilt.cuda(0).search(&roots, cfg).unwrap()
            );
            active = updated;
        }
    }
}

#[test]
fn a_different_state_layout_cannot_replace_predictions() {
    let graph = fixture(3, 2);
    let mut table = Table::from_finite(&graph).unwrap();
    assert_eq!(
        table.with_finite_predictions(&fixture(4, 2)).unwrap_err(),
        Error::Dimensions
    );
    for i in [0, 1, 5] {
        let mut bad = table.clone();
        let w = &mut std::sync::Arc::make_mut(&mut bad.weights)[i];
        *w = if *w < 0. { 0. } else { -1. };
        assert_eq!(
            bad.with_finite_predictions(&graph).unwrap_err(),
            Error::Model { state: 0 }
        );
    }
    std::sync::Arc::make_mut(&mut table.index)[1] = 1;
    assert_eq!(
        table.with_finite_predictions(&graph).unwrap_err(),
        Error::Model { state: 0 }
    );
}
