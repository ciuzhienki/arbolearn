//! Enumerating a finite callback once must preserve every legal transition and every root index.

use super::*;
use arbolearn_device::MaterializeError;
use std::{collections::BTreeSet, num::NonZeroUsize};

fn key(state: &Handle) -> usize {
    assert_ne!(state.0, 3, "terminals need no identity");
    state.0
}

#[test]
fn cycles_chance_and_duplicate_starts_match_the_handwritten_table() {
    let rows = states();
    let expected = Table::new(&rows).unwrap();
    let starts = [2, 0, 2, 3];
    let model = BatchedModel::new(starts.map(|id| prediction(&rows, id)).into())
        .unwrap()
        .with_chance();
    let mut roots = (0..35).map(|i| Root::new(i % 4)).collect::<Vec<_>>();
    for (i, root) in roots.iter_mut().enumerate() {
        root.seed = Some((i * 17) as u64);
        root.budget = Some((i * 7) as u32);
        if i % 5 == 0 {
            root.exclude.push(1);
        }
    }
    let mut source = roots.clone();
    for r in &mut source {
        r.state = starts[r.state];
    }
    for limit in [1, 3, 256] {
        let mut seen = BTreeSet::new();
        let built = model
            .materialize(
                5,
                NonZeroUsize::new(limit).unwrap(),
                key,
                |requests, replies| {
                    assert!(!requests.is_empty() && requests.len() <= limit);
                    for q in requests {
                        assert_eq!(q.visit, 0);
                        assert!(seen.insert((q.row, q.state.0, q.action)));
                        replies.push(expand(&rows, q));
                    }
                    Ok::<_, ()>(())
                },
            )
            .unwrap();
        assert_eq!(
            (built.states(), built.actions(), built.players()),
            (5, 3, 2)
        );
        assert_eq!(
            seen,
            BTreeSet::from([
                (0, 2, 1),
                (0, 2, 2),
                (1, 0, 0),
                (1, 0, 1),
                (1, 0, 2),
                (4, 1, 0),
                (4, 1, 2)
            ])
        );
        let mut compact_seen = BTreeSet::new();
        let compact = model
            .materialize_f32(
                5,
                NonZeroUsize::new(limit).unwrap(),
                key,
                |requests, replies| {
                    assert!(!requests.is_empty() && requests.len() <= limit);
                    for q in requests {
                        assert_eq!(q.visit, 0);
                        assert!(compact_seen.insert((q.row, q.state.0, q.action)));
                        replies.push(expand(&rows, q));
                    }
                    Ok::<_, ()>(())
                },
            )
            .unwrap();
        assert_eq!(seen, compact_seen);
        let converted = built.to_f32().unwrap();
        assert_eq!(compact.states(), converted.states());
        assert_eq!(compact.values(), converted.values());
        for decay in [0., 0.75, 1.] {
            let config = Config {
                budget: 64,
                search_single_action: true,
                trace_decay: decay,
                gumbel_scale: 0.3,
                ..Default::default()
            };
            assert_eq!(
                compact.search_parallel(&roots, config, 3).unwrap(),
                converted.search(&roots, config).unwrap()
            );
            let reference = expected.search(&source, config).unwrap();
            assert_eq!(built.search_parallel(&roots, config, 3).unwrap(), reference);
            let direct = model
                .search_cached(&roots, config, key, |batch, out| {
                    out.extend(batch.iter().map(|q| expand(&rows, q)));
                    Ok::<_, ()>(())
                })
                .unwrap();
            assert_eq!(direct, reference);
            #[cfg(feature = "cuda")]
            for (a, b) in built
                .cuda(0)
                .search(&roots, config)
                .unwrap()
                .iter()
                .zip(reference)
            {
                assert_eq!(a.action, b.action);
                assert_eq!(a.visits, b.visits);
                for (x, y) in a.qvalues.iter().flatten().zip(b.qvalues.iter().flatten()) {
                    assert!((x - y).abs() < 1e-11);
                }
            }
        }
    }
}

#[test]
fn conflicts_limits_bad_predictions_and_failure_leave_the_callback_reusable() {
    use MaterializeError::{Conflict, Expansion as Failed, Limit};
    let rows = states();
    let initial = || BatchedModel::new(vec![prediction(&rows, 0)]).unwrap();
    let model = initial().with_chance();
    let n = NonZeroUsize::MIN;
    let respond = |batch: &[Expansion<'_, Handle>], out: &mut TransitionBatch<Handle>| {
        out.extend(batch.iter().map(|q| expand(&rows, q)));
        Ok::<_, ()>(())
    };
    for max_states in 0..4 {
        assert_eq!(
            model.materialize(max_states, n, key, respond).unwrap_err(),
            Limit { max_states }
        );
    }
    assert_eq!(
        model.materialize(4, n, |_| 0, respond).unwrap_err(),
        Conflict { state: 0 }
    );
    let repeated = BatchedModel::new(vec![prediction(&rows, 0), prediction(&rows, 2)]).unwrap();
    assert_eq!(
        repeated
            .materialize(4, n, |_| 1, |_, _| Err("should fail before expansion"))
            .unwrap_err(),
        Conflict { state: 0 }
    );
    assert_eq!(
        model
            .materialize(4, n, key, |_, _| Err("interrupted"))
            .unwrap_err(),
        Failed(CallbackError::Model("interrupted"))
    );
    assert_eq!(
        model
            .materialize(4, n, key, |_, _| Ok::<_, ()>(()))
            .unwrap_err(),
        Failed(CallbackError::Count {
            expected: 1,
            received: 0
        })
    );
    let invalid = Failed(CallbackError::Search(Error::Transition { row: 0 }));
    assert_eq!(
        initial().materialize(4, n, key, respond).unwrap_err(),
        invalid
    );
    for case in 0..8 {
        let bad = model.materialize(4, n, key, |batch, out| {
            let mut r = expand(&rows, &batch[0]);
            match case {
                0 => r.child.priors[2] = Some(-1.),
                1 => r.child.player = 2,
                2 => r.child.value[1] = f64::INFINITY,
                3 => r.child.priors = vec![Some(0.); 3],
                4 => r.reward[0] = f64::NAN,
                5 => r.discount = 1.1,
                6 => r.reward.clear(),
                _ => r.child.priors.clear(),
            }
            out.push(r);
            Ok::<_, ()>(())
        });
        assert_eq!(bad.unwrap_err(), invalid);
    }
    assert_eq!(model.materialize(4, n, key, respond).unwrap().states(), 4);
}

#[test]
fn unbounded_models_stop_before_expanding_the_extra_state() {
    let prediction = |i| Prediction {
        state: Handle(i),
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![Some(0.)],
    };
    let model = BatchedModel::new(vec![prediction(0)]).unwrap();
    let mut calls = 0;
    let run = model.materialize(
        64,
        NonZeroUsize::MAX,
        |s| s.0,
        |batch, out| {
            calls += 1;
            assert_eq!(batch.len(), 1);
            out.push(Transition {
                child: prediction(batch[0].state.0 + 1),
                reward: vec![1.],
                discount: 0.99,
            });
            Ok::<_, ()>(())
        },
    );
    assert_eq!(run.unwrap_err(), MaterializeError::Limit { max_states: 64 });
    assert_eq!(calls, 64);
}

#[test]
fn long_chains_only_retain_children_with_outstanding_slots() {
    use std::rc::Rc;
    let count = Rc::new(());
    let state = |i: usize| Prediction {
        state: (i, Rc::clone(&count)),
        player: 0,
        chance: false,
        value: vec![i as f64],
        priors: if i == 96 {
            vec![None; 4]
        } else {
            vec![Some(1.), None, Some(0.), None]
        },
    };
    let model = BatchedModel::new(vec![state(0)]).unwrap();
    for chunk in [1, 2] {
        let table = model
            .materialize(
                97,
                NonZeroUsize::new(chunk).unwrap(),
                |s| s.0,
                |batch, out| {
                    // Owner, initial prediction, one parent, and possibly the child of an earlier slot.
                    assert!(Rc::strong_count(&count) <= 4);
                    for q in batch {
                        assert_eq!(q.state.0, q.row);
                        out.push(Transition {
                            child: state(q.state.0 + 1),
                            reward: vec![1.],
                            discount: 0.99,
                        });
                    }
                    Ok::<_, ()>(())
                },
            )
            .unwrap();
        assert_eq!(table.states(), 97);
        assert_eq!(Rc::strong_count(&count), 2);
    }
}

#[test]
fn retained_cyclic_trees_match_across_cache_slots_and_worker_blocks() {
    use arbolearn::root::Rule as Read;
    let rows = states();
    let workers = NonZeroUsize::new(4).unwrap();
    let model = BatchedModel::new(vec![prediction(&rows, 0), prediction(&rows, 2)])
        .unwrap()
        .with_chance()
        .with_workers(workers);
    let roots: Vec<_> = (0..101)
        .map(|i| {
            let mut root = Root::new(i % 2);
            root.budget = Some((2 + i % 50) as u32);
            root.seed = Some((i * 17) as u64);
            if i % 5 == 0 {
                root.exclude.push(1);
            }
            root
        })
        .collect();
    let config = Config {
        budget: 64,
        trace_decay: 0.75,
        gumbel_scale: 0.3,
        search_single_action: true,
        ..Default::default()
    };
    let mut seen = BTreeSet::new();
    let mut cached = model
        .search_forest_cached(&roots, config, key, |batch, out| {
            for q in batch {
                assert!(seen.insert((q.state.0, q.action)));
                out.push(expand(&rows, q));
            }
            Ok::<_, ()>(())
        })
        .unwrap();
    let mut direct = model
        .search_forest(&roots, config, |batch, out| {
            out.extend(batch.iter().map(|q| expand(&rows, q)));
            Ok::<_, ()>(())
        })
        .unwrap();
    let mut reference = model
        .materialize(4, workers, key, |qs, out| {
            out.extend(qs.iter().map(|q| expand(&rows, q)));
            Ok::<_, ()>(())
        })
        .unwrap()
        .search_forest(&roots, config, 3)
        .unwrap();
    drop(model);
    assert_eq!(direct.columns(), cached.columns());
    assert_eq!(reference.columns(), cached.columns());
    for rule in [Read::Visits, Read::Boltzmann(0.25), Read::GREEDY] {
        for player in 0..2 {
            let expected = reference.revalue(player, rule).unwrap();
            assert_eq!(direct.revalue(player, rule).unwrap(), expected);
            assert_eq!(cached.revalue_parallel(player, rule, 4).unwrap(), expected);
        }
    }
}

#[test]
fn compact_discovery_keeps_full_precision_for_keys_and_terminal_identity() {
    let node = |state, value, prior| Prediction {
        state,
        player: 0,
        chance: false,
        value: vec![value],
        priors: vec![prior; 2],
    };
    let start = node(0, 1., Some(1.));
    let model = BatchedModel::new(vec![start.clone()]).unwrap();
    let close = 1. + f64::EPSILON;
    assert_eq!(close as f32, 1.);
    let mut adjacent = start.clone();
    adjacent.priors = vec![Some(1.), Some(1. + 1e-9)];
    for child in [node(0, close, Some(1.)), adjacent] {
        let conflict = model.materialize_f32(
            3,
            NonZeroUsize::MIN,
            |&s| s,
            |_, replies| {
                replies.push(Transition {
                    child: child.clone(),
                    reward: vec![0.],
                    discount: 1.,
                });
                Ok::<_, ()>(())
            },
        );
        assert_eq!(
            conflict.unwrap_err(),
            MaterializeError::Conflict { state: 0 }
        );
    }

    // Two distinct terminal predictions may round to the same value. Keep
    // their indices and the limit check in sync with ordinary enumeration.
    let run = |max| {
        model.materialize_f32(
            max,
            NonZeroUsize::MIN,
            |&s| s,
            |qs, out| {
                for q in qs {
                    out.push(Transition {
                        child: node(0, if q.action == 0 { 1. } else { close }, None),
                        reward: vec![0.],
                        discount: 0.,
                    });
                }
                Ok::<_, ()>(())
            },
        )
    };
    assert_eq!(
        run(2).unwrap_err(),
        MaterializeError::Limit { max_states: 2 }
    );
    let compact = run(3).unwrap();
    assert_eq!(compact.states(), 3);
    assert_eq!(compact.values(), [1.; 3]);
}

#[test]
fn compact_conversion_rejects_overflow_and_lost_support_without_poisoning_the_source() {
    let node = |state, value, priors| Prediction {
        state,
        player: 0,
        chance: false,
        value: vec![value],
        priors,
    };
    let model = BatchedModel::new(vec![node(0, 1., vec![Some(1.), None])]).unwrap();
    let build = |reward, value, small| {
        model.materialize_f32(
            2,
            NonZeroUsize::MIN,
            |&s| s,
            |qs, out| {
                for _ in qs {
                    out.push(Transition {
                        child: node(1, value, vec![Some(1.), Some(small)]),
                        reward: vec![reward],
                        discount: 0.5,
                    });
                }
                Ok::<_, ()>(())
            },
        )
    };
    for (result, state) in [
        (build(f64::MAX, 1., 1.), 0),
        (build(1., f64::MAX, 1.), 1),
        (build(1., 1., 1e-80), 1),
    ] {
        assert_eq!(
            result.unwrap_err(),
            MaterializeError::Expansion(CallbackError::Search(Error::Model { state }))
        );
    }
    let compact = build(0.1, 0.3, 0.).unwrap();
    assert_eq!(compact.values(), [1., 0.3]);
}

#[test]
fn discovery_and_root_packing_agree_on_extreme_weights_before_comparing_keys() {
    let node = |p| Prediction {
        state: (),
        player: 0,
        chance: false,
        value: vec![0.25],
        priors: vec![Some(p), None, Some(p)],
    };
    let model = BatchedModel::new(vec![node(1.)]).unwrap();
    let two = NonZeroUsize::new(2).unwrap();
    for weight in [0., f64::from_bits(1), f64::MAX] {
        let build = |batch: &[Expansion<'_, ()>], out: &mut TransitionBatch<()>| {
            for q in batch {
                out.push(Transition {
                    child: node(weight),
                    reward: vec![q.action as f64],
                    discount: 0.75,
                });
            }
            Ok::<_, ()>(())
        };
        let table = model.materialize(1, two, |_| (), build).unwrap();
        let compact = model.materialize_f32(1, two, |_| (), build).unwrap();
        let config = Config {
            budget: 9,
            ..Default::default()
        };
        let roots = [Root::new(0)];
        assert_eq!(
            table.to_f32().unwrap().search(&roots, config).unwrap(),
            compact.search(&roots, config).unwrap()
        );
    }

    // Validate both predictions before looking up the first child.
    let keys = std::cell::Cell::new(0);
    let failed = model.materialize_f32(
        1,
        two,
        |_| keys.set(keys.get() + 1),
        |_, out| {
            for p in [1., f64::NAN] {
                out.push(Transition {
                    child: node(p),
                    reward: vec![0.],
                    discount: 0.,
                });
            }
            Ok::<_, ()>(())
        },
    );
    assert_eq!(
        failed.unwrap_err(),
        MaterializeError::Expansion(CallbackError::Search(Error::Transition { row: 0 }))
    );
    assert_eq!(keys.get(), 1);
}
