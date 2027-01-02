//! A bound on prediction calls may only split the global batches. Trees must not change.

use super::*;
use std::num::NonZeroUsize;

fn bound(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn node(state: usize, live: bool) -> Prediction<usize> {
    Prediction {
        state,
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![live.then_some(1.)],
    }
}

// Five live states with a single edge into a terminal.
fn stars() -> BatchedModel<usize> {
    BatchedModel::new((0..5).map(|i| node(i, true)).collect()).unwrap()
}

fn leaf(query: &Expansion<'_, usize>) -> Transition<usize> {
    Transition {
        child: node(9, false),
        reward: vec![*query.state as f64],
        discount: 1.,
    }
}

fn config() -> Config {
    Config {
        budget: 3,
        search_single_action: true,
        ..Config::default()
    }
}

#[test]
fn split_batches_keep_order_and_forests_for_any_number_of_workers() {
    let rows = states();
    // Enough roots for several workers, with or without the thread pool.
    let roots: Vec<_> = (0..11003)
        .map(|i| {
            let mut root = Root::new(i % 4);
            root.budget = Some((i % 7) as u32);
            root.seed = Some(i as u64 * 31 + 4);
            root
        })
        .collect();
    let config = Config {
        gumbel_scale: 0.4,
        search_single_action: true,
        ..Config::default()
    };
    let run = |workers: usize, limit: Option<usize>, cache: bool| {
        let mut model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect())
            .unwrap()
            .with_workers(bound(workers));
        assert_eq!(model.batch_limit(), None);
        if let Some(n) = limit {
            model = model.with_batch_limit(bound(n));
            assert_eq!(model.batch_limit(), Some(bound(n)));
        }
        let mut calls = Vec::new();
        let predict = |batch: &[Expansion<'_, Handle>], out: &mut TransitionBatch<Handle>| {
            assert!(out.is_empty());
            calls.push(
                batch
                    .iter()
                    .map(|q| (q.row, q.visit, q.state.0, q.action))
                    .collect::<Vec<_>>(),
            );
            out.extend(batch.iter().map(|q| expand(&rows, q)));
            Ok::<_, ()>(())
        };
        let forest = if cache {
            model.search_forest_cached(&roots, config, |s| s.0, predict)
        } else {
            model.search_forest(&roots, config, predict)
        }
        .unwrap();
        (forest, calls)
    };
    for cache in [false, true] {
        let (expected, full) = run(1, None, cache);
        for workers in [1, 4] {
            for limit in [2, 1000, usize::MAX] {
                let (forest, calls) = run(workers, Some(limit), cache);
                assert_eq!(forest.columns(), expected.columns());
                let split: Vec<_> = full
                    .iter()
                    .flat_map(|batch| batch.chunks(limit))
                    .map(<[_]>::to_vec)
                    .collect();
                assert_eq!(calls, split);
            }
        }
    }
}

#[test]
fn duplicates_are_removed_before_an_uneven_split() {
    let roots = [0, 1, 2, 0, 3, 4, 1].map(Root::new);
    let mut calls = Vec::new();
    let result = stars()
        .with_batch_limit(bound(2))
        .search_cached(
            &roots,
            config(),
            |s| *s,
            |batch, out| {
                calls.push(batch.iter().map(|q| (q.row, *q.state)).collect::<Vec<_>>());
                out.extend(batch.iter().map(leaf));
                Ok::<_, ()>(())
            },
        )
        .unwrap();
    assert_eq!(
        calls,
        [vec![(0, 0), (1, 1)], vec![(2, 2), (4, 3)], vec![(5, 4)]]
    );
    let expected = stars()
        .search(&roots, config(), |batch, out| {
            out.extend(batch.iter().map(leaf));
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(result, expected);
}

#[test]
fn an_error_in_a_late_part_discards_the_search_and_keeps_the_model() {
    let model = stars().with_batch_limit(bound(2));
    let roots = [0, 1, 2, 3, 4].map(Root::new);
    let failures = [
        CallbackError::Model("late"),
        CallbackError::Count {
            expected: 1,
            received: 0,
        },
        CallbackError::Count {
            expected: 1,
            received: 2,
        },
        CallbackError::Search(Error::Transition { row: 4 }),
    ];
    for cache in [false, true] {
        for (case, expected) in failures.iter().enumerate() {
            let mut calls = 0;
            let predict = |batch: &[Expansion<'_, usize>], out: &mut TransitionBatch<usize>| {
                calls += 1;
                if calls < 3 {
                    out.extend(batch.iter().map(leaf));
                    return Ok(());
                }
                match case {
                    0 => return Err("late"),
                    1 => {}
                    2 => out.extend(batch.iter().chain(batch).map(leaf)),
                    _ => {
                        let mut reply = leaf(&batch[0]);
                        reply.reward.clear();
                        out.push(reply);
                    }
                }
                Ok(())
            };
            let result = if cache {
                model.search_cached(&roots, config(), |s| *s, predict)
            } else {
                model.search(&roots, config(), predict)
            };
            assert_eq!(result.as_ref(), Err(expected));
            assert_eq!(calls, 3);
        }
    }
    let predict = |batch: &[Expansion<'_, usize>], out: &mut TransitionBatch<usize>| {
        out.extend(batch.iter().map(leaf));
        Ok::<_, ()>(())
    };
    assert_eq!(
        model.search(&roots, config(), predict),
        stars().search(&roots, config(), predict)
    );
}

#[test]
fn surplus_replies_cannot_make_up_for_an_earlier_part() {
    let mut calls = 0;
    let result = stars().with_batch_limit(bound(2)).search(
        &[0, 1, 2, 3].map(Root::new),
        config(),
        |batch, out| {
            calls += 1;
            let count = if calls == 1 { 1 } else { 3 };
            out.extend(batch.iter().cycle().take(count).map(leaf));
            Ok::<_, ()>(())
        },
    );
    assert_eq!(
        result,
        Err(CallbackError::Count {
            expected: 2,
            received: 1
        })
    );
    assert_eq!(calls, 1);
}

#[test]
fn materialize_uses_the_smaller_bound() {
    let rows = states();
    let start = || {
        BatchedModel::new(vec![prediction(&rows, 0)])
            .unwrap()
            .with_chance()
    };
    let run = |model: BatchedModel<Handle>, limit: usize| {
        let mut calls = Vec::new();
        let table = model
            .materialize(
                4,
                bound(limit),
                |s| s.0,
                |batch, out| {
                    calls.push(batch.iter().map(|q| (q.row, q.action)).collect::<Vec<_>>());
                    out.extend(batch.iter().map(|q| expand(&rows, q)));
                    Ok::<_, ()>(())
                },
            )
            .unwrap();
        let result = table.search(&[Root::new(0)], Config::default()).unwrap();
        (result, calls)
    };
    for (cap, limit) in [(3, 256), (3, 2), (1, 3), (256, 3)] {
        let bounded = run(start().with_batch_limit(bound(cap)), limit);
        assert!(bounded.1.iter().all(|call| call.len() <= cap.min(limit)));
        assert_eq!(bounded, run(start(), cap.min(limit)));
    }
}

#[test]
fn splitting_a_skewed_tree_block_keeps_requests_roots_and_error_indices() {
    let rows = states();
    let table = Table::new(&rows).unwrap();
    let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect())
        .unwrap()
        .with_workers(bound(4))
        .with_batch_limit(bound(6));
    let mut roots = vec![Root::new(0); 71];
    for (i, root) in roots.iter_mut().enumerate() {
        root.budget = Some(if i == 15 || i == 42 { 257 } else { 2 });
        root.seed = (i % 4 == 0).then_some(i as u64);
    }
    let cfg = Config {
        budget: 257,
        seed: 503,
        gumbel_scale: 0.5,
        ..Config::default()
    };
    let mut first = vec![];
    let forest = model
        .search_forest(&roots, cfg, |queries, out| {
            for q in queries {
                if q.visit == 0 {
                    first.push(q.row);
                }
                out.push(expand(&rows, q));
            }
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(first, (0..roots.len()).collect::<Vec<_>>());
    assert_eq!(
        forest.columns(),
        &table.search_columns(&roots, cfg, 4).unwrap()
    );
    assert_eq!(
        forest.columns(),
        &table.search_columns(&roots, cfg, 1).unwrap()
    );
    // Two large trees and 69 small ones. Padding everything up to
    // 258 nodes would need over a megabyte.
    assert!(forest.tree_bytes() < 128 * 1024);
    let error = model
        .search(&roots, cfg, |queries, out| {
            for q in queries {
                let mut answer = expand(&rows, q);
                if q.row == 44 {
                    answer.discount = f64::NAN;
                }
                out.push(answer);
            }
            Ok::<_, ()>(())
        })
        .unwrap_err();
    assert_eq!(error, CallbackError::Search(Error::Transition { row: 44 }));
}

#[test]
fn uncached_live_states_stop_at_the_last_expandable_level() {
    use std::rc::Rc;
    let token = Rc::new(());
    let live = || Prediction {
        state: Rc::clone(&token),
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![Some(1.); 65],
    };
    let model = BatchedModel::new(vec![live()]).unwrap();
    let base = Rc::strong_count(&token);
    for (depth, parents) in [(1, 0), (2, 4)] {
        let mut peak = 0;
        let mut calls = 0;
        let cfg = Config {
            budget: 800,
            max_depth: Some(depth),
            root: Some(RootPolicy::Halving { candidates: 4 }),
            ..Config::default()
        };
        model
            .search_columns(&[Root::new(0)], cfg, |batch, out| {
                calls += 1;
                peak = peak.max(Rc::strong_count(&token));
                out.extend(batch.iter().map(|_| Transition {
                    child: live(),
                    reward: vec![0.],
                    discount: 1.,
                }));
                Ok::<_, std::convert::Infallible>(())
            })
            .unwrap();
        assert!(calls > parents);
        assert_eq!(peak, base + parents);
        assert_eq!(Rc::strong_count(&token), base);
    }
}
