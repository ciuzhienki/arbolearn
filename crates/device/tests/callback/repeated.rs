//! The first occurrence of a repeated state need not be its state index,
//! nor does it have to be in the first worker block.
use super::*;

fn repeated() -> Vec<Root> {
    (0..300)
        .map(|i| Root::new([3, 2, 1, 0][(i / 53) % 4]))
        .collect()
}

#[test]
fn deterministic_results_match_independent_trees_with_and_without_sharing() {
    let rows = states();
    let table = Table::new(&rows).unwrap();
    let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect()).unwrap();
    let solve = |entries: &[Expansion<'_, Handle>], out: &mut TransitionBatch<Handle>| {
        out.extend(entries.iter().map(|q| expand(&rows, q)));
        Ok::<_, ()>(())
    };
    for variant in 0..4 {
        let mut roots = repeated();
        let config = Config {
            budget: 19,
            gumbel_scale: if variant == 1 { 1. } else { 0. },
            trace_decay: 0.72,
            ..Default::default()
        };
        if variant == 2 {
            roots[200].exclude.push(0);
        }
        if variant == 3 {
            roots[201].budget = Some(1);
        }
        let mut distinct = roots.clone();
        for r in &mut distinct {
            r.budget.get_or_insert(config.budget);
        }
        // Explicit budgets force an independent visit loop per row.
        let expected = table.search_columns(&distinct, config, 3).unwrap();
        let nested = table.search_parallel(&distinct, config, 3).unwrap();
        assert_eq!(table.search_columns(&roots, config, 4).unwrap(), expected);
        assert_eq!(table.search(&roots, config).unwrap(), nested);
        assert_eq!(
            table.search_actions(&roots, config, 2).unwrap(),
            expected.action
        );
        assert_eq!(
            table.search_forest(&roots, config, 3).unwrap().columns(),
            &expected
        );
        let key = |x: &Handle| x.0;
        assert_eq!(
            model
                .search_columns_cached(&roots, config, key, solve)
                .unwrap(),
            expected
        );
        assert_eq!(
            model
                .search_actions_cached(&roots, config, key, solve)
                .unwrap(),
            expected.action
        );
        assert_eq!(
            model.search_cached(&roots, config, key, solve).unwrap(),
            nested
        );
        assert_eq!(
            model
                .search_forest_cached(&roots, config, key, solve)
                .unwrap()
                .columns(),
            &expected
        );
        let single = table.to_f32().unwrap().with_compensated_backups();
        let small = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect())
            .unwrap()
            .into_f32()
            .unwrap()
            .with_compensated_backups();
        let expected = single.search_columns(&distinct, config, 3).unwrap();
        assert_eq!(single.search_columns(&roots, config, 1).unwrap(), expected);
        assert_eq!(
            small
                .search_columns_cached(&roots, config, key, solve)
                .unwrap(),
            expected
        );
    }
}

#[test]
fn shared_queries_and_failures_refer_to_the_original_rows() {
    let rows = states();
    let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect()).unwrap();
    let roots = repeated();
    let config = Config {
        budget: 1,
        ..Default::default()
    };
    for bad_width in [true, false] {
        let mut seen = Vec::new();
        let result = model.search_cached(
            &roots,
            config,
            |x| x.0,
            |entries, out| {
                for q in entries {
                    seen.push((q.row, q.state.0));
                    let mut reply = expand(&rows, q);
                    if q.state.0 == 0 {
                        if bad_width {
                            reply.reward.pop();
                        } else {
                            reply.discount = f64::NAN;
                        }
                    }
                    out.push(reply);
                }
                Ok::<_, ()>(())
            },
        );
        assert_eq!(seen, [(53, 2), (106, 1), (159, 0)]);
        assert!(matches!(
            result,
            Err(CallbackError::Search(Error::Transition { row: 159 }))
        ));
    }
    let mut seen = Vec::new();
    model
        .search(&roots, config, |entries, out| {
            seen.extend(entries.iter().map(|q| q.row));
            out.extend(entries.iter().map(|q| expand(&rows, q)));
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(
        seen,
        roots
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.state != 3).then_some(i))
            .collect::<Vec<_>>()
    );
    let mut bad = roots;
    bad[201].state = 4;
    let result = Table::new(&rows).unwrap().search(&bad, config);
    assert_eq!(result, Err(Error::Root { row: 201 }));
}

#[test]
fn compact_blocks_preserve_request_order_splits_and_numerical_errors() {
    use std::num::NonZeroUsize;
    let states = 67;
    let ids = (0..states).map(|i| (i * 37 + 2) % states);
    let roots: Vec<_> = ids.flat_map(|id| vec![Root::new(id); 3]).collect();
    let mut independent = roots.clone();
    for r in &mut independent {
        r.budget = Some(u32::MAX);
    }
    let prediction = |state| Prediction {
        state,
        player: 0,
        chance: false,
        value: vec![0.3],
        priors: vec![Some(0.32), Some(0.68)],
    };
    let bad = roots[3 * 58].state;
    let key = |s: &usize| *s;
    for workers in [1, 4] {
        let model = BatchedModel::new((0..states).map(prediction).collect())
            .unwrap()
            .with_workers(NonZeroUsize::new(workers).unwrap())
            .with_batch_limit(NonZeroUsize::new(11).unwrap());
        for config in [
            Config {
                budget: 6,
                rule: Rule::Uct { c: 1.2 },
                root: Some(RootPolicy::Interior),
                max_depth: Some(3),
                ..Default::default()
            },
            Config {
                budget: 6,
                rule: Rule::Puct { c: 1.5, fpu: 0.1 },
                max_depth: Some(1),
                reconsider: true,
                ..Default::default()
            },
        ] {
            let run = |starts: &[Root], fault| {
                let mut parts = Vec::new();
                let result = model.search_columns_cached(starts, config, key, |queries, out| {
                    let mut part = Vec::new();
                    for q in queries {
                        part.push((q.row, q.visit, *q.state, q.action));
                        let broken = bad == *q.state;
                        // Only a root can reach the faulty edge. Otherwise an
                        // earlier row could also overflow through a descendant.
                        let child = (*q.state + q.action + 1) % states;
                        let mut reply = Transition {
                            child: prediction(if child == bad { 0 } else { child }),
                            reward: vec![q.action as f64],
                            discount: 0.75,
                        };
                        if broken && fault == 1 {
                            reply.discount = f64::NAN;
                        }
                        if broken && fault == 2 {
                            reply.reward[0] = f64::MAX;
                            reply.child.value[0] = f64::MAX;
                        }
                        out.push(reply);
                    }
                    parts.push(part);
                    Ok::<_, ()>(())
                });
                (result, parts)
            };
            let (rows, actual) = run(&roots, 0);
            let (reference, expected) = run(&independent, 0);
            assert_eq!(rows.unwrap(), reference.unwrap());
            assert_eq!(actual, expected);
            assert!(actual.iter().flatten().any(|q| q.0 == 174 && q.2 == bad));
            for fault in [1, 2] {
                let error = match fault {
                    1 => Error::Transition { row: 174 },
                    _ => Error::Numerical { row: 174 },
                };
                for starts in [&roots, &independent] {
                    let actual = run(starts, fault).0.unwrap_err();
                    assert!(
                        matches!(&actual, CallbackError::Search(e) if *e == error),
                        "expected {error:?}, got {actual:?} for {config:?}"
                    );
                }
            }
        }
    }
}
