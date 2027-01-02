use super::*;
use std::{num::NonZeroUsize, rc::Rc};

#[test]
fn a_global_callback_keeps_rows_seeds_and_budget_cuts_across_blocks() {
    let rows = states();
    let table = Table::new(&rows).unwrap();
    let mut roots: Vec<_> = (0..1031).map(|i| Root::new(i % 4)).collect();
    for (i, root) in roots.iter_mut().enumerate() {
        root.budget = Some(match i {
            0..32 => 0,
            32..64 => 1,
            144 => 191,
            _ => (i % 37) as u32,
        });
        if i % 5 == 0 {
            root.seed = Some(i as u64);
        }
        if i % 4 == 0 {
            root.exclude.push(1);
        }
    }
    let mut config = Config {
        budget: 191,
        gumbel_scale: 0.4,
        search_single_action: true,
        ..Config::default()
    };
    for depth in [None, Some(1), Some(3)] {
        config.max_depth = depth;
        let expected = table.search_columns(&roots, config, 3).unwrap();
        let mut plain = Vec::new();
        let mut cached = Vec::new();
        for count in [1, 2, 4] {
            let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect())
                .unwrap()
                .with_workers(NonZeroUsize::new(count).unwrap());
            for cache in [false, true] {
                let mut seen = Vec::new();
                let callback = |input: &[Expansion<'_, Handle>],
                                out: &mut TransitionBatch<Handle>| {
                    let batch = input
                        .iter()
                        .map(|q| (q.row, q.visit, q.state.0, q.action))
                        .collect::<Vec<_>>();
                    assert!(batch.windows(2).all(|b| b[0].0 < b[1].0));
                    assert!(!batch.is_empty());
                    seen.push(batch);
                    out.extend(input.iter().map(|q| expand(&rows, q)));
                    Ok::<_, ()>(())
                };
                let result = if cache {
                    model.search_columns_cached(&roots, config, |s| s.0, callback)
                } else {
                    model.search_columns(&roots, config, callback)
                };
                assert_eq!(result.unwrap(), expected);
                let reference = if cache { &mut cached } else { &mut plain };
                if count == 1 {
                    *reference = seen;
                } else {
                    assert_eq!(*reference, seen);
                }
            }
        }
    }
}

#[test]
fn thread_local_handles_and_predictor_stay_on_the_calling_thread() {
    let owner = std::thread::current().id();
    let initial = Rc::new(7);
    let calls = Rc::new(std::cell::Cell::new(0));
    let model = BatchedModel::new(vec![Prediction {
        state: initial.clone(),
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![Some(1.); 2],
    }])
    .unwrap()
    .with_workers(NonZeroUsize::new(4).unwrap());
    let roots = vec![Root::new(0); 17001];
    let answers = model
        .search(
            &roots,
            Config {
                budget: 11,
                ..Config::default()
            },
            |queries, out| {
                assert_eq!(owner, std::thread::current().id());
                calls.set(calls.get() + 1);
                for q in queries {
                    assert!(Rc::ptr_eq(q.state, &initial));
                    out.push_slices(q.state.clone(), 0, false, &[0.], [Some(1.); 2], &[1.], 0.5);
                }
                Ok::<_, ()>(())
            },
        )
        .unwrap();
    assert_eq!(calls.get(), 11);
    assert_eq!(answers.len(), 17001);
    assert_eq!(Rc::strong_count(&initial), 2);
}

#[test]
fn callback_failures_keep_the_first_global_row() {
    let rows = states();
    let model = BatchedModel::new(vec![prediction(&rows, 0)])
        .unwrap()
        .with_chance()
        .with_workers(NonZeroUsize::new(4).unwrap());
    let roots = vec![Root::new(0); 269];
    for width in [true, false] {
        let bad = model.search(
            &roots,
            Config {
                budget: 3,
                ..Config::default()
            },
            |queries, out| {
                for q in queries {
                    let mut reply = expand(&rows, q);
                    if [89, 161, 258].contains(&q.row) {
                        if width {
                            reply.reward.clear()
                        } else {
                            reply.discount = f64::NAN;
                        }
                    }
                    out.push(reply);
                }
                Ok::<_, ()>(())
            },
        );
        assert_eq!(
            bad,
            Err(CallbackError::Search(Error::Transition { row: 89 }))
        );
    }
}

#[test]
fn an_interrupted_prior_iterator_cannot_shift_cached_predictions() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let model = BatchedModel::new(vec![Prediction {
        state: 0,
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![Some(1.); 2],
    }])
    .unwrap();
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: 8,
        ..Config::default()
    };
    let interrupted = |queries: &[Expansion<'_, usize>], out: &mut TransitionBatch<usize>| {
        for q in queries {
            assert_eq!(*q.state, 0, "expanded a terminal");
            out.push_slices(1, 0, false, &[0.], [None; 2], &[0.], 1.);
        }
        // The callback catches an error in an extra row after it has already supplied the requested replies.
        let partial = (0..2).map(|i| {
            assert_eq!(i, 0, "interrupted iterator");
            Some(1.)
        });
        let result = catch_unwind(AssertUnwindSafe(|| {
            out.push_slices(2, 0, false, &[0.], partial, &[0.], 1.);
        }));
        assert!(result.is_err());
        Ok::<_, ()>(())
    };
    let rejected = Err(CallbackError::Search(Error::Dimensions));
    assert_eq!(
        model.search_cached(&roots, cfg, |s| *s, interrupted),
        rejected
    );
    assert_eq!(model.search(&roots, cfg, interrupted), rejected);
}
