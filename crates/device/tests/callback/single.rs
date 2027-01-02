//! Float tree storage with non-clone state handles and a finite callback cache.

use super::*;
use std::num::NonZeroUsize;

#[test]
fn callbacks_keep_masked_roots_cached_edges_and_all_player_coordinates() {
    let rows = states();
    let mut roots: Vec<_> = (0..77).map(|i| Root::new(i % 4)).collect();
    for (i, r) in roots.iter_mut().enumerate() {
        r.budget = Some((i * 7 % 52) as u32);
        r.seed = Some(i as u64);
    }
    for i in [0, 4, 32, 72] {
        roots[i].exclude.push(0);
    }
    let predict = |entries: &[Expansion<'_, Handle>], reply: &mut TransitionBatch<Handle>| {
        assert!(entries.len() <= 7);
        for e in entries {
            reply.push(expand(&rows, e));
        }
        Ok::<_, ()>(())
    };
    let wide = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect())
        .unwrap()
        .with_batch_limit(NonZeroUsize::new(7).unwrap());
    let table = Table::new(&rows)
        .unwrap()
        .to_f32()
        .unwrap()
        .with_compensated_backups();
    let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect())
        .unwrap()
        .with_batch_limit(NonZeroUsize::new(7).unwrap())
        .into_f32()
        .unwrap()
        .with_compensated_backups()
        .with_workers(NonZeroUsize::new(4).unwrap());
    for max_depth in [Some(1), Some(3), None] {
        let config = Config {
            max_depth,
            trace_decay: 0.715,
            gumbel_scale: 0.35,
            ..Config::default()
        };
        let expected = table.search_columns(&roots, config, 3).unwrap();
        assert_eq!(
            model.search_columns(&roots, config, predict).unwrap(),
            expected
        );
        assert_eq!(
            model
                .search_columns_cached(&roots, config, |x| x.0, predict)
                .unwrap(),
            expected
        );
        let forest = model
            .search_forest_cached(&roots, config, |x| x.0, predict)
            .unwrap();
        assert_eq!(forest.columns(), &expected);
        // Compare storage for the same callback blocks. A table may use
        // shorter blocks with different per-block maximum budgets.
        let base = wide
            .search_forest_cached(&roots, config, |x| x.0, predict)
            .unwrap();
        if max_depth == Some(1) {
            assert_eq!(forest.tree_bytes(), base.tree_bytes());
        } else {
            assert!(forest.tree_bytes() < base.tree_bytes());
        }
    }
}

#[test]
fn a_finite_but_unrepresentable_cached_reply_reports_its_origin() {
    let rows = states();
    let mut roots = vec![Root::new(3); 81];
    roots[68] = Root::new(0);
    roots[70] = Root::new(0);
    let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect())
        .unwrap()
        .into_f32()
        .unwrap();
    let result = model.search_actions_cached(
        &roots,
        Config::default(),
        |x| x.0,
        |queries, out| {
            for entry in queries {
                let mut bad = expand(&rows, entry);
                bad.reward[1] = f64::MAX;
                out.push(bad);
            }
            Ok::<_, ()>(())
        },
    );
    assert_eq!(
        result,
        Err(CallbackError::Search(Error::Transition { row: 68 }))
    );
}
