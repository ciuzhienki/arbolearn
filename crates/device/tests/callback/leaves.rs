//! Equal bootstrap predictions can diverge on the next value refresh.
use super::{BatchedModel, Config, Expansion, Prediction, Root, TransitionBatch};
use arbolearn_device::MaterializeError;
use std::num::NonZeroUsize;

fn row(id: usize, open: bool) -> Prediction<usize> {
    Prediction {
        state: id,
        player: 0,
        chance: false,
        value: vec![0.],
        priors: vec![open.then_some(1.); 3],
    }
}

fn predict(batch: &[Expansion<'_, usize>], replies: &mut TransitionBatch<usize>) -> Result<(), ()> {
    for item in batch {
        assert_eq!(*item.state, 0);
        // Key zero denotes both the root and a time limit reached at the same location.
        replies.push_slices(item.action % 2, 0, false, &[0.], [None; 3], &[1.], 0.5);
    }
    Ok(())
}

#[test]
fn equal_cutoffs_can_receive_different_values_without_expanding_the_leaves() {
    let model = BatchedModel::new(vec![row(0, true)]).unwrap();
    let folded = model
        .materialize(2, NonZeroUsize::MIN, |&x| x, predict)
        .unwrap();
    assert_eq!(folded.states(), 2);
    let model = model.with_leaf_keys();
    assert!(matches!(
        model.materialize(2, NonZeroUsize::MIN, |&x| x, predict),
        Err(MaterializeError::Limit { max_states: 2 })
    ));
    let roots = [Root::new(0)];
    let config = Config {
        budget: 3,
        max_depth: Some(1),
        gumbel_scale: 0.,
        ..Config::default()
    };
    let expected = folded.search_columns(&roots, config, 1).unwrap();
    for bound in [1, 2, 16] {
        let limit = NonZeroUsize::new(bound).unwrap();
        let table = model.materialize(3, limit, |&x| x, predict).unwrap();
        let compact = model.materialize_f32(3, limit, |&x| x, predict).unwrap();
        assert_eq!(table.states(), 3);
        assert_eq!(compact.states(), table.states());
        assert_eq!(
            table.search_columns(&roots, config, 1).unwrap().qvalues,
            expected.qvalues
        );
        let corrected = table.with_values(&[0., 4., -4.]).unwrap();
        let narrow = compact.with_values(&[0., 4., -4.]).unwrap();
        let q = corrected.search_columns(&roots, config, 1).unwrap().qvalues;
        assert_eq!(q, [3., -1., 3.]);
        assert_eq!(
            narrow.search_columns(&roots, config, 1).unwrap().qvalues,
            [3., -1., 3.]
        );
        assert_eq!(table.values(), [0.; 3]);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(
                corrected
                    .cuda(0)
                    .search_columns(&roots, config)
                    .unwrap()
                    .qvalues,
                q
            );
            assert_eq!(
                narrow
                    .cuda(0)
                    .search_columns(&roots, config)
                    .unwrap()
                    .qvalues,
                [3., -1., 3.]
            );
        }
    }
}

#[test]
fn keyed_initial_leaves_keep_their_indices_and_detect_conflicts() {
    let model = BatchedModel::new(vec![
        row(0, true),
        row(0, false),
        row(1, false),
        row(1, false),
    ])
    .unwrap()
    .with_leaf_keys();
    let table = model
        .materialize(4, NonZeroUsize::MIN, |&x| x, predict)
        .unwrap();
    assert_eq!(table.states(), 4);
    let conflict = model.materialize_f32(
        4,
        NonZeroUsize::MIN,
        |&x| x,
        |batch, out| {
            for request in batch {
                out.push_slices(request.action % 2, 0, false, &[1.], [None; 3], &[1.], 0.);
            }
            Ok::<_, ()>(())
        },
    );
    assert!(matches!(
        conflict,
        Err(MaterializeError::Conflict { state: 1 })
    ));
    // A failed attempt must leave the initial observations unchanged.
    assert_eq!(
        model
            .materialize_f32(4, NonZeroUsize::MIN, |&x| x, predict)
            .unwrap()
            .states(),
        4
    );
}
