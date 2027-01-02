//! A batched CubeCL predictor with the same expansion key as a host model.

use arbolearn_device::{
    BatchedModel, CallbackError, Config, Error, Expansion, Prediction, Root, Transition,
    TransitionBatch, cuda::CudaExpansion, rollout,
};
use cubecl::prelude::*;
use std::num::NonZeroUsize;

#[path = "cuda/live.rs"]
mod live;
#[path = "cuda/typed.rs"]
mod typed;

#[cube]
fn score(seed: u32, row: usize, visit: u32, action: u32) -> f64 {
    let stream = rollout::stream(seed, row, visit);
    let (word, _) = rollout::word(stream);
    ((word % 7u32 + action) as f64 - 3.) * 0.125
}

#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
fn infer(
    seed: u32,
    offset: u32,
    state: &[f64],
    actions: &[u32],
    visits: &[u32],
    child: &mut [f64],
    actor: &mut [u32],
    discount: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) {
    let row = ABSOLUTE_POS;
    if row < actions.len() {
        if actions[row] < 2 {
            let remaining = state[row] - 1.;
            child[row] = remaining;
            actor[row] = if remaining == 2. { 1u32 } else { 0u32 };
            discount[row] = 0.5;
            reward[row] = score(seed, offset as usize + row, visits[row], actions[row]);
            value[row] = remaining;
            if remaining > 0. {
                prior[2 * row] = 1.;
                prior[2 * row + 1] = 3.;
            }
        } else {
            // A deliberately broken reply to an inactive row must be ignored.
            discount[row] = -1.;
        }
    }
}

fn gpu(b: &CudaExpansion<'_>) -> Result<(), &'static str> {
    let (n, width) = b.state.shape();
    assert_eq!(width, 1);
    assert_eq!(b.prior.shape(), (n, 2));
    assert_eq!(b.reward.shape(), (n, 1));
    // SAFETY: All argument types agree, each buffer is bound exactly
    // once, and this kernel runs on the stream supplied by the search.
    unsafe {
        infer::launch(
            b.client,
            CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
            CubeDim::new(b.client, 64),
            b.rollout_seed,
            b.offset as u32,
            b.state.arg(),
            b.action.arg(),
            b.visit.arg(),
            b.child.arg(),
            b.actor.arg(),
            b.discount.arg(),
            b.reward.arg(),
            b.value.arg(),
            b.prior.arg(),
        );
    }
    Ok(())
}

fn start(steps: f64) -> Prediction {
    Prediction {
        state: vec![steps],
        player: 0,
        chance: steps == 2.,
        value: vec![steps],
        priors: if steps > 0. {
            vec![Some(1.), Some(3.)]
        } else {
            vec![None; 2]
        },
    }
}

fn cpu(
    requests: &[Expansion<'_, Vec<f64>>],
    out: &mut TransitionBatch<Vec<f64>>,
) -> Result<(), ()> {
    for q in requests {
        out.push(Transition {
            child: start(q.state[0] - 1.),
            discount: 0.5,
            reward: vec![score(q.rollout_seed, q.row, q.visit, q.action as u32)],
        });
    }
    Ok(())
}

fn model() -> BatchedModel<Vec<f64>> {
    BatchedModel::new([1., 4., 0.].map(start).to_vec())
        .unwrap()
        .with_chance()
}

fn roots() -> Vec<Root> {
    (0..139)
        .map(|i| Root {
            budget: Some((i % 16) as u32),
            ..Root::new(i % 3)
        })
        .collect()
}

#[test]
fn batched_cuda_reuses_trees_with_no_intermediate_host_reads() {
    let host = model();
    let device = host.cuda(0).unwrap();
    let roots = roots();
    for max_depth in [Some(1), Some(2), None] {
        let config = Config {
            rollout_seed: 109,
            budget: 14,
            max_depth,
            ..Config::default()
        };
        let mut batch = device.prepare(&roots, config).unwrap();
        let expected = match max_depth {
            Some(1) => 2,
            Some(2) => 6,
            _ => 14,
        };
        assert_eq!(batch.rounds(), expected);
        let reference = host.search_columns(&roots, config, cpu).unwrap();
        let mut calls = 0;
        let actual = batch
            .run_columns(|b| {
                calls += 1;
                gpu(b)
            })
            .unwrap();
        assert_eq!(calls, batch.rounds());
        assert_eq!(actual.visits, reference.visits);
        assert_eq!(actual.qvalues, reference.qvalues);
        assert_eq!(actual.action, reference.action);
        assert_eq!(batch.run_actions(gpu).unwrap(), actual.action);
        let decisions = batch.submit_actions(gpu).unwrap();
        assert_eq!(decisions.words().shape(), (roots.len(), 1));
        assert_eq!(decisions.actions(), 2);
        // The pending column must not alias either the search report
        // or a subsequent extraction, even when the next round fails.
        let invalid = batch.submit_actions(|_| Ok::<_, ()>(())).unwrap();
        let forest = batch.into_forest(gpu).unwrap();
        let retained = forest.submit_actions();
        assert_eq!(forest.columns().unwrap(), actual);
        assert!(matches!(invalid.read(), Err(Error::Transition { .. })));
        assert_eq!(retained.read().unwrap(), actual.action);
        let codes = decisions.into_matrix().unwrap();
        let words = actual
            .action
            .iter()
            .map(|a| (a + 1) as u32)
            .collect::<Vec<_>>();
        assert_eq!(codes.shape(), (words.len(), 1));
        assert_eq!(codes.read().unwrap(), words);
        assert_eq!(codes.try_copy().unwrap().read().unwrap(), words);
    }
}

#[test]
fn bounded_device_callback_uses_global_rows_and_returns_original_error_indices() {
    let host = model()
        .with_batch_limit(NonZeroUsize::new(23).unwrap())
        .into_f32()
        .unwrap()
        .with_compensated_backups();
    let roots = roots();
    let device = host.cuda(0).unwrap();
    let config = Config {
        budget: 12,
        rollout_seed: 0xff12_ff17,
        ..Config::default()
    };
    assert_eq!(device.batch_limit(), host.batch_limit());
    assert!(matches!(device.prepare(&roots, config), Err(Error::Config)));
    let expected = host.search_columns(&roots, config, cpu).unwrap();
    let actual = device.search_columns(&roots, config, gpu).unwrap();
    assert_eq!(actual.visits, expected.visits);
    assert_eq!(actual.action, expected.action);
    assert_eq!(actual.qvalues, expected.qvalues);
    assert_eq!(
        device.search_actions(&roots, config, gpu).unwrap(),
        expected.action
    );
    // Root 23 is terminal. The next live row in block two gets no reply.
    assert_eq!(
        device.search(&roots, config, |b| if b.offset == 23 {
            Ok(())
        } else {
            gpu(b)
        }),
        Err(CallbackError::Search(Error::Transition { row: 24 }))
    );
}

#[test]
fn failed_or_empty_batches_cannot_reuse_a_stale_reply() {
    let host = model();
    let device = host.cuda(0).unwrap();
    let roots = [Root::new(0)];
    let config = Config {
        budget: 5,
        ..Config::default()
    };
    let mut search = device.prepare(&roots, config).unwrap();
    let reference = search.run(gpu).unwrap();
    assert_eq!(search.run(|_| Err(41)), Err(CallbackError::Model(41)));
    assert_eq!(
        search.run(|_| Ok::<_, ()>(())),
        Err(CallbackError::Search(Error::Transition { row: 0 }))
    );
    let failure = search.submit_actions(|_| Ok::<_, ()>(())).unwrap();
    let codes = failure.into_matrix().unwrap().read().unwrap();
    assert_eq!(codes, [arbolearn_device::cuda::CudaActions::TRANSITION]);
    assert_eq!(search.run(gpu).unwrap(), reference);
    let empty = [Root::new(2)];
    let mut inactive = device.prepare(&empty, config).unwrap();
    assert_eq!(inactive.rounds(), 0);
    assert_eq!(inactive.run_actions(|_| Err(99)).unwrap(), [-1]);
}

#[test]
fn states_are_checked_before_transferring_any_device_memory() {
    for (states, error) in [
        (vec![vec![]], Error::Dimensions),
        (vec![vec![1.], vec![1., 2.]], Error::Model { state: 1 }),
        (vec![vec![1.], vec![f64::NAN]], Error::Model { state: 1 }),
    ] {
        let model = BatchedModel::new(
            states
                .into_iter()
                .map(|state| Prediction { state, ..start(1.) })
                .collect(),
        )
        .unwrap();
        assert_eq!(model.cuda(0).err(), Some(error));
    }
}

#[test]
fn compiled_dynamics_match_one_kernel_and_reject_incompatible_states() {
    use super::{Model, ParameterCount, input};
    use arbolearn_device::Recurrent;

    let models = [input(0), input(1), input(9)];
    let inline = Recurrent::<Model>::new(&models, vec![0.5])
        .unwrap()
        .with_chance()
        .into_f32()
        .unwrap()
        .into_cuda(0);
    let cfg = Config {
        budget: 16,
        rollout_seed: 77,
        ..Config::default()
    };
    let roots = roots();
    let shared = inline.batched();
    let mut separated = shared.prepare(&roots, cfg).unwrap();
    let actual = separated
        .run_columns(|requests| inline.predict_batch(requests))
        .unwrap();
    assert_eq!(actual, inline.search_columns(&roots, cfg).unwrap());
    let mut compiled = inline.prepare(&roots, cfg).unwrap();
    let pending = compiled.submit_actions();
    let separate = separated
        .submit_actions(|requests| inline.predict_batch(requests))
        .unwrap();
    drop(separated);
    drop(compiled);
    assert_eq!(pending.read().unwrap(), actual.action);
    assert_eq!(separate.read().unwrap(), actual.action);
    assert_eq!(shared.batch_limit(), None);
    let limit = NonZeroUsize::new(23).unwrap();
    let blocked = shared.with_batch_limit(limit);
    assert_eq!(blocked.batch_limit(), Some(limit));
    assert!(matches!(blocked.prepare(&roots, cfg), Err(Error::Config)));
    // Phase nine pays the global row number. Resetting it at a block
    // boundary changes the values even when it leaves the ranking alone.
    let mut last = 0;
    let chunked = blocked
        .search_columns(&roots, cfg, |requests| {
            assert!(requests.state.shape().0 <= limit.get());
            last = requests.offset;
            inline.predict_batch(requests)
        })
        .unwrap();
    assert!(last > 0);
    assert_eq!(chunked, actual);
    let empty = Recurrent::<ParameterCount>::new(&models, vec![])
        .unwrap()
        .into_cuda(0);
    let observed = empty
        .batched()
        .search_columns(&roots, cfg, |requests| empty.predict_batch(requests))
        .unwrap();
    assert_eq!(observed, empty.search_columns(&roots, cfg).unwrap());
    for (width, players, actions) in [(1, 1, 2), (2, 2, 2), (2, 1, 3)] {
        let incompatible = BatchedModel::new(vec![Prediction {
            state: vec![0.; width],
            value: vec![0.; players],
            priors: vec![Some(1.); actions],
            ..input(0)
        }])
        .unwrap();
        let other = incompatible.cuda(0).unwrap();
        assert_eq!(
            other.search(&[Root::new(0)], cfg, |requests| inline
                .predict_batch(requests)),
            Err(CallbackError::Model(Error::Dimensions))
        );
    }
}
