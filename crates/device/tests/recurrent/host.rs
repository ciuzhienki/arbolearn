//! Batch requests must use the same global rows and visit streams as
//! serial search, including packed action slots and uneven tails.
use super::*;
use arbolearn_device::{HostBatch, HostDynamics};

impl HostDynamics<f64> for Model {
    fn predict_batch(weights: &[f64], mut batch: HostBatch<'_, f64>) {
        assert_eq!((batch.players(), batch.width(), batch.actions()), (1, 2, 2));
        assert!(batch.request(batch.rows()).is_none());
        assert!(batch.request(usize::MAX).is_none());
        assert!((0..batch.rows()).any(|row| batch.request(row).is_some()));
        assert!(batch.priors.iter().all(|&x| x == -1.));
        assert!(batch.children.iter().all(|&x| x == 0.));
        // A model may project all rows, then replace the sparse tails.
        batch.children.fill(f64::NAN);
        batch.rewards.fill(f64::NAN);
        batch.values.fill(f64::NAN);
        batch.priors.fill(1.);
        for row in (0..batch.rows()).rev() {
            batch.predict_row::<Self>(weights, row);
        }
    }
}

impl HostDynamics<f64> for Simulation {
    fn predict_batch(weights: &[f64], mut batch: HostBatch<'_, f64>) {
        for row in 0..batch.rows() {
            if let Some(req) = batch.request(row)
                && weights.first() == Some(&(req.row as f64))
            {
                // Neither field may silently inherit its initial value.
                match weights.get(1) {
                    Some(1.) => batch.next_players[row] = 0,
                    Some(2.) => batch.discounts[row] = 0.,
                    _ => {}
                }
                continue;
            }
            batch.predict_row::<Self>(weights, row);
        }
    }
}

#[test]
fn batched_chance_trees_keep_the_same_actions_and_returns() {
    let inputs = [input(0), input(1)];
    let serial = Recurrent::<Model>::new(&inputs, vec![0.25])
        .unwrap()
        .with_chance();
    let parallel = serial.rebind(&inputs).unwrap().with_host_batch(true);
    let roots: Vec<_> = (0..137)
        .map(|k| {
            let mut root = Root::new(k % 2);
            root.budget = Some((k % 23 + 1) as u32);
            if k % 4 == 0 {
                root.exclude.push(0);
            }
            root
        })
        .collect();
    for depth in [None, Some(1), Some(2)] {
        let cfg = Config {
            budget: 29,
            max_depth: depth,
            search_single_action: true,
            ..Config::default()
        };
        let expected = serial.search(&roots, cfg).unwrap();
        for workers in [1, 4] {
            assert_eq!(
                parallel.search_parallel(&roots, cfg, workers).unwrap(),
                expected
            );
        }
        let reduced = parallel.rebind(&inputs).unwrap().into_f32().unwrap();
        assert_eq!(
            reduced.search(&roots, cfg).unwrap(),
            reduced.with_host_batch(false).search(&roots, cfg).unwrap()
        );
    }
}

#[test]
fn rollout_keys_and_missing_replies_use_global_rows() {
    let inputs = [input(0)];
    let roots = vec![Root::new(0); 145];
    let cfg = Config {
        budget: 16,
        rollout_seed: 122,
        ..Config::default()
    };
    let model = Recurrent::<Simulation>::new(&inputs, vec![]).unwrap();
    let expected = model.search(&roots, cfg).unwrap();
    let parallel = model.with_host_batch(true);
    for workers in [1, 3] {
        assert_eq!(
            parallel.search_parallel(&roots, cfg, workers).unwrap(),
            expected
        );
        for partial in [0., 1., 2.] {
            let bad = Recurrent::<Simulation>::new(&inputs, vec![75., partial])
                .unwrap()
                .with_host_batch(true)
                .rebind(&inputs)
                .unwrap()
                .into_f32()
                .unwrap();
            assert_eq!(
                bad.search_parallel(&roots, cfg, workers),
                Err(Error::Transition { row: 75 })
            );
        }
    }
}

struct Sparse;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Sparse {
    #[allow(clippy::indexing_slicing)]
    fn step(
        request: Request,
        _weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        _value: &mut [f64],
        prior: &mut [f64],
    ) -> (usize, f64) {
        if parent[0] == 0.0 {
            child[0] = 1.0;
            prior[3] = 0.0;
            prior[9] = 1.0;
            prior[15] = 2.0;
        } else {
            reward[0] = request.action as f64;
        }
        (0usize, 1.0)
    }
}

impl HostDynamics<f64> for Sparse {
    fn predict_batch(weights: &[f64], mut batch: HostBatch<'_, f64>) {
        for row in 0..batch.rows() {
            if let Some(req) = batch.request(row)
                && batch.parents[row] == 1.
            {
                assert!(matches!(req.action, 3 | 9 | 15));
            }
            batch.predict_row::<Self>(weights, row);
        }
    }
}

#[test]
fn sparse_child_requests_are_original_action_ids() {
    let mut start = input(0);
    start.state = vec![0.];
    start.priors = vec![None; 17];
    start.priors[5] = Some(1.);
    let roots = vec![Root::new(0); 49];
    let cfg = Config {
        budget: 19,
        search_single_action: true,
        ..Config::default()
    };
    let tree = Recurrent::<Sparse>::new(&[start], vec![]).unwrap();
    let expected = tree.search(&roots, cfg).unwrap();
    assert!(expected.iter().all(|row| row.value[0] > 0.));
    let batched = tree.with_host_batch(true);
    assert_eq!(batched.search(&roots, cfg).unwrap(), expected);
    let reduced = batched.into_f32().unwrap();
    assert_eq!(
        reduced.search(&roots, cfg).unwrap(),
        reduced.with_host_batch(false).search(&roots, cfg).unwrap()
    );
}

// The spy observes worker calls without influencing any prediction.
// It is intentionally a CPU-only implementation of Dynamics.
#[cfg(not(feature = "cuda"))]
#[test]
fn sharing_preserves_the_first_request_index_even_across_workers_and_rebinding() {
    use std::sync::Mutex;
    static QUERIES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    struct Logged;
    impl Dynamics for Logged {
        fn step(
            request: Request,
            _: &[f64],
            parent: &[f64],
            _: &mut [f64],
            reward: &mut [f64],
            _: &mut [f64],
            _: &mut [f64],
        ) -> (usize, f64) {
            QUERIES.lock().unwrap().push((request.row, request.action));
            reward[0] = parent[0] + request.action as f64;
            (0, 0.)
        }
    }
    impl HostDynamics<f64> for Logged {
        fn predict_batch(weights: &[f64], mut batch: HostBatch<'_, f64>) {
            for row in 0..batch.rows() {
                batch.predict_row::<Self>(weights, row);
            }
        }
    }
    let inputs = (0..67)
        .map(|i| {
            let mut root = input(0);
            root.state[0] = i as f64;
            root
        })
        .collect::<Vec<_>>();
    let roots: Vec<_> = (0..inputs.len())
        .flat_map(|i| vec![Root::new(i); 3])
        .collect();
    let cfg = Config {
        budget: 4,
        ..Default::default()
    };
    let check = |step| {
        let mut got = std::mem::take(&mut *QUERIES.lock().unwrap());
        got.sort_unstable();
        let expected: Vec<_> = (0..roots.len())
            .step_by(step)
            .flat_map(|i| [(i, 0), (i, 1)])
            .collect();
        assert_eq!(got, expected);
    };
    for batched in [false, true] {
        let model = Recurrent::<Logged>::new(&inputs, vec![])
            .unwrap()
            .with_host_batch(batched);
        let original = model.search_columns(&roots, cfg, 1).unwrap();
        check(1);
        let model = model.with_shared_roots(true).rebind(&inputs).unwrap();
        assert_eq!(model.search_columns(&roots, cfg, 1).unwrap(), original);
        check(3);
        assert_eq!(
            model.search_forest(&roots, cfg, 4).unwrap().columns(),
            &original
        );
        check(1);
        let small = model.into_f32().unwrap();
        assert_eq!(
            small.search_actions(&roots, cfg, 4).unwrap(),
            original.action
        );
        check(3);
        assert_eq!(
            small
                .with_shared_roots(false)
                .search_actions(&roots, cfg, 2)
                .unwrap(),
            original.action
        );
        check(1);
    }
}
