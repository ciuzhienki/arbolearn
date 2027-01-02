//! Reuse recorded transitions independently of the estimates used by a previous scan.

use super::{Config, Error, Rule, model};
use arbolearn_device::{Root, VTraceSteps, cuda::CudaRootBatch};

fn path() -> VTraceSteps<'static> {
    VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        roots: Some(&[0, 1, 1, 0]),
        actions: &[1, 0, 1, 0],
        behavior: &[0.5, 0.25, 1., 0.5],
        discounts: &[0.75, 0.5, 1., 0.5],
        cuts: Some(&[false, true, false, false]),
        rewards: &[1., 0., 2., -1., 3., 2., 0., 1.],
        bootstrap: Some(&[f64::NAN, f64::NAN, 1., 2., f64::NAN, f64::NAN, 2., 3.]),
    }
}

#[test]
fn one_recording_outlives_its_source_and_supports_different_rules() {
    let roots = [0, 1].map(|i| {
        let mut r = Root::new(i);
        r.exclude = vec![2];
        r
    });
    let cfg = Config {
        budget: 16,
        max_depth: Some(1),
        ..Default::default()
    };
    let source = model();
    let model = source.cuda(0);
    let mut trees = model.search_forest(&roots, cfg).unwrap();
    let greedy = trees.decisions(Rule::Visits, Rule::GREEDY).unwrap();
    let mixed = trees
        .decisions(Rule::Visits, Rule::EpsilonGreedy(1.))
        .unwrap();
    let small = model
        .search_forest(&roots[..1], cfg)
        .unwrap()
        .decisions(Rule::Visits, Rule::GREEDY)
        .unwrap();
    drop(trees);
    let steps = path();
    assert!(matches!(
        greedy.record(VTraceSteps { lanes: 3, ..steps }),
        Err(Error::Dimensions)
    ));
    let saved = greedy.record(steps).unwrap();
    assert_eq!(saved.decision_shape(), greedy.shape());
    assert_eq!(saved.shape(), (4, 1, 2));
    // Four pairs of rewards, task discounts and behavior probabilities,
    // two pairs of bootstrap values, then flat policy slots and end tags.
    assert_eq!(saved.payload_bytes(), (8 + 4 + 4 + 4) * 8 + 8 * 4);
    assert!(matches!(saved.vtrace(&small), Err(Error::Dimensions)));
    assert!(matches!(saved.advantages(&mixed, -1.), Err(Error::Config)));
    let reference = |label: &arbolearn_device::cuda::CudaDecisionBatch| {
        label.vtrace(steps).unwrap().run(0.9, 0.6).unwrap()
    };
    let left = reference(&greedy);
    let right = reference(&mixed);
    assert_ne!(left, right);
    assert_eq!(
        saved.read_returns(&mixed, 0.9, 0.6).unwrap().as_slice(),
        right
    );
    assert_eq!(
        mixed.read_returns(steps, 0.9, 0.6).unwrap().as_slice(),
        right
    );
    let expected = mixed.advantages(steps, 0.9).unwrap().run(1., 0.6).unwrap();
    assert_eq!(
        saved.read_advantages(&mixed, 0.9, 0.6).unwrap().as_slice(),
        expected
    );
    assert_eq!(
        mixed.read_advantages(steps, 0.9, 0.6).unwrap().as_slice(),
        expected
    );
    assert!(matches!(
        saved.read_returns(&small, 1., 1.),
        Err(Error::Dimensions)
    ));
    assert!(matches!(
        saved.read_advantages(&mixed, 0.95, f64::NAN),
        Err(Error::Config)
    ));
    // The same observation windows can be updated on different threads.
    std::thread::scope(|s| {
        let handle = s.spawn(|| saved.vtrace(&greedy).unwrap().run(0.9, 0.6).unwrap());
        assert_eq!(saved.vtrace(&mixed).unwrap().run(0.9, 0.6).unwrap(), right);
        assert_eq!(handle.join().unwrap(), left);
    });
    // A missing bootstrap matters only after the target probabilities are known.
    let short = VTraceSteps {
        bootstrap_roots: None,
        lanes: 2,
        roots: None,
        rewards: &[1., 2., 3., 4.],
        discounts: &[1., 1.],
        actions: &[1, 0],
        behavior: &[1., 1.],
        cuts: None,
        bootstrap: None,
    };
    let cuts = greedy.record(short).unwrap();
    assert!(cuts.vtrace(&greedy).is_ok());
    assert!(matches!(
        cuts.vtrace(&mixed),
        Err(Error::Transition { row: 0 })
    ));
    assert!(cuts.advantages(&mixed, 0.).is_ok());
    assert!(matches!(
        cuts.read_returns(&mixed, 0.9, 0.5),
        Err(Error::Transition { row: 0 })
    ));
    assert!(cuts.read_advantages(&mixed, 0., 0.5).is_ok());
    drop(greedy);
    let mut edges = saved.advantages(&mixed, 0.8).unwrap();
    let expected = mixed
        .advantages(steps, 0.8)
        .unwrap()
        .run_compensated(1., 0.5)
        .unwrap();
    drop((saved, mixed));
    assert_eq!(edges.run_compensated(1., 0.5).unwrap(), expected);
}

#[test]
fn scores_can_change_after_upload_without_changing_a_completed_lookup() {
    let mut roots = CudaRootBatch::from_scores(2, &[1., 3., 2., -1.], None, None, 0).unwrap();
    let steps = VTraceSteps {
        rewards: &[1., 0., 2., -1.],
        bootstrap: Some(&[0., 2., 0., 3.]),
        ..path()
    };
    let data = roots.record(steps).unwrap();
    let mut frozen = data.vtrace_from_scores(&mut roots, Rule::GREEDY).unwrap();
    let rule = Rule::Boltzmann(0.7);
    let mut second = data.advantages_from_scores(&mut roots, rule, 0.9).unwrap();
    let mut expected = roots.advantages(steps, rule, 0.9).unwrap();
    drop(roots);
    let mut other = CudaRootBatch::from_scores(2, &[3., 1., -1., 2.], None, None, 0).unwrap();
    let third = data
        .vtrace_from_scores(&mut other, Rule::GREEDY)
        .unwrap()
        .run(0.9, 0.75)
        .unwrap();
    assert_ne!(frozen.run(0.9, 0.75).unwrap(), third);
    assert_eq!(
        second.run(1., 0.75).unwrap(),
        expected.run(1., 0.75).unwrap()
    );
    let mut wrong = CudaRootBatch::from_scores(1, &[1., 2.], None, None, 0).unwrap();
    assert!(matches!(
        data.vtrace_from_scores(&mut wrong, rule),
        Err(Error::Dimensions)
    ));
}

#[test]
fn a_failed_lookup_has_priority_over_a_non_finite_return_in_another_lane() {
    let mut root = Root::new(0);
    root.exclude = vec![2];
    let cfg = Config {
        budget: 16,
        max_depth: Some(1),
        ..Default::default()
    };
    let labels = model()
        .cuda(0)
        .search_forest(&[root], cfg)
        .unwrap()
        .decisions(Rule::Visits, Rule::GREEDY)
        .unwrap();
    let ids = vec![0; 4096];
    let mut rewards = vec![1.; 8192];
    let mut d = vec![1.; 4096];
    // A long uncut lane exercises the checked prediction path. The other one contains a bad index.
    rewards[0] = f64::MAX;
    rewards[4] = f64::MAX;
    d[4094..].fill(0.);
    let path = VTraceSteps {
        bootstrap_roots: None,
        lanes: 2,
        roots: Some(&ids),
        rewards: &rewards,
        discounts: &d,
        actions: &[0; 4096],
        behavior: &[1.; 4096],
        cuts: None,
        bootstrap: None,
    };
    assert!(matches!(
        labels.read_returns(path, 0.97, 0.85),
        Err(Error::Numerical { row: 0 })
    ));
    let mut bad = ids.clone();
    bad[127] = u32::MAX;
    let invalid = VTraceSteps {
        roots: Some(&bad),
        ..path
    };
    let pending = labels.record(invalid).unwrap();
    assert!(matches!(
        pending.read_returns(&labels, 0.97, 0.85),
        Err(Error::Transition { row: 127 })
    ));
    assert!(matches!(
        pending.read_advantages(&labels, 0.97, 0.85),
        Err(Error::Transition { row: 127 })
    ));
    assert!(matches!(
        labels.read_returns(invalid, 1., 1.),
        Err(Error::Transition { row: 127 })
    ));
    assert!(matches!(
        labels.read_advantages(invalid, 1., 0.),
        Err(Error::Transition { row: 127 })
    ));
    // The recording has copied the faulty column. A host edit cannot repair it.
    bad[127] = 0;
    assert!(matches!(
        pending.read_returns(&labels, 1., 1.),
        Err(Error::Transition { row: 127 })
    ));
    assert!(labels.read_returns(path, 0., 1.).is_ok());
}

#[test]
fn pack_foreign_columns_once_before_upload() {
    use std::cell::Cell;
    let roots = [0, 1].map(|i| {
        let mut r = Root::new(i);
        r.exclude = vec![2];
        r
    });
    let source = model();
    let table = source.cuda(0);
    let config = Config {
        budget: 8,
        max_depth: Some(1),
        ..Default::default()
    };
    let mut forest = table.search_forest(&roots, config).unwrap();
    let greedy = forest.decisions(Rule::Visits, Rule::GREEDY).unwrap();
    let uniform = forest
        .decisions(Rule::Visits, Rule::EpsilonGreedy(1.))
        .unwrap();
    let smaller = table
        .search_forest(&roots[..1], config)
        .unwrap()
        .decisions(Rule::Visits, Rule::GREEDY)
        .unwrap();
    let pack = |n| {
        let rewards = [1f32, 2., 5., 7.];
        let reads = Cell::new(0);
        let result = greedy.pack_steps(
            VTraceSteps {
                bootstrap_roots: None,
                lanes: 1,
                roots: None,
                actions: &[0u16, 1],
                behavior: &[0.5, 0.5],
                rewards: &rewards[..n],
                discounts: &[1., 0.],
                cuts: Some(&[2u8, 0]),
                bootstrap: Some(&[2., 3., f32::NAN, f32::NAN]),
            },
            |&v| {
                reads.set(reads.get() + 1);
                f64::from(v)
            },
            |&i| u32::from(i),
            |&x| x != 0,
        );
        assert_eq!(reads.get(), if n == 4 { 12 } else { 0 });
        result
    };
    assert!(matches!(pack(3), Err(Error::Dimensions)));
    assert!(matches!(
        smaller.record(pack(4).unwrap()),
        Err(Error::Dimensions)
    ));
    let steps = pack(4).unwrap();
    let batch = uniform.record(steps).unwrap();
    assert_eq!(
        batch.read_returns(&greedy, 1., 1.).unwrap().as_slice(),
        [3., 5., 5., 7.]
    );
    assert_eq!(
        uniform
            .vtrace(pack(4).unwrap())
            .unwrap()
            .run(1., 1.)
            .unwrap(),
        [3., 5., 5., 7.]
    );
}

#[test]
fn reusing_the_index_buffer_clears_missing_cuts_and_preserves_previous_recordings() {
    use arbolearn_device::cuda::RootStaging;
    let pool = RootStaging::with_capacity(0, 2 << 20, 6);
    let mut roots = CudaRootBatch::from_scores(2, &[4., 2., 8., 0.], None, None, 0).unwrap();
    let policy = roots.prepare(Rule::GREEDY).unwrap();
    assert_eq!(policy.device(), 0);
    let n = 4096;
    let zeros = vec![0; n];
    let next = vec![1; n];
    let ones = vec![1.; n];
    let cuts = vec![true; n];
    let joined = VTraceSteps {
        lanes: 16,
        rewards: &ones,
        discounts: &ones,
        behavior: &ones,
        actions: &zeros,
        roots: Some(&zeros),
        cuts: None,
        bootstrap: None,
        bootstrap_roots: Some(&next),
    };
    let split = VTraceSteps {
        cuts: Some(&cuts),
        ..joined
    };
    let pack = |steps| {
        policy
            .pack_steps_in(&pool, steps, |&x| x, |&i| i, |&b| b)
            .unwrap()
    };
    let read = |steps| {
        policy
            .read_returns(steps, 1., 1.)
            .unwrap()
            .as_slice()
            .to_vec()
    };
    let expected = read(pack(joined));
    assert_eq!(expected[0], 264.);
    let saved = policy.record(pack(split)).unwrap();
    // The same tag encodes both the cut and its destination root.
    assert_eq!(saved.payload_bytes(), n * (3 * 8 + 2 * 4));
    // Both versions have the same key buffer size. The presence of cut
    // flags on the previous upload must not affect the next trajectory.
    for _ in 0..5 {
        assert_eq!(read(pack(split)), vec![9.; n]);
        assert_eq!(read(pack(joined)), expected);
    }
    assert!((1..=2 << 20).contains(&pool.idle_bytes()));
    drop(pool);
    assert_eq!(
        saved.read_returns(&policy, 1., 1.).unwrap().as_slice(),
        vec![9.; n]
    );
}

#[test]
fn packed_bootstraps_follow_each_lane_and_ignore_unused_nonfinite_values() {
    let mut roots = CudaRootBatch::from_scores(2, &[4., 2., 8., 0.], None, None, 0).unwrap();
    let policy = roots.prepare(Rule::GREEDY).unwrap();
    let (steps, lanes) = (37, 5);
    let n = steps * lanes;
    let ones = vec![1.; n];
    let zeros = vec![0; n];
    for frequency in [None, Some(1), Some(7), Some(n + 4)] {
        let cuts = frequency.map(|k| (0..n).map(|i| i % k == 0).collect::<Vec<_>>());
        let mut values = vec![f64::NAN; n];
        let mut expected = vec![0.; n];
        let mut ends = 0;
        for i in (0..n).rev() {
            let cut = cuts.as_ref().is_some_and(|c| c[i]) || i + lanes >= n;
            let child = if cut {
                ends += 1;
                values[i] = i as f64 + 3.;
                values[i]
            } else {
                expected[i + lanes]
            };
            expected[i] = 1. + child;
        }
        let path = VTraceSteps {
            lanes,
            rewards: &ones,
            discounts: &ones,
            behavior: &ones,
            actions: &zeros,
            roots: Some(&zeros),
            cuts: cuts.as_deref(),
            bootstrap: Some(&values),
            bootstrap_roots: None,
        };
        let recording = policy.record(path).unwrap();
        let tags = if cuts.is_some() { n } else { 0 };
        assert_eq!(
            recording.payload_bytes(),
            (3 * n + ends) * 8 + (n + tags) * 4
        );
        assert_eq!(
            recording.read_returns(&policy, 1., 1.).unwrap().as_slice(),
            expected
        );
        let centered: Vec<_> = expected.iter().map(|&x| x - 4.).collect();
        assert_eq!(
            recording
                .read_advantages(&policy, 1., 1.)
                .unwrap()
                .as_slice(),
            centered
        );
        let mut destinations = vec![u32::MAX; n];
        for (i, x) in values.iter().enumerate() {
            if x.is_finite() {
                destinations[i] = 1;
            }
        }
        let refreshed = VTraceSteps {
            bootstrap: None,
            bootstrap_roots: Some(&destinations),
            ..path
        };
        let recording = policy.record(refreshed).unwrap();
        assert_eq!(recording.payload_bytes(), n * (3 * 8 + 2 * 4));
        for i in (0..n).rev() {
            expected[i] = 1.
                + if values[i].is_finite() {
                    8.
                } else {
                    expected[i + lanes]
                };
        }
        assert_eq!(
            recording.read_returns(&policy, 1., 1.).unwrap().as_slice(),
            expected
        );
    }
}
