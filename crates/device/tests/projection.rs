//! Select only the probability of each recorded slot from a dense root calculation.

use arbolearn::{rng::Rng, root::Rule};
use arbolearn_device::{Error, RootScores, TraceColumns, TraceSteps, VTraceColumns, VTraceSteps};

#[test]
fn projected_labels_match_full_rows_for_ordered_and_repeated_recordings() {
    let mut rng = Rng::new(8741);
    let (roots, lanes, width) = (1027, 13, 65);
    let table = RootScores {
        actions: width,
        scores: (0..roots * width)
            .map(|_| rng.index(7).unwrap() as f64)
            .collect(),
        visits: (0..roots * width)
            .map(|_| rng.index(13).unwrap() as u32 + 1)
            .collect(),
        eligible: (0..roots * width)
            .map(|i| i % width < 7 || rng.open01() < 0.55)
            .collect(),
    };
    for rows in [None, Some(1), Some(5), Some(12)] {
        let n = roots * rows.unwrap_or(1);
        let ids = rows.map(|_| {
            (0..n)
                .map(|_| rng.index(roots - 11).unwrap() as u32)
                .collect::<Vec<_>>()
        });
        let id = |i: usize| ids.as_ref().map_or(i, |v| v[i] as usize);
        let a = (0..n)
            .map(|_| rng.index(7).unwrap() as u32)
            .collect::<Vec<_>>();
        let slot = |i| id(i) * width + a[i] as usize;
        let signed = a[..n - lanes].iter().map(|&x| x as i32).collect::<Vec<_>>();
        let behavior = (0..n).map(|_| rng.open01()).collect::<Vec<_>>();
        let r = (0..n).map(|_| rng.open01()).collect::<Vec<_>>();
        let mut d = (0..n).map(|_| rng.open01()).collect::<Vec<_>>();
        d[n - lanes..].fill(0.);
        let states = VTraceSteps {
            bootstrap_roots: None,
            lanes,
            rewards: &r,
            discounts: &d,
            roots: ids.as_deref(),
            actions: &a,
            behavior: &behavior,
            cuts: None,
            bootstrap: None,
        };
        let actions = TraceSteps {
            lanes,
            rewards: &r,
            discounts: &d,
            successors: ids.as_deref(),
            next_actions: &signed,
            behavior: Some(&behavior[..n - lanes]),
        };
        for rule in [
            Rule::Visits,
            Rule::Elite(5),
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.3),
            Rule::Boltzmann(0.4),
        ] {
            let full = table.targets(rule, 1).unwrap();
            let fixed = table.clone().into_decisions(rule, 4).unwrap();
            assert_eq!(fixed.labels().policy, full.policy);
            assert_eq!(fixed.labels().value, full.value);
            let values = (0..n).map(|i| full.value[id(i)]).collect::<Vec<_>>();
            let probabilities = (0..n).map(|i| full.policy[slot(i)]).collect::<Vec<_>>();
            let q = (0..n - lanes)
                .map(|i| table.scores[slot(i)])
                .collect::<Vec<_>>();
            let mut next = values.clone();
            next.rotate_left(lanes);
            let reference = VTraceColumns {
                lanes,
                rewards: &r,
                discounts: &d,
                values: &values,
                next_values: &next,
                target: Some(&probabilities),
                behavior: Some(&behavior),
                cuts: None,
            };
            assert_eq!(
                states
                    .from_search(&table, rule, 4)
                    .unwrap()
                    .run(0.92, 0.7)
                    .unwrap(),
                reference.prepare().unwrap().run(0.92, 0.7).unwrap()
            );
            assert_eq!(
                states
                    .advantages_from_search(&table, rule, 0.92, 4)
                    .unwrap()
                    .run(1., 0.7)
                    .unwrap(),
                reference
                    .advantage_edges(0.92)
                    .unwrap()
                    .run(1., 0.7)
                    .unwrap()
            );
            assert_eq!(
                fixed.vtrace(states, 4).unwrap().run(0.92, 0.7).unwrap(),
                reference.prepare().unwrap().run(0.92, 0.7).unwrap()
            );
            assert_eq!(
                fixed
                    .advantages(states, 0.92, 4)
                    .unwrap()
                    .run(1., 0.7)
                    .unwrap(),
                reference
                    .advantage_edges(0.92)
                    .unwrap()
                    .run(1., 0.7)
                    .unwrap()
            );
            let reference = TraceColumns {
                lanes,
                rewards: &r,
                discounts: &d,
                values: &values,
                q: &q,
                target: &probabilities[..n - lanes],
                behavior: actions.behavior,
            };
            assert_eq!(
                fixed.action_returns(actions, 0.96, 0.55, 4).unwrap(),
                reference.prepare().unwrap().run(0.96, 0.55).unwrap()
            );
            assert_eq!(
                fixed.traces(actions, 1).unwrap().run(0.96, 0.55).unwrap(),
                reference.prepare().unwrap().run(0.96, 0.55).unwrap()
            );
            assert_eq!(
                actions
                    .from_search(&table, rule, 4)
                    .unwrap()
                    .run(0.96, 0.55)
                    .unwrap(),
                reference.prepare().unwrap().run(0.96, 0.55).unwrap()
            );
        }
    }
}

#[test]
fn unused_roots_still_validate_and_bad_indices_respect_edge_order() {
    let mut table = RootScores {
        actions: 32,
        scores: vec![0.; 32 * 4096],
        visits: vec![1; 32 * 4096],
        eligible: vec![true; 32 * 4096],
    };
    let mut ids = vec![3u32; 4096];
    ids[51] = u32::MAX;
    ids[67] = u32::MAX;
    let mut d = vec![1.; ids.len()];
    d[51] = 0.;
    let mut a = vec![0; ids.len() - 1];
    a[51] = -99;
    a[66] = 73;
    let steps = TraceSteps {
        lanes: 1,
        rewards: &vec![1.; 4096],
        discounts: &d,
        successors: Some(&ids),
        next_actions: &a,
        behavior: None,
    };
    for workers in [1, 4] {
        assert!(matches!(
            steps.from_search(&table, Rule::Visits, workers),
            Err(Error::Transition { row: 66 })
        ));
        table.scores[32 * 2002] = f64::INFINITY;
        assert!(matches!(
            steps.from_search(&table, Rule::GREEDY, workers),
            Err(Error::Numerical { row: 2002 })
        ));
        table.scores[32 * 2002] = 0.;
    }
}

#[test]
fn a_bad_following_root_does_not_hide_an_earlier_invalid_decision() {
    let ids: Vec<_> = (0..8192)
        .map(|i| if i == 64 { u32::MAX } else { 0 })
        .collect();
    let mut actions = vec![0; ids.len()];
    actions[13] = 2;
    let steps = VTraceSteps {
        bootstrap_roots: None,
        lanes: 64,
        rewards: &vec![0.; ids.len()],
        discounts: &vec![1.; ids.len()],
        roots: Some(&ids),
        actions: &actions,
        behavior: &vec![0.5; ids.len()],
        cuts: None,
        bootstrap: None,
    };
    for workers in [1, 4] {
        for rows in [1, 32768] {
            let scores = vec![1.; 2 * rows];
            assert!(matches!(
                steps.from_scores(2, &scores, None, None, Rule::Visits, workers),
                Err(Error::Transition { row: 13 })
            ));
            let only_later = VTraceSteps {
                actions: &vec![0; ids.len()],
                ..steps
            };
            assert!(matches!(
                only_later.from_scores(2, &scores, None, None, Rule::Visits, workers),
                Err(Error::Transition { row: 64 })
            ));
        }
    }
}

#[test]
fn a_partial_last_chunk_rejects_failed_rows_and_retries_cleanly() {
    let n = 131_075;
    let mut rewards = (0..n).map(|i| (i % 23) as f64).collect::<Vec<_>>();
    let ids = vec![0; n];
    let d = vec![0.; n];
    let behavior = vec![1.; n];
    let prepare = |rewards: &[f64], workers| {
        VTraceSteps {
            bootstrap_roots: None,
            lanes: 5,
            rewards,
            discounts: &d,
            roots: Some(&ids),
            actions: &ids,
            behavior: &behavior,
            cuts: None,
            bootstrap: None,
        }
        .from_scores(1, &[3.], None, None, Rule::GREEDY, workers)
    };
    let expected = prepare(&rewards, 1).unwrap().run(0.91, 0.7).unwrap();
    for row in [n / 2 + 8, n - 1] {
        rewards[row] = f64::NAN;
        rewards[n - 1] = f64::INFINITY;
        assert!(matches!(prepare(&rewards, 4), Err(Error::Transition { row: bad }) if bad == row));
        rewards[row] = expected[row];
    }
    assert_eq!(
        prepare(&rewards, 4).unwrap().run(0.91, 0.7).unwrap(),
        expected
    );
}

#[test]
fn fixed_root_lookups_check_mask_before_policy_mass() {
    let scores = RootScores {
        actions: 3,
        scores: vec![2., 6., f64::NAN],
        visits: vec![1, 1, 0],
        eligible: vec![true, true, false],
    };
    let fixed = scores.clone().into_decisions(Rule::GREEDY, 1).unwrap();
    let steps = TraceSteps {
        lanes: 1,
        rewards: &[1., 4.],
        discounts: &[1., 0.],
        successors: Some(&[0, u32::MAX]),
        next_actions: &[0],
        behavior: None,
    };
    let states = VTraceSteps {
        lanes: 1,
        rewards: steps.rewards,
        discounts: steps.discounts,
        roots: Some(&[0, 0]),
        actions: &[1, 0],
        behavior: &[1., 1.],
        cuts: None,
        bootstrap: None,
        bootstrap_roots: None,
    };
    let masked = TraceSteps {
        next_actions: &[2],
        ..steps
    };
    let terminal = VTraceSteps {
        actions: &[1, 2],
        ..states
    };
    assert!(matches!(
        fixed.traces(masked, 2),
        Err(Error::Transition { row: 0 })
    ));
    assert!(matches!(
        fixed.vtrace(terminal, 2),
        Err(Error::Transition { row: 1 })
    ));
    assert!(matches!(
        fixed.advantages(terminal, 0., 2),
        Err(Error::Transition { row: 1 })
    ));
    assert!(matches!(fixed.traces(steps, 0), Err(Error::Config)));
    assert!(matches!(fixed.vtrace(states, 0), Err(Error::Config)));
    assert!(matches!(
        fixed.advantages(states, 0.9, 0),
        Err(Error::Config)
    ));
    assert!(matches!(
        fixed.advantages(states, f64::NAN, 1),
        Err(Error::Config)
    ));
    assert_eq!(
        fixed.traces(steps, 2).unwrap().run(1., 1.).unwrap(),
        [7., 4.]
    );
    assert_eq!(
        fixed.vtrace(states, 1).unwrap().run(1., 1.).unwrap(),
        [7., 6.]
    );
    assert_eq!(
        fixed
            .advantages(states, 0.5, 1)
            .unwrap()
            .run(1., 1.)
            .unwrap(),
        [-2., 0.]
    );

    #[cfg(feature = "cuda")]
    {
        let mut table = arbolearn_device::cuda::CudaRootBatch::from_scores(
            3,
            &scores.scores,
            Some(&scores.visits),
            Some(&scores.eligible),
            0,
        )
        .unwrap();
        let recorded = table.record(states).unwrap();
        let old = table.prepare(Rule::GREEDY).unwrap();
        let uniform = table.prepare(Rule::Visits).unwrap();
        assert_eq!(table.values(Rule::EpsilonGreedy(0.5)).unwrap(), [5.]);
        drop(table);
        assert!(matches!(
            old.traces(masked),
            Err(Error::Transition { row: 0 })
        ));
        assert!(matches!(
            old.vtrace(terminal),
            Err(Error::Transition { row: 1 })
        ));
        assert_eq!(old.traces(steps).unwrap().run(1., 1.).unwrap(), [7., 4.]);
        assert_eq!(
            uniform.traces(steps).unwrap().run(1., 1.).unwrap(),
            [6., 4.]
        );
        assert!(matches!(
            old.read_action_returns(masked, 1., 1.),
            Err(Error::Transition { row: 0 })
        ));
        for policy in [&old, &uniform] {
            assert_eq!(
                policy
                    .read_action_returns(steps, 0.75, 0.9)
                    .unwrap()
                    .as_slice(),
                policy.traces(steps).unwrap().run(0.75, 0.9).unwrap(),
            );
            assert_eq!(
                recorded.vtrace(policy).unwrap().run(1., 1.).unwrap(),
                policy.vtrace(states).unwrap().run(1., 1.).unwrap(),
            );
            assert_eq!(
                recorded
                    .advantages(policy, 0.5)
                    .unwrap()
                    .run(1., 1.)
                    .unwrap(),
                policy.advantages(states, 0.5).unwrap().run(1., 1.).unwrap(),
            );
        }
    }
}

#[test]
fn one_pass_action_backups_validate_in_time_order_and_respect_cuts() {
    let scores = RootScores {
        actions: 3,
        scores: vec![0., 4., f64::NAN],
        visits: vec![1, 1, 0],
        eligible: vec![true, true, false],
    };
    let roots = scores.into_decisions(Rule::GREEDY, 2).unwrap();
    let steps = TraceSteps {
        lanes: 1,
        rewards: &[2., 5., 6., 10.],
        discounts: &[1., 1., 0., 0.5],
        successors: Some(&[0, 0, u32::MAX, 0]),
        next_actions: &[0, -1, -7],
        behavior: Some(&[0.5, f64::NAN, 0.]),
    };
    // The live zero-mass action is valid. A cut bootstraps without a behavior probability and a terminal ignores its successor entirely.
    for workers in [1, 4] {
        assert_eq!(
            roots.action_returns(steps, 1., 1., workers).unwrap(),
            [6., 9., 6., 12.]
        );
        for invalid in [
            TraceSteps {
                next_actions: &[2, -2, 4],
                ..steps
            },
            TraceSteps {
                behavior: Some(&[0., 0., 0.]),
                successors: Some(&[0, 0, 0, 1]),
                ..steps
            },
            TraceSteps {
                rewards: &[f64::NAN, 1., 2., 3.],
                next_actions: &[0, 99, 123],
                ..steps
            },
        ] {
            assert!(matches!(
                roots.action_returns(invalid, 0., 0., workers),
                Err(Error::Transition { row: 0 })
            ));
        }
        let bad = TraceSteps {
            next_actions: &[0, -2, 0],
            ..steps
        };
        assert!(matches!(
            roots.action_returns(bad, 1., 0., workers),
            Err(Error::Transition { row: 1 })
        ));
    }
    assert!(matches!(
        roots.action_returns(steps, 1., 1., 0),
        Err(Error::Config)
    ));
    assert!(matches!(
        roots.action_returns(steps, 1., f64::NAN, 1),
        Err(Error::Config)
    ));
    let labels = arbolearn_device::DecisionBatch::try_from(roots.into_labels()).unwrap();
    assert!(matches!(
        labels.action_returns(steps, 1., 1., 1),
        Err(Error::Config)
    ));
    assert!(matches!(labels.traces(steps, 1), Err(Error::Config)));
}

#[test]
fn one_pass_action_backups_retry_an_overflowing_correction_before_multiplying() {
    let roots = RootScores {
        actions: 2,
        scores: vec![-f64::MAX, f64::MAX],
        visits: vec![1, 3],
        eligible: vec![true; 2],
    }
    .into_decisions(Rule::Visits, 1)
    .unwrap();
    let steps = TraceSteps {
        lanes: 1,
        rewards: &[0., 0.],
        discounts: &[0.25, 0.],
        successors: Some(&[0, u32::MAX]),
        next_actions: &[0],
        behavior: Some(&[0.25]),
    };
    let result = roots.action_returns(steps, 1., 1., 2).unwrap();
    assert_eq!(result, roots.traces(steps, 1).unwrap().run(1., 1.).unwrap());
    assert!((result[0] / f64::MAX - 0.375).abs() < 1e-15);
    let overflow = TraceSteps {
        discounts: &[1., 0.],
        ..steps
    };
    assert!(matches!(
        roots.action_returns(overflow, 1., 1., 2),
        Err(Error::Numerical { row: 0 })
    ));
}
