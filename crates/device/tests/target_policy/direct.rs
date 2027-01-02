//! Splitting the output by lanes must leave time order and error indices intact.

use super::{Error, Rule};
use arbolearn_device::{RootReadout, TraceSteps, VTraceSteps, VectorTargets};

#[test]
fn uneven_lane_strips_are_independent_in_both_player_layouts() {
    let lanes = 129;
    let n = lanes * 513;
    let action = (0..n).map(|i| (i % 2) as u32).collect::<Vec<_>>();
    let mu = (0..n).map(|i| (i % 7 + 1) as f64 / 8.).collect::<Vec<_>>();
    let roots = (0..n).map(|i| (i % 3) as u32).collect::<Vec<_>>();
    let cuts = (0..n).map(|i| i % 37 == 0).collect::<Vec<_>>();
    let d = (0..n)
        .map(|i| if i % 17 == 0 { 0. } else { 0.9 })
        .collect::<Vec<_>>();
    for players in [1, 2] {
        let labels = VectorTargets {
            actions: 2,
            players,
            policy: vec![0.25, 0.75, 1., 0., 0.6, 0.4],
            value: (0..3 * players).map(|i| (i as f64 - 3.) / 7.).collect(),
        };
        let batch = labels.decisions().unwrap();
        let rewards = (0..n * players)
            .map(|i| (i % 11) as f64 - 4.)
            .collect::<Vec<_>>();
        let path = VTraceSteps {
            bootstrap_roots: None,
            lanes,
            rewards: &rewards,
            actions: &action,
            behavior: &mu,
            discounts: &d,
            roots: Some(&roots),
            cuts: Some(&cuts),
            bootstrap: Some(&rewards),
        };
        for (gamma, lambda) in [(0., 1.), (0.93, 0.75), (1., 1.)] {
            let expected = batch.vtrace(path, 1).unwrap().run(gamma, lambda).unwrap();
            let centered = batch
                .advantages(path, gamma, 1)
                .unwrap()
                .run(1., lambda)
                .unwrap();
            for workers in [1, 4] {
                assert_eq!(
                    batch.returns(path, gamma, lambda, workers).unwrap(),
                    expected
                );
                assert_eq!(
                    batch
                        .advantage_returns(path, gamma, lambda, workers)
                        .unwrap(),
                    centered
                );
            }
        }
        assert!(matches!(batch.returns(path, 1., 1., 0), Err(Error::Config)));
        assert!(matches!(
            batch.advantage_returns(path, 1., f64::NAN, 2),
            Err(Error::Config)
        ));
        let mut bad = roots.clone();
        bad[n - 1] = 42;
        bad[lanes - 1] = u32::MAX;
        bad[lanes + 1] = u32::MAX;
        let invalid = VTraceSteps {
            roots: Some(&bad),
            ..path
        };
        let expected = Some(Error::Transition { row: lanes - 1 });
        assert_eq!(batch.returns(invalid, 1., 1., 4).err(), expected);
        assert_eq!(batch.advantage_returns(invalid, 1., 1., 4).err(), expected);
    }
}

#[test]
fn current_policy_reads_the_same_recorded_slots_in_all_three_layouts() -> Result<(), Error> {
    let lanes = 33;
    let steps = lanes * 65;
    let width = 32;
    // Small dense, bucketed requests with duplicates, then ordered requests.
    let rewards = (0..steps).map(|i| (i % 7) as f64 - 1.).collect::<Vec<_>>();
    let discounts = (0..steps)
        .map(|i| if i % 9 == 0 { 0. } else { 0.75 })
        .collect::<Vec<_>>();
    let taken = (0..steps).map(|i| (i % 17) as u32).collect::<Vec<_>>();
    let next = (0..steps - lanes)
        .map(|i| if i % 71 == 0 { -1 } else { (i % 17) as i32 })
        .collect::<Vec<_>>();
    let cuts = (0..steps).map(|i| i % 13 == 0).collect::<Vec<_>>();
    let behavior = vec![0.25; steps];
    for (rows, ordered) in [(7, false), (1024, false), (steps, true)] {
        let ids = (0..steps)
            .map(|i| ((i * 13) % rows) as u32)
            .collect::<Vec<_>>();
        let roots = (!ordered).then_some(ids.as_slice());
        let mask = (0..rows * width)
            .map(|i| i % width < 19)
            .collect::<Vec<_>>();
        let q = mask
            .iter()
            .enumerate()
            .map(|(i, &ok)| if ok { (i % 13) as f64 } else { f64::NAN })
            .collect::<Vec<_>>();
        let v = (0..q.len())
            .map(|i| (i % 37) as f64 - 8.)
            .collect::<Vec<_>>();
        let counts = (0..q.len()).map(|i| (i % 5) as u32).collect::<Vec<_>>();
        let path = VTraceSteps {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            roots,
            actions: &taken,
            behavior: &behavior,
            cuts: Some(&cuts),
            bootstrap: None,
            bootstrap_roots: Some(&ids),
        };
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::Boltzmann(0.4),
            Rule::Elite(3),
        ] {
            let table = RootReadout {
                actions: width,
                scores: &q,
                eligible: Some(&mask),
                visits: Some(&counts),
                critic: Some(&v),
                rule,
                workers: 3,
            };
            let frozen = path.from_roots(table)?;
            let advantages = path.advantages_from_roots(table, 0.7)?;
            assert_eq!(table.returns(path, 0.7, 0.8)?, frozen.run(0.7, 0.8)?);
            assert_eq!(
                table.advantage_returns(path, 0.7, 0.8)?,
                advantages.run(1., 0.8)?
            );
            for mu in [None, Some(&behavior[..steps - lanes])] {
                let edges = TraceSteps {
                    lanes,
                    rewards: &rewards,
                    discounts: &discounts,
                    successors: roots,
                    next_actions: &next,
                    behavior: mu,
                };
                let expected = edges.from_roots(table)?.run(0.7, 0.8)?;
                assert_eq!(table.action_returns(edges, 0.7, 0.8)?, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn single_use_readout_retries_in_temporal_order_and_keeps_terminal_padding() {
    let m = f64::MAX;
    let mut table = RootReadout::new(2, &[0., -1., 0., f64::NAN], Rule::Argmax);
    table.eligible = Some(&[true, true, true, false]);
    let mut steps = TraceSteps {
        lanes: 1,
        rewards: &[2., -m, m],
        discounts: &[1., 1., 0.],
        successors: Some(&[0, 0, u32::MAX]),
        next_actions: &[0, 0],
        behavior: None,
    };
    assert_eq!(table.action_returns(steps, 1., 1.).unwrap(), [2., 0., m]);
    steps.successors = Some(&[1, u32::MAX, 0]);
    steps.next_actions = &[1, 2];
    let first = Err(Error::Transition { row: 0 });
    assert_eq!(table.action_returns(steps, 1., 1.), first);
    let mut v = VTraceSteps {
        lanes: 1,
        rewards: steps.rewards,
        discounts: steps.discounts,
        roots: steps.successors,
        actions: &[1, 0, 0],
        behavior: &[1., 1., 1.],
        cuts: None,
        bootstrap: None,
        bootstrap_roots: None,
    };
    assert_eq!(table.returns(v, 1., 1.), first);
    assert_eq!(table.advantage_returns(v, 1., 1.), first);
    v.roots = Some(&[0, 0, 0]);
    v.actions = &[0, 0, 0];
    // Unused roots are still validated before any lookup.
    table.eligible = None;
    assert_eq!(table.returns(v, 1., 1.), Err(Error::Numerical { row: 1 }));
    assert_eq!(
        table.action_returns(steps, 1., 1.),
        Err(Error::Numerical { row: 1 })
    );
    table.workers = 0;
    assert_eq!(table.advantage_returns(v, 1., 1.), Err(Error::Config));
}

#[test]
fn sparse_and_dense_rules_must_distinguish_padding_from_zero_mass() -> Result<(), Error> {
    let lanes = 66;
    let n = lanes * 33;
    let width = 32;
    let mask = (0..n * width).map(|i| i % width != 2).collect::<Vec<_>>();
    let q = (0..n * width)
        .map(|i| match i % width {
            0 => 1.,
            2 => f64::NAN,
            _ => -1.,
        })
        .collect::<Vec<_>>();
    let mut roots = RootReadout::new(width, &q, Rule::GREEDY);
    roots.eligible = Some(&mask);
    let fixed = roots.prepare()?;
    let ids = (0..n).map(|i| ((i * 3) % n) as u32).collect::<Vec<_>>();
    let mut selected = vec![1; n];
    let mut next = vec![1; n - lanes];
    let mu = vec![0.5; n];
    let rewards = vec![3.; n];
    let discounts = vec![1.; n];
    for index in [None, Some(ids.as_slice())] {
        for legal in [true, false] {
            selected[65] = if legal { 1 } else { 2 };
            selected[66] = if legal { 1 } else { u32::MAX };
            next[65] = if legal { 1 } else { 2 };
            next[66] = if legal { 1 } else { i32::MIN };
            let path = VTraceSteps {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                roots: index,
                actions: &selected,
                behavior: &mu,
                cuts: None,
                bootstrap: None,
                bootstrap_roots: None,
            };
            let actions = TraceSteps {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                successors: index,
                next_actions: &next,
                behavior: None,
            };
            let expected = |value| {
                if legal {
                    Ok(vec![value; n])
                } else {
                    Err(Error::Transition { row: 65 })
                }
            };
            assert_eq!(roots.returns(path, 1., 1.), expected(1.));
            assert_eq!(fixed.returns(path, 1., 1., 1), expected(1.));
            assert_eq!(roots.advantage_returns(path, 1., 1.), expected(0.));
            assert_eq!(fixed.advantage_returns(path, 1., 1., 1), expected(0.));
            assert_eq!(roots.action_returns(actions, 1., 1.), expected(4.));
            assert_eq!(fixed.action_returns(actions, 1., 1., 1), expected(4.));
        }
    }
    Ok(())
}

#[test]
fn earlier_terminations_cannot_hide_a_later_overflow() {
    for lanes in [1, 2, 64, 65, 66] {
        let n = 3 * lanes;
        let mut rewards = vec![0.; n];
        let mut discounts = vec![0.; n];
        rewards[lanes] = f64::MAX;
        rewards[2 * lanes] = f64::MAX;
        discounts[lanes] = 1.;
        let mut q = vec![0.; n];
        let taken = vec![0; n];
        let mu = vec![1.; n];
        let path = VTraceSteps {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            roots: None,
            actions: &taken,
            behavior: &mu,
            cuts: None,
            bootstrap: None,
            bootstrap_roots: None,
        };
        let table = RootReadout::new(1, &q, Rule::GREEDY);
        let fixed = table.prepare().unwrap();
        let expected = path.from_roots(table).unwrap().run(1., 1.);
        assert!(expected.is_err());
        assert_eq!(table.returns(path, 1., 1.), expected);
        assert_eq!(fixed.returns(path, 1., 1., 1), expected);
        let centered = path.advantages_from_roots(table, 1.).unwrap().run(1., 1.);
        assert!(centered.is_err());
        assert_eq!(table.advantage_returns(path, 1., 1.), centered);
        assert_eq!(fixed.advantage_returns(path, 1., 1., 1), centered);

        for action in [0, -1] {
            // Test both a continuation with an overflowing return and
            // a live bootstrap with an overflowing last addition.
            q[lanes] = if action == -1 { f64::MAX } else { 0. };
            let table = RootReadout::new(1, &q, Rule::GREEDY);
            let next = vec![action; n - lanes];
            let steps = TraceSteps {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                successors: None,
                next_actions: &next,
                behavior: None,
            };
            let expected = steps.from_roots(table).unwrap().run(1., 1.);
            assert!(expected.is_err());
            assert_eq!(table.action_returns(steps, 1., 1.), expected);
        }
    }
}

#[test]
fn contiguous_successors_respect_cuts_and_padding_across_chunks() -> Result<(), Error> {
    const WIDTH: usize = 16;
    for lanes in [25, 64, 66, 128] {
        let n = lanes * 129;
        let mask = (0..n * WIDTH).map(|i| i % WIDTH != 8).collect::<Vec<_>>();
        let scores = (0..n * WIDTH)
            .map(|i| {
                if mask[i] {
                    (i % 37) as f64 - 18.
                } else {
                    f64::NAN
                }
            })
            .collect::<Vec<_>>();
        let mut table = RootReadout::new(WIDTH, &scores, Rule::Boltzmann(0.5));
        table.eligible = Some(&mask);
        let batch = table.prepare()?;
        let a = (0..n).map(|i| (i % 7) as u32).collect::<Vec<_>>();
        let r = (0..n).map(|i| (i % 23) as f64 - 8.).collect::<Vec<_>>();
        let d = (0..n)
            .map(|i| {
                if i % 11 == 0 || i >= n - lanes {
                    0.
                } else {
                    0.9
                }
            })
            .collect::<Vec<_>>();
        let cut = (0..n)
            .map(|i| i % 13 == 0 || i % lanes == 0)
            .collect::<Vec<_>>();
        let bootstrap = (0..n)
            .map(|i| {
                if cut[i] && d[i] != 0. {
                    -r[i]
                } else {
                    f64::NAN
                }
            })
            .collect::<Vec<_>>();
        let mu = (0..n)
            .map(|i| (i % 4 + 1) as f64 * 0.125)
            .collect::<Vec<_>>();
        let path = VTraceSteps {
            lanes,
            rewards: &r,
            discounts: &d,
            roots: None,
            actions: &a,
            behavior: &mu,
            cuts: None,
            bootstrap: None,
            bootstrap_roots: None,
        };
        for steps in [
            path,
            VTraceSteps {
                cuts: Some(&cut),
                bootstrap: Some(&bootstrap),
                ..path
            },
        ] {
            let targets = batch.vtrace(steps, 1)?.run(0.9, 0.7)?;
            let centered = batch.advantages(steps, 0.9, 1)?.run(1., 0.7)?;
            for threads in [1, 3] {
                assert_eq!(batch.returns(steps, 0.9, 0.7, threads)?, targets);
                assert_eq!(batch.advantage_returns(steps, 0.9, 0.7, threads)?, centered);
            }
            assert_eq!(table.returns(steps, 0.9, 0.7)?, targets);
            assert_eq!(table.advantage_returns(steps, 0.9, 0.7)?, centered);
        }

        // Prefetch and lookup can both see sentinels on terminal edges.
        let ids = (0..n)
            .map(|i| if d[i] == 0. { u32::MAX } else { i as u32 })
            .collect::<Vec<_>>();
        let next = (0..n - lanes)
            .map(|i| {
                if d[i] == 0. {
                    i32::MIN
                } else if cut[i] {
                    -1
                } else {
                    a[i] as i32
                }
            })
            .collect::<Vec<_>>();
        let steps = TraceSteps {
            lanes,
            rewards: &r,
            discounts: &d,
            successors: Some(&ids),
            next_actions: &next,
            behavior: Some(&mu[..n - lanes]),
        };
        let expected = batch.traces(steps, 1)?.run(0.9, 0.7)?;
        assert_eq!(batch.action_returns(steps, 0.9, 0.7, 3)?, expected);
        assert_eq!(table.action_returns(steps, 0.9, 0.7)?, expected);
    }
    Ok(())
}

#[test]
fn recorded_observations_use_the_current_table_for_live_bootstraps() -> Result<(), Error> {
    let first = RootReadout::new(2, &[2., 4., 1., 1.], Rule::GREEDY).prepare()?;
    let current = RootReadout::new(2, &[7., 9., 3., 2.], Rule::Visits).prepare()?;
    let mut final_ids = [1, u32::MAX];
    let mut rewards = [1., 8.];
    let record = {
        let path = VTraceSteps {
            lanes: 1,
            rewards: &rewards,
            discounts: &[1., 0.],
            roots: None,
            actions: &[0, 1],
            behavior: &[0.5, 0.5],
            cuts: Some(&[true, false]),
            bootstrap: None,
            bootstrap_roots: Some(&final_ids),
        };
        assert_eq!(
            first
                .record(VTraceSteps {
                    rewards: &[],
                    ..path
                })
                .err(),
            Some(Error::Dimensions)
        );
        first.record(path)?
    };
    final_ids[0] = u32::MAX;
    rewards[0] = f64::NAN;
    let steps = record.as_steps();
    assert!(steps.roots.is_none());
    assert_eq!(record.shape(), (2, 1, 1));
    assert_ne!(steps.bootstrap_roots, Some(final_ids.as_slice()));
    assert_eq!(steps.rewards, [1., 8.]);
    assert!(rewards[0].is_nan());
    assert_eq!(first.returns(steps, 1., 1., 1)?, [4., 8.]);
    assert_eq!(current.returns(steps, 1., 1., 2)?, [3.5, 8.]);
    let mut missing = [u32::MAX; 2];
    missing[1] = 1;
    let bad = first.record(VTraceSteps {
        bootstrap_roots: Some(&missing),
        ..steps
    })?;
    // The first policy ignores a zero-mass action. A new policy can
    // activate it and must recheck the saved final observation.
    assert_eq!(first.returns(bad.as_steps(), 1., 1., 1)?, [4., 8.]);
    assert_eq!(
        current.returns(bad.as_steps(), 1., 1., 1),
        Err(Error::Transition { row: 0 })
    );
    Ok(())
}
