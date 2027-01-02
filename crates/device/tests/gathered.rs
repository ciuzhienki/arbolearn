//! Frozen single- and two-player roots use a vector scan when a lane strip fits.
//! Compare the result to independent edge preparation, including
//! partial strips, resets and inputs that require checked fallback.

use arbolearn::root::Rule;
use arbolearn_device::{RootScores, TraceSteps, VTraceSteps};

fn compare(x: &[f64], y: &[f64]) {
    assert_eq!(x.len(), y.len());
    for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
        assert!((a - b).abs() <= 1e-13 * (1. + b.abs()), "{i} {a} {b}");
    }
}

#[test]
fn batched_state_lookups_preserve_cuts_zero_discounts_and_first_error() {
    for lanes in [7, 8, 9, 10, 11, 12, 16, 31, 64, 128, 129, 132, 256, 513] {
        let n = 7 * lanes;
        let roots = RootScores {
            actions: 8,
            scores: (0..8 * n)
                .map(|i| ((i * 23) % 41) as f64 / 7. - 2.)
                .collect(),
            visits: vec![1; 8 * n],
            eligible: (0..8 * n).map(|i| i % 8 != 7).collect(),
        }
        .into_decisions(Rule::Boltzmann(1.), 1)
        .unwrap();
        let ids: Vec<_> = (0..n).map(|i| ((i * 19 + 8) % n) as u32).collect();
        let actions: Vec<_> = (0..n).map(|i| (i % 7) as u32).collect();
        let rewards: Vec<_> = (0..n).map(|i| ((i * 17) % 37) as f64 / 19. - 1.).collect();
        let discounts: Vec<_> = (0..n)
            .map(|i| if i % 27 == 0 { 0. } else { 0.95 })
            .collect();
        let mu: Vec<_> = (0..n)
            .map(|i| if i % 2 == 0 { 0.01 } else { 0.75 })
            .collect();
        let cuts: Vec<_> = (0..n).map(|i| i % 9 == 1).collect();
        let end: Vec<_> = (0..n)
            .map(|i| if discounts[i] == 0. { f64::NAN } else { 1.25 })
            .collect();
        let end_ids: Vec<_> = (0..n)
            .map(|i| {
                if discounts[i] == 0. {
                    u32::MAX
                } else {
                    ids[n - 1 - i]
                }
            })
            .collect();
        for ordered in [false, true] {
            for segmented in [false, true] {
                for indexed in [false, true] {
                    let data = VTraceSteps {
                        lanes,
                        rewards: &rewards,
                        discounts: &discounts,
                        roots: (!ordered).then_some(&ids),
                        actions: &actions,
                        behavior: &mu,
                        cuts: segmented.then_some(&cuts),
                        bootstrap: (!indexed).then_some(&end),
                        bootstrap_roots: indexed.then_some(&end_ids),
                    };
                    let recording = roots.record(data).unwrap();
                    for (gamma, lambda) in [(0.97, 0.85), (0., 1.), (1., 1.)] {
                        let v = roots.vtrace(data, 1).unwrap().run(gamma, lambda).unwrap();
                        let a = roots
                            .advantages(data, gamma, 1)
                            .unwrap()
                            .run(1., lambda)
                            .unwrap();
                        for threads in [1, 3] {
                            compare(&roots.returns(data, gamma, lambda, threads).unwrap(), &v);
                            compare(
                                &recording.returns(&roots, gamma, lambda, threads).unwrap(),
                                &v,
                            );
                            compare(
                                &recording
                                    .advantage_returns(&roots, gamma, lambda, threads)
                                    .unwrap(),
                                &a,
                            );
                            compare(
                                &roots
                                    .advantage_returns(data, gamma, lambda, threads)
                                    .unwrap(),
                                &a,
                            );
                        }
                    }
                    let mut bad = actions.clone();
                    bad[lanes + 1] = 7;
                    bad[n - 1] = u32::MAX;
                    let invalid = VTraceSteps {
                        actions: &bad,
                        ..data
                    };
                    let Err(err) = roots.vtrace(invalid, 1) else {
                        panic!("invalid slot accepted")
                    };
                    assert_eq!(roots.returns(invalid, 0.97, 0.85, 1).unwrap_err(), err);
                    assert_eq!(
                        roots.advantage_returns(invalid, 0.97, 0.85, 3).unwrap_err(),
                        err
                    );
                }
            }
        }
    }
}

#[test]
fn batched_action_lookups_check_only_live_successors_in_time_order() {
    for lanes in [8, 16, 20, 128, 132, 256] {
        let n = 10 * lanes;
        let m = n - lanes;
        let roots = RootScores {
            actions: 8,
            scores: (0..8 * n)
                .map(|i| ((i * 23) % 41) as f64 / 7. - 2.)
                .collect(),
            visits: vec![1; 8 * n],
            eligible: (0..8 * n).map(|i| i % 8 != 7).collect(),
        }
        .into_decisions(Rule::Boltzmann(1.), 1)
        .unwrap();
        let ids: Vec<_> = (0..n)
            .map(|i| {
                if i % 19 == 0 {
                    u32::MAX
                } else {
                    ((i * 37 + 11) % n) as u32
                }
            })
            .collect();
        let actions: Vec<_> = (0..m)
            .map(|i| {
                if i % 19 == 0 {
                    i32::MIN
                } else if i % 13 == 0 {
                    -1
                } else {
                    (i % 7) as i32
                }
            })
            .collect();
        let rewards: Vec<_> = (0..n).map(|i| ((i * 17) % 37) as f64 / 19. - 1.).collect();
        let discounts: Vec<_> = (0..n)
            .map(|i| if i % 19 == 0 { 0. } else { 0.95 })
            .collect();
        let mu: Vec<_> = (0..m)
            .map(|i| {
                if actions[i] < 0 {
                    f64::NAN
                } else if i % 2 == 0 {
                    f64::from_bits(1)
                } else {
                    0.75
                }
            })
            .collect();
        for ordered in [false, true] {
            for retrace in [false, true] {
                let data = TraceSteps {
                    lanes,
                    rewards: &rewards,
                    discounts: &discounts,
                    successors: (!ordered).then_some(&ids),
                    next_actions: &actions,
                    behavior: retrace.then_some(&mu),
                };
                let batch = roots.traces(data, 1).unwrap();
                for (gamma, lambda) in [(0.97, 0.85), (0., 1.), (1., 1.), (0.99, 0.)] {
                    let expected = batch.run(gamma, lambda).unwrap();
                    for threads in [1, 3] {
                        compare(
                            &roots.action_returns(data, gamma, lambda, threads).unwrap(),
                            &expected,
                        );
                        let recording = roots.record_actions(data).unwrap();
                        compare(
                            &recording.returns(&roots, gamma, lambda, threads).unwrap(),
                            &expected,
                        );
                    }
                }
                let mut bad = actions.clone();
                bad[2] = 7;
                bad[m - 1] = -2;
                let mut behavior = mu.clone();
                behavior[1] = if retrace { 0. } else { 0.5 };
                for invalid in [
                    TraceSteps {
                        next_actions: &bad,
                        ..data
                    },
                    TraceSteps {
                        next_actions: &bad,
                        behavior: Some(&behavior),
                        ..data
                    },
                ] {
                    let Err(err) = roots.traces(invalid, 1) else {
                        panic!("invalid action accepted")
                    };
                    for threads in [1, 3] {
                        assert_eq!(
                            roots.action_returns(invalid, 0., 1., threads).unwrap_err(),
                            err
                        );
                        let stored = roots.record_actions(invalid).unwrap();
                        assert_eq!(stored.returns(&roots, 0., 1., threads).unwrap_err(), err);
                    }
                }
            }
        }
    }
}

#[test]
fn recordings_read_fresh_support_and_recompute_offsets_when_width_changes() {
    let lanes = 128;
    let n = 16 * lanes;
    let decisions = |width: usize, exclude: Option<usize>, bias: f64| {
        RootScores {
            actions: width,
            scores: (0..n * width).map(|i| bias + (i % 31) as f64).collect(),
            visits: vec![1; n * width],
            eligible: (0..n * width).map(|i| exclude != Some(i)).collect(),
        }
        .into_decisions(Rule::Argmax, 1)
        .unwrap()
    };
    let original = decisions(8, None, 0.);
    let rewards = vec![0.5; n];
    let discounts = vec![0.99; n];
    let actions: Vec<_> = (0..n).map(|i| (i % 8) as u32).collect();
    let behavior = vec![0.7; n];
    let ids: Vec<_> = (0..n as u32).rev().collect();
    let end = vec![2.; n];
    for roots in [None, Some(ids.as_slice())] {
        let data = VTraceSteps {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            actions: &actions,
            behavior: &behavior,
            roots,
            cuts: None,
            bootstrap: Some(&end),
            bootstrap_roots: None,
        };
        let recording = original.record(data).unwrap();
        for snapshot in [decisions(8, None, 3.), decisions(9, None, 6.)] {
            let v = snapshot.vtrace(data, 1).unwrap().run(1., 0.5).unwrap();
            let a = snapshot
                .advantages(data, 1., 1)
                .unwrap()
                .run(1., 0.5)
                .unwrap();
            compare(&recording.returns(&snapshot, 1., 0.5, 1).unwrap(), &v);
            compare(
                &recording.advantage_returns(&snapshot, 1., 0.5, 1).unwrap(),
                &a,
            );
        }
        let i = lanes + 1;
        let id = roots.map_or(i, |xs| xs[i] as usize);
        let masked = decisions(8, Some(id * 8 + actions[i] as usize), 0.);
        let Err(err) = masked.vtrace(data, 1) else {
            panic!("masked slot accepted")
        };
        assert_eq!(recording.returns(&masked, 1., 1., 1), Err(err.clone()));
        assert_eq!(recording.advantage_returns(&masked, 1., 1., 1), Err(err));

        let next: Vec<_> = actions.iter().take(n - lanes).map(|&a| a as i32).collect();
        let edges = TraceSteps {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            next_actions: &next,
            behavior: Some(&behavior[..n - lanes]),
            successors: roots,
        };
        let stored = original.record_actions(edges).unwrap();
        for snapshot in [decisions(8, None, -7.), decisions(10, None, 0.2)] {
            let expected = snapshot.traces(edges, 1).unwrap().run(1., 0.5).unwrap();
            compare(&stored.returns(&snapshot, 1., 0.5, 1).unwrap(), &expected);
        }
        let Err(err) = masked.traces(edges, 1) else {
            panic!("masked successor accepted")
        };
        assert_eq!(stored.returns(&masked, 1., 0.5, 1), Err(err));
    }
}

#[test]
fn paired_payoffs_share_the_ratio_without_interchanging_players_or_lanes() {
    use arbolearn_device::VectorTargets;
    for lanes in [7, 8, 9, 10, 11, 12, 16, 31, 64, 128, 129, 132, 256, 513] {
        let n = lanes * (2 + 2048 / lanes);
        let values = (0..n * 2)
            .map(|i| ((i * 29) % 131) as f64 / 17. - 3.)
            .collect::<Vec<_>>();
        let policy = (0..n)
            .flat_map(|i| {
                let p = (i % 11) as f64 / 10.;
                [p, 0., 1. - p]
            })
            .collect::<Vec<_>>();
        let labels = VectorTargets {
            actions: 3,
            players: 2,
            value: values,
            policy,
        };
        let roots = labels.decisions().unwrap();
        let ids = (0..n)
            .map(|i| ((i * 193 + 17) % n) as u32)
            .collect::<Vec<_>>();
        let acts = (0..n).map(|i| (i % 3) as u32).collect::<Vec<_>>();
        let rewards = (0..2 * n)
            .map(|i| (i % 83) as f64 / 13. - 3.)
            .collect::<Vec<_>>();
        let cuts = (0..n).map(|i| i % 29 == 7).collect::<Vec<_>>();
        let behavior = (0..n)
            .map(|i| ((i % 31) + 1) as f64 / 32.)
            .collect::<Vec<_>>();
        let discounts = (0..n)
            .map(|i| if i % 23 == 4 { 0. } else { 0.975 })
            .collect::<Vec<_>>();
        let end = (0..n * 2)
            .map(|i| {
                if discounts[i / 2] == 0. {
                    f64::NAN
                } else {
                    (i % 17) as f64 - 4.
                }
            })
            .collect::<Vec<_>>();
        for indexed in [false, true] {
            for resets in [false, true] {
                let steps = VTraceSteps {
                    lanes,
                    rewards: &rewards,
                    discounts: &discounts,
                    roots: indexed.then_some(ids.as_slice()),
                    actions: &acts,
                    behavior: &behavior,
                    cuts: resets.then_some(cuts.as_slice()),
                    bootstrap: Some(&end),
                    bootstrap_roots: None,
                };
                let path = roots.record(steps).unwrap();
                for (gamma, lambda) in [(0.97, 0.85), (0., 0.5), (1., 1.), (1., 0.)] {
                    let state = roots.vtrace(steps, 1).unwrap().run(gamma, lambda).unwrap();
                    let advantage = roots
                        .advantages(steps, gamma, 1)
                        .unwrap()
                        .run(1., lambda)
                        .unwrap();
                    for w in [1, 3] {
                        compare(&roots.returns(steps, gamma, lambda, w).unwrap(), &state);
                        compare(
                            &roots.advantage_returns(steps, gamma, lambda, w).unwrap(),
                            &advantage,
                        );
                        compare(&path.returns(&roots, gamma, lambda, w).unwrap(), &state);
                        compare(
                            &path.advantage_returns(&roots, gamma, lambda, w).unwrap(),
                            &advantage,
                        );
                    }
                }
                let mut bad = rewards.clone();
                bad[1] = f64::NAN;
                let invalid = VTraceSteps {
                    rewards: &bad,
                    ..steps
                };
                let err = roots.vtrace(invalid, 1).err().unwrap();
                assert_eq!(roots.returns(invalid, 0.95, 0.9, 1).unwrap_err(), err);
                let path = roots.record(invalid).unwrap();
                assert_eq!(
                    path.advantage_returns(&roots, 0.95, 0.9, 1).unwrap_err(),
                    err
                );
            }
        }
    }
}
