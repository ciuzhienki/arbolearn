//! Reanalyze real transitions under several policies on the same frozen root evidence.

use arbolearn::root::Rule;
use arbolearn_device::{Error, RootScores, TraceSteps, VTraceColumns, VTraceSteps};

#[path = "root_traces/invalid.rs"]
mod invalid;
#[path = "root_traces/segments.rs"]
mod segments;

fn roots() -> RootScores {
    RootScores {
        actions: 3,
        scores: vec![1., 3., f64::NAN, 4., -2., 6., -1., f64::NAN, -3.],
        visits: vec![1, 3, 0, 1, 3, 4, 1, 0, 1],
        eligible: vec![true, true, false, true, true, true, true, false, true],
    }
}

#[test]
fn follow_entering_edges_with_repeated_successors_and_cuts() {
    let scores = roots();
    #[cfg(feature = "cuda")]
    let mut resident = arbolearn_device::cuda::CudaRootBatch::from_scores(
        3,
        &scores.scores,
        Some(&scores.visits),
        Some(&scores.eligible),
        0,
    )
    .unwrap();
    for (time, lanes) in [(1, 1), (2, 3), (75, 7), (519, 3), (2048, 1)] {
        let n = time * lanes;
        let reward = (0..n).map(|i| (i % 5) as f64 - 2.).collect::<Vec<_>>();
        let d = (0..n)
            .map(|i| {
                if i % 19 == 3 {
                    0.
                } else if i % 5 == 0 {
                    0.8
                } else {
                    1.
                }
            })
            .collect::<Vec<_>>();
        let next = (0..n)
            .map(|i| {
                if d[i] == 0. {
                    u32::MAX
                } else {
                    ((i * 17 + 3) % 3) as u32
                }
            })
            .collect::<Vec<_>>();
        let slots = (0..n - lanes)
            .map(|i| {
                if d[i] == 0. {
                    -7
                } else if i % 17 == 6 {
                    -1
                } else if i % 2 == 0 {
                    0
                } else if next[i] == 2 {
                    2
                } else {
                    1
                }
            })
            .collect::<Vec<_>>();
        let mu = slots
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                if a < 0 {
                    f64::NAN
                } else if i % 3 == 0 {
                    0.75
                } else {
                    0.125
                }
            })
            .collect::<Vec<_>>();
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.25),
            Rule::Boltzmann(0.9),
            Rule::Elite(2),
        ] {
            let targets = scores.targets(rule, 1).unwrap();
            for behavior in [None, Some(mu.as_slice())] {
                let steps = TraceSteps {
                    lanes,
                    rewards: &reward,
                    discounts: &d,
                    next_actions: &slots,
                    successors: Some(&next),
                    behavior,
                };
                let batch = steps.from_search(&scores, rule, 3).unwrap();
                assert_eq!(batch.shape(), (time, lanes));
                #[cfg(feature = "cuda")]
                let mut gpu = resident.traces(steps, rule).unwrap();
                #[cfg(feature = "cuda")]
                resident.run(Rule::EpsilonGreedy(1.)).unwrap();
                for (gamma, lambda) in [(0., 1.), (0.7, 0.), (0.99, 0.93), (1., 1.)] {
                    let mut expected = reward.clone();
                    for i in (0..n).rev() {
                        if d[i] == 0. {
                            continue;
                        }
                        let root = next[i] as usize;
                        let mut value = targets.value[root];
                        if i < n - lanes && slots[i] >= 0 {
                            let index = root * 3 + slots[i] as usize;
                            let pi = targets.policy[index];
                            let c = lambda * (pi / behavior.map_or(1., |b| b[i])).min(1.);
                            value += c * (expected[i + lanes] - scores.scores[index]);
                        }
                        expected[i] += gamma * d[i] * value;
                    }
                    let check = |actual: Vec<f64>| {
                        assert_eq!(actual.len(), n);
                        for (i, (&x, &y)) in actual.iter().zip(&expected).enumerate() {
                            assert!(
                                (x - y).abs() <= 1e-10 * y.abs().max(1.),
                                "row {i} {x} vs {y}, {rule:?}"
                            );
                        }
                    };
                    check(batch.run(gamma, lambda).unwrap());
                    #[cfg(feature = "cuda")]
                    check(gpu.run(gamma, lambda).unwrap());
                }
            }
        }
    }
}

#[test]
fn a_missing_live_action_is_not_a_zero_probability_estimate() {
    let scores = roots();
    #[cfg(feature = "cuda")]
    let mut resident = arbolearn_device::cuda::CudaRootBatch::from_scores(
        3,
        &scores.scores,
        Some(&scores.visits),
        Some(&scores.eligible),
        0,
    )
    .unwrap();
    let clean = TraceSteps {
        lanes: 1,
        rewards: &[1., 2., 3.],
        discounts: &[1., 1., 1.],
        successors: None,
        next_actions: &[0, 1],
        behavior: None,
    };
    let ok = clean
        .from_search(&scores, Rule::GREEDY, 1)
        .unwrap()
        .run(1., 1.)
        .unwrap();
    assert_eq!(ok, [4., 8., 2.]);
    for (steps, err) in invalid::successors(clean) {
        assert_eq!(
            steps.from_search(&scores, Rule::GREEDY, 1).err(),
            Some(err.clone())
        );
        #[cfg(feature = "cuda")]
        assert_eq!(resident.traces(steps, Rule::GREEDY).err(), Some(err));
    }
    #[cfg(feature = "cuda")]
    assert_eq!(
        resident
            .traces(clean, Rule::GREEDY)
            .unwrap()
            .run(1., 1.)
            .unwrap(),
        ok
    );
}

#[test]
fn gather_keeps_time_order_and_reports_the_first_illegal_slot_across_workers() {
    let width = 65;
    let rows = 1024;
    let n = 4097 * 3;
    let scores = (0..width * rows)
        .map(|i| (i % 37) as f64 / 4.)
        .collect::<Vec<_>>();
    let eligible = (0..scores.len())
        .map(|i| i % width != 1)
        .collect::<Vec<_>>();
    let ids = (0..n).map(|i| (i * 237 % rows) as u32).collect::<Vec<_>>();
    let d = (0..n)
        .map(|i| if i % 19 == 0 { 0. } else { 0.9 })
        .collect::<Vec<_>>();
    let slots = vec![2; n - 3];
    let steps = TraceSteps {
        lanes: 3,
        rewards: &vec![0.25; n],
        discounts: &d,
        successors: Some(&ids),
        next_actions: &slots,
        behavior: None,
    };
    let read = |s: TraceSteps<'_>, workers| {
        s.from_scores(
            width,
            &scores,
            None,
            Some(&eligible),
            Rule::Boltzmann(0.5),
            workers,
        )?
        .run(0.96, 0.85)
    };
    let expected = read(steps, 1).unwrap();
    assert_eq!(expected, read(steps, 4).unwrap());
    let mut slots = slots.clone();
    slots[0] = 1; // Masked slots on terminal transitions are irrelevant.
    slots[3679] = 1;
    slots[10682] = 1;
    for count in [1, 2, 4] {
        let invalid = TraceSteps {
            next_actions: &slots,
            ..steps
        };
        assert_eq!(read(invalid, count), Err(Error::Transition { row: 3679 }));
    }
}

#[test]
fn current_slots_and_boundaries_use_one_root_snapshot() {
    let table = roots();
    let ids = [0, 1, 2, 1, 0, 2, 1, 0];
    let choices = [1, 2, 0, 1, 0, 2, 2, 0];
    let boot = [f64::NAN, 17., 0., 0., 0., 0., -3., 4.];
    let cuts = [false, true, false, false, false, false, false, false];
    let data = VTraceSteps {
        bootstrap_roots: None,
        lanes: 2,
        rewards: &[1., 2., 3., 4., 5., 6., 7., 8.],
        discounts: &[1., 0.5, 1., 0., 0.6, 1., 1., 1.],
        roots: Some(&ids),
        actions: &choices,
        behavior: &[0.3, 0.4, 0.5, 0.5, 0.2, 1., 0.25, 0.5],
        cuts: Some(&cuts),
        bootstrap: Some(&boot),
    };
    #[cfg(feature = "cuda")]
    let mut resident = arbolearn_device::cuda::CudaRootBatch::from_scores(
        3,
        &table.scores,
        Some(&table.visits),
        Some(&table.eligible),
        0,
    )
    .unwrap();
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::Boltzmann(0.5),
        Rule::Elite(2),
        Rule::EpsilonGreedy(0.1),
    ] {
        let root = table.targets(rule, 1).unwrap();
        let values = ids.map(|id| root.value[id as usize]);
        let target = std::array::from_fn::<_, 8, _>(|i| {
            root.policy[ids[i] as usize * 3 + choices[i] as usize]
        });
        let next = std::array::from_fn::<_, 8, _>(|i| {
            if i + 2 >= 8 || cuts[i] {
                boot[i]
            } else {
                values[i + 2]
            }
        });
        let projected = VTraceColumns {
            lanes: 2,
            rewards: data.rewards,
            discounts: data.discounts,
            values: &values,
            next_values: &next,
            target: Some(&target),
            behavior: Some(data.behavior),
            cuts: Some(&cuts),
        };
        let prepared = data.from_search(&table, rule, 4).unwrap();
        #[cfg(feature = "cuda")]
        let mut gpu = resident.vtrace(data, rule).unwrap();
        let centered = data.advantages_from_search(&table, rule, 0.92, 4).unwrap();
        #[cfg(feature = "cuda")]
        let mut edges = resident.advantages(data, rule, 0.92).unwrap();
        for lambda in [0., 0.63, 1.] {
            let expected = projected.advantages(0.92, lambda).unwrap();
            assert_eq!(centered.run(1., lambda).unwrap(), expected);
            #[cfg(feature = "cuda")]
            for (a, b) in edges.run(1., lambda).unwrap().iter().zip(expected) {
                assert!((a - b).abs() < 1e-11);
            }
            let expected = projected.run(0.92, lambda).unwrap();
            let actual = prepared.run(0.92, lambda).unwrap();
            assert_eq!(expected, actual);
            #[cfg(feature = "cuda")]
            for (a, b) in gpu.run(0.92, lambda).unwrap().iter().zip(expected) {
                assert!((a - b).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn resident_interpolation_matches_the_terminal_vtrace_edge() {
    // Rounding 0.3 * 0.9 before subtracting 0.27 gives zero, while a
    // fused operation leaves a nonzero residual. Exercise both endpoints.
    check_resident_interpolation(
        [-0.27, 0.27, 0.63, -0.63],
        [0.63, -0.63, -0.27, 0.27],
        [[3, 7], [3, 7], [7, 3], [7, 3]],
    );
}

#[test]
fn resident_interpolation_with_opposite_extremes() {
    // All differences overflow. The final pair nearly cancels when the
    // selected action has probability 3/7 and the reward is opposite.
    let m = f64::MAX;
    check_resident_interpolation(
        [m, -m, 0.75 * m, -0.75 * m],
        [-m, m, -m, m],
        [[1, 1], [1, 1], [3, 4], [3, 4]],
    );
}

fn check_resident_interpolation(values: [f64; 4], rewards: [f64; 4], visits: [[u32; 2]; 4]) {
    use arbolearn::{rl::returns::VTrace, utility::Backup};

    let scores = values.map(|v| [v; 2]);
    let scores = scores.as_flattened();
    let counts = Some(visits.as_flattened());
    // Check the root separately. Visits divides integer counts, and
    // identical action scores give that exact score even near MAX.
    let policy = visits.map(|row| {
        let total = f64::from(row[0] + row[1]);
        row.map(|count| f64::from(count) / total)
    });
    let target = policy.map(|[p, _]| p);
    let projected =
        arbolearn_device::TargetColumns::from_scores(2, scores, counts, None, Rule::Visits)
            .unwrap();
    assert_eq!(projected.value, values);
    assert_eq!(projected.policy, policy.as_flattened());
    let steps = VTraceSteps {
        lanes: 4,
        rewards: &rewards,
        discounts: &[0.; 4],
        roots: None,
        actions: &[0; 4],
        behavior: &[1.; 4],
        cuts: None,
        bootstrap: None,
        bootstrap_roots: None,
    };
    let expected = std::array::from_fn::<_, 4, _>(|i| {
        VTrace {
            value: values[i],
            target: target[i],
            behavior: 1.,
        }
        .edge(Backup {
            reward: rewards[i],
            discount: 0.,
        })
        .unwrap()
        .reward
    });
    let columns = VTraceColumns {
        lanes: 4,
        rewards: &rewards,
        discounts: steps.discounts,
        values: &values,
        next_values: &[0.; 4],
        target: Some(&target),
        behavior: Some(steps.behavior),
        cuts: None,
    };
    assert_eq!(columns.run(1., 1.).unwrap(), expected);
    let frozen = steps
        .from_scores(2, scores, counts, None, Rule::Visits, 1)
        .unwrap();
    assert_eq!(frozen.run(1., 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    {
        let mut resident =
            arbolearn_device::cuda::CudaRootBatch::from_scores(2, scores, counts, None, 0).unwrap();
        assert_eq!(resident.run(Rule::Visits).unwrap(), projected);
        let mut gpu = resident.vtrace(steps, Rule::Visits).unwrap();
        assert_eq!(gpu.run(1., 1.).unwrap(), expected);
        assert_eq!(gpu.run_compensated(1., 1.).unwrap(), expected);
    }
}

#[test]
fn terminal_decisions_require_support_but_closed_edges_ignore_missing_bootstraps() {
    let table = roots();
    let batch = VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        rewards: &[0., 1., 2.],
        discounts: &[1., 0., 1.],
        roots: None,
        actions: &[0, 1, 0],
        behavior: &[0.5, 0.5, 0.25],
        cuts: None,
        bootstrap: None,
    };
    let rule = Rule::GREEDY;
    let closed = VTraceSteps {
        actions: &[0, 1, 2],
        ..batch
    };
    let check = |steps: VTraceSteps<'_>| {
        steps
            .from_search(&table, rule, 1)
            .and_then(|x| x.run(1., 1.))
    };
    assert_eq!(check(closed).unwrap(), [3., 6., -1.]);
    #[cfg(feature = "cuda")]
    let mut resident = arbolearn_device::cuda::CudaRootBatch::from_scores(
        3,
        &table.scores,
        Some(&table.visits),
        Some(&table.eligible),
        0,
    )
    .unwrap();
    for (bad, error) in invalid::decisions(batch) {
        assert_eq!(check(bad).err(), Some(error.clone()));
        #[cfg(feature = "cuda")]
        assert_eq!(resident.vtrace(bad, rule).err(), Some(error));
    }
    #[cfg(feature = "cuda")]
    assert_eq!(
        resident.vtrace(closed, rule).unwrap().run(1., 1.).unwrap(),
        [3., 6., -1.]
    );
}

#[test]
fn evaluating_tied_actions_preserves_the_known_mean_on_retrace() {
    use arbolearn_device::RootReadout;
    let q = 2_f64.powi(54);
    let critic = [q, 2. - q];
    let table = RootReadout::new(2, &[0., 0.], Rule::GREEDY).with_critic(&critic);
    for lanes in [1, 16, 31, 128, 132] {
        let rewards = [vec![0.; lanes], vec![q + 4.; lanes]].concat();
        let discounts = [vec![1.; lanes], vec![0.; lanes]].concat();
        let steps = TraceSteps {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            successors: Some(&vec![0; 2 * lanes]),
            next_actions: &vec![0; lanes],
            behavior: Some(&vec![0.5; lanes]),
        };
        let expected = [vec![5.; lanes], vec![q + 4.; lanes]].concat();
        assert_eq!(
            steps.from_roots(table).unwrap().run(1., 1.).unwrap(),
            expected
        );
        assert_eq!(table.action_returns(steps, 1., 1.).unwrap(), expected);
    }
}
