//! Compare a shared prediction with the same number supplied independently at both endpoints.

use super::{Error, Rule};
use arbolearn_device::{TraceBatch, TraceSteps, VTraceColumns, VTraceSteps};

// Independently encode the clipped branch as an action-value trace with one legal action.
// The general action gather keeps separate Q and V, even when both columns happen to agree.
fn independent(steps: VTraceSteps<'_>, values: &[f64], next: &[f64], cuts: &[bool]) -> TraceBatch {
    let n = values.len();
    let mut rewards = Vec::with_capacity(n);
    let mut discounts = Vec::with_capacity(n);
    let mut successors = Vec::with_capacity(n);
    for i in 0..n {
        let ratio = 0.5 / steps.behavior[i];
        rewards.push(values[i] + ratio * (steps.rewards[i] - values[i]));
        discounts.push(ratio);
        successors.push(if next[i] == 6. {
            2
        } else {
            u32::from(next[i] == -1.)
        });
    }
    let actions: Vec<_> = cuts[..n - steps.lanes]
        .iter()
        .map(|&cut| -i32::from(cut))
        .collect();
    TraceSteps {
        lanes: steps.lanes,
        rewards: &rewards,
        discounts: &discounts,
        successors: Some(&successors),
        next_actions: &actions,
        behavior: None,
    }
    .from_scores(1, &[2., -1., 6.], None, None, Rule::GREEDY, 1)
    .unwrap()
}

#[test]
fn ordinary_and_compensated_scans_preserve_the_independent_reference() {
    for (steps, lanes, split) in [
        (1, 1, false),
        (17, 5, true),
        (4097, 9, false),
        (4097, 9, true),
    ] {
        let n = steps * lanes;
        let roots: Vec<_> = (0..n).map(|i| (i % 2) as u32).collect();
        let values: Vec<_> = roots
            .iter()
            .map(|&i| if i == 0 { 2. } else { -1. })
            .collect();
        let cuts: Vec<_> = (0..n).map(|i| split && (i / lanes) % 13 == 4).collect();
        let next: Vec<_> = (0..n)
            .map(|i| {
                if cuts[i] || i + lanes >= n {
                    6.
                } else {
                    values[i + lanes]
                }
            })
            .collect();
        let rewards: Vec<_> = (0..n).map(|i| ((i * 71 % 97) as f64 - 44.) / 8.).collect();
        let behavior: Vec<_> = (0..n).map(|i| if i % 7 == 0 { 1. } else { 0.5 }).collect();
        let shared = VTraceSteps {
            lanes,
            rewards: &rewards,
            discounts: &vec![1.; n],
            behavior: &behavior,
            actions: &vec![0; n],
            roots: Some(&roots),
            cuts: Some(&cuts),
            bootstrap: None,
            bootstrap_roots: Some(&vec![2; n]),
        };
        let supplied = VTraceColumns {
            lanes,
            rewards: &rewards,
            discounts: shared.discounts,
            values: &values,
            next_values: &next,
            target: Some(&vec![0.5; n]),
            behavior: Some(&behavior),
            cuts: Some(&cuts),
        }
        .prepare()
        .unwrap();
        let full = independent(shared, &values, &next, &cuts);
        let scores = [3., 1., 0., -2., 4., 8.];
        let batch = shared
            .from_scores(2, &scores, None, None, Rule::Visits, 2)
            .unwrap();
        assert_eq!(full.input_bytes(), 5 * n * size_of::<f64>());
        assert_eq!(supplied.input_bytes(), 4 * n * size_of::<f64>());
        assert_eq!(batch.input_bytes(), supplied.input_bytes());
        #[cfg(feature = "cuda")]
        let mut device = {
            let mut roots =
                arbolearn_device::cuda::CudaRootBatch::from_scores(2, &scores, None, None, 0)
                    .unwrap();
            let resident = roots.vtrace(shared, Rule::Visits).unwrap();
            [full.cuda(0), supplied.cuda(0), batch.cuda(0), resident]
        };
        for (gamma, lambda) in [
            (0.97, 0.85),
            (1., 1.),
            (1., 0.),
            (0., 1.),
            (0.5, 1. - f64::EPSILON),
        ] {
            for precise in [false, true] {
                let host = |b: &arbolearn_device::TraceBatch| {
                    if precise {
                        b.run_compensated(gamma, lambda)
                    } else {
                        b.run(gamma, lambda)
                    }
                    .unwrap()
                };
                let expected = host(&full);
                assert_eq!(host(&supplied), expected);
                assert_eq!(host(&batch), expected);
                #[cfg(feature = "cuda")]
                {
                    let [baseline, raw, uploaded, gathered] = &mut device;
                    let run = |b: &mut arbolearn_device::cuda::CudaTraceBatch| {
                        if precise {
                            b.run_compensated(gamma, lambda)
                        } else {
                            b.run(gamma, lambda)
                        }
                        .unwrap()
                    };
                    let reference = run(baseline);
                    assert_eq!(run(raw), reference);
                    assert_eq!(run(uploaded), reference);
                    assert_eq!(run(gathered), reference);
                    for (a, b) in reference.iter().zip(expected) {
                        assert!((a - b).abs() < 1e-10, "{a} vs {b}");
                    }
                }
            }
        }
    }
}

#[test]
fn an_overflow_on_a_later_trajectory_cannot_cross_the_reset() {
    let steps = VTraceSteps {
        lanes: 1,
        rewards: &[1., f64::MAX, f64::MAX],
        discounts: &[1.; 3],
        actions: &[0; 3],
        behavior: &[1.; 3],
        roots: Some(&[0; 3]),
        cuts: Some(&[true, false, false]),
        bootstrap: None,
        bootstrap_roots: Some(&[0; 3]),
    };
    let batch = steps
        .from_scores(1, &[0.], None, None, Rule::Visits, 1)
        .unwrap();
    assert_eq!(batch.run(1., 1.), Err(Error::Numerical { row: 1 }));
    assert_eq!(
        batch.run_compensated(1., 1.),
        Err(Error::Numerical { row: 1 })
    );
    #[cfg(feature = "cuda")]
    {
        let mut device = batch.into_cuda(0);
        assert_eq!(device.run(1., 1.), Err(Error::Numerical { row: 1 }));
        assert_eq!(
            device.run_compensated(1., 1.),
            Err(Error::Numerical { row: 1 })
        );
    }
}

#[test]
fn one_representable_step_can_be_the_whole_residual() {
    let next = 1_f64.next_up();
    for (value, planes) in [(1., 4), (next, 5)] {
        let data = VTraceColumns {
            lanes: 1,
            rewards: &[0., 0.],
            discounts: &[1., 0.],
            values: &[0., 1.],
            next_values: &[value, f64::NAN],
            target: None,
            behavior: None,
            cuts: None,
        };
        let trace = arbolearn_device::TraceColumns {
            lanes: 1,
            rewards: data.rewards,
            discounts: data.discounts,
            values: &[value, 0.],
            q: &[1.],
            target: &[1.],
            behavior: None,
        };
        let expected = [value - 1., 0.];
        assert_eq!(trace.run(1., 1.).unwrap(), expected);
        let edge = data.advantage_edges(1.).unwrap();
        assert_eq!(edge.input_bytes(), 2 * 2 * size_of::<f64>());
        for b in [data.prepare().unwrap(), trace.prepare().unwrap()] {
            assert_eq!(b.input_bytes(), planes * 2 * size_of::<f64>());
            assert_eq!(b.run(1., 1.).unwrap(), expected);
            assert_eq!(b.run_compensated(1., 1.).unwrap(), expected);
            #[cfg(feature = "cuda")]
            {
                let mut dev = b.cuda(0);
                assert_eq!(dev.input_bytes(), b.input_bytes());
                assert_eq!(dev.run(1., 1.).unwrap(), expected);
                assert_eq!(dev.run_compensated(1., 1.).unwrap(), expected);
            }
        }
    }
}

#[test]
fn a_late_mismatch_expands_the_trace_without_moving_any_cut() {
    const N: usize = 129;
    let mut next = [1.; N];
    let mut cuts = [false; N];
    let mut d = [1.; N];
    // Disagreements at a time limit and a terminal edge need no extra
    // prediction. The last step has no following decision either.
    next[0] = 3.;
    cuts[0] = true;
    d[1] = 0.;
    next[1] = f64::NAN;
    next[N - 1] = 2.;
    cuts[56] = true;
    for (value, planes) in [(1., 4), (1_f64.next_up(), 5)] {
        next[N - 4] = value;
        let rows = VTraceColumns {
            lanes: 3,
            rewards: &[0.; N],
            discounts: &d,
            values: &[1.; N],
            next_values: &next,
            target: None,
            behavior: None,
            cuts: Some(&cuts),
        };
        let batch = rows.prepare().unwrap();
        assert_eq!(batch.input_bytes(), planes * N * size_of::<f64>());
        for decay in [0., 0.5, 1.] {
            let direct = rows.run(1., decay).unwrap();
            assert_eq!(batch.run(1., decay).unwrap(), direct);
            assert_eq!(direct[0], 3.);
            assert_eq!(direct[1], 0.);
            assert_eq!(direct[56], 1.);
        }
    }
}
