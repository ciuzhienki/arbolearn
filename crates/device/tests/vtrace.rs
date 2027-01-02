//! Compare state estimates on individual trajectories, dense CPU inputs, and a frozen CUDA scan.

use arbolearn::rl::{
    End, Step, Transition,
    returns::{VTrace, vtrace},
};
use arbolearn_device::{Error, VTraceColumns};

#[path = "vtrace/cancellation.rs"]
mod cancellation;
#[path = "vtrace/parallel.rs"]
mod parallel;
#[path = "vtrace/path.rs"]
mod path;

#[test]
fn current_ratios_and_final_bootstraps_survive_interleaving() {
    for (steps, lanes) in [
        (1, 3),
        (8, 1),
        (32768, 1),
        (1025, 2),
        (67, 7),
        (151, 8),
        (23, 128),
        (8192, 3),
        (257, 127),
    ] {
        let n = steps * lanes;
        let plane = |f: fn(usize) -> f64| (0..n).map(f).collect::<Vec<_>>();
        let rewards = plane(|i| (i % 13) as f64 * 0.5 - 3.);
        let discounts = plane(|i| match i % 19 {
            3 => 0.,
            5 => 0.3,
            _ => 1.,
        });
        let values = plane(|i| (i % 7) as f64 - 1.);
        let pi = plane(|i| (i % 5) as f64 / 4.);
        let mu = plane(|i| match i % 3 {
            0 => 0.9,
            1 => 0.25,
            _ => f64::from_bits(1),
        });
        let cuts = (0..n).map(|i| i % 11 == 9).collect::<Vec<_>>();
        let next = (0..n)
            .map(|i| {
                if cuts[i] || i + lanes >= n {
                    -2.75
                } else {
                    values[i + lanes]
                }
            })
            .collect::<Vec<_>>();
        for off in [false, true] {
            let data = VTraceColumns {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                values: &values,
                next_values: &next,
                target: off.then_some(&pi),
                behavior: off.then_some(&mu),
                cuts: Some(&cuts),
            };
            let batch = data.prepare().unwrap();
            #[cfg(feature = "cuda")]
            let mut gpu = batch.cuda(0);
            for (gamma, lambda) in [(1., 1.), (0., 0.5), (0.95, 0.), (0.97, 0.83)] {
                let direct = data.run(gamma, lambda).unwrap();
                let advantages = data.advantages(gamma, lambda).unwrap();
                let edges = data.advantage_edges(gamma).unwrap();
                let prepared = edges.run(1., lambda).unwrap();
                #[cfg(feature = "cuda")]
                let cuda_advantages = edges.into_cuda(0).run(1., lambda).unwrap();
                let frozen = batch.run(gamma, lambda).unwrap();
                #[cfg(feature = "cuda")]
                let device = gpu.run(gamma, lambda).unwrap();
                for lane in 0..lanes {
                    let indices = (lane..n).step_by(lanes);
                    let rows = indices
                        .clone()
                        .map(|i| Transition {
                            observation: i,
                            action: (),
                            info: (),
                            next: Step {
                                observation: i + lanes,
                                reward: rewards[i],
                                discount: discounts[i],
                                end: if cuts[i] {
                                    End::Truncated
                                } else {
                                    End::Continuing
                                },
                            },
                        })
                        .collect::<Vec<_>>();
                    let correct = vtrace(
                        &rows,
                        gamma,
                        lambda,
                        |row| {
                            let i = row.observation;
                            if off {
                                VTrace {
                                    value: values[i],
                                    target: pi[i],
                                    behavior: mu[i],
                                }
                            } else {
                                VTrace::on_policy(values[i])
                            }
                        },
                        |_, &s| next[s - lanes],
                    )
                    .unwrap();
                    for (i, value) in indices.zip(correct) {
                        assert!((advantages[i] - value.advantage).abs() < 2e-12);
                        assert!((prepared[i] - value.advantage).abs() < 2e-12);
                        #[cfg(feature = "cuda")]
                        assert!((cuda_advantages[i] - value.advantage).abs() < 2e-12);
                        assert!((direct[i] - value.target).abs() < 2e-12);
                        assert!((frozen[i] - value.target).abs() < 2e-12);
                        #[cfg(feature = "cuda")]
                        assert!((device[i] - value.target).abs() < 2e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn checks_current_decisions_and_skips_only_dead_successors() {
    let data = VTraceColumns {
        lanes: 1,
        rewards: &[1., 4.],
        discounts: &[1., 0.],
        values: &[0., 8.],
        next_values: &[f64::NAN, f64::NAN],
        target: Some(&[0., 0.25]),
        behavior: Some(&[1., 0.5]),
        cuts: None,
    };
    assert_eq!(data.run(1., 1.).unwrap(), [0., 6.]);
    assert_eq!(data.prepare().unwrap().run(1., 1.).unwrap(), [0., 6.]);
    for bad in [
        VTraceColumns { lanes: 0, ..data },
        VTraceColumns {
            cuts: Some(&[false]),
            ..data
        },
        VTraceColumns {
            behavior: None,
            ..data
        },
        VTraceColumns {
            target: None,
            ..data
        },
        VTraceColumns {
            values: &[],
            ..data
        },
        VTraceColumns {
            discounts: &[],
            ..data
        },
        VTraceColumns {
            next_values: &[],
            ..data
        },
        VTraceColumns {
            target: Some(&[0.]),
            ..data
        },
    ] {
        assert_eq!(bad.prepare().err(), Some(Error::Dimensions));
        assert_eq!(bad.run(1., 1.), Err(Error::Dimensions));
    }
    for (bad, row) in [
        (
            VTraceColumns {
                target: Some(&[0.5, 0.5]),
                ..data
            },
            0,
        ),
        (
            VTraceColumns {
                behavior: Some(&[1., 0.]),
                ..data
            },
            1,
        ),
        (
            VTraceColumns {
                target: Some(&[0., 1.1]),
                ..data
            },
            1,
        ),
        (
            VTraceColumns {
                values: &[0., f64::NAN],
                ..data
            },
            1,
        ),
        (
            VTraceColumns {
                discounts: &[0., -1.],
                ..data
            },
            1,
        ),
        (
            VTraceColumns {
                rewards: &[f64::INFINITY, 0.],
                ..data
            },
            0,
        ),
    ] {
        assert_eq!(bad.prepare().err(), Some(Error::Transition { row }));
        assert_eq!(bad.run(1., 1.), Err(Error::Transition { row }));
    }
    let extremes = VTraceColumns {
        values: &[f64::MAX, f64::MAX],
        rewards: &[-f64::MAX, 0.125],
        discounts: &[0., 0.],
        next_values: &[1., 0.],
        target: Some(&[0.5, 1.]),
        behavior: Some(&[1., 0.5]),
        ..data
    };
    assert_eq!(extremes.run(1., 1.).unwrap(), [0., 0.125]);
    assert_eq!(extremes.run(-1., 1.), Err(Error::Config));
}

#[test]
fn an_overflow_cannot_cross_a_cut_or_a_zero_trace_weight() {
    for (steps, lanes) in [(2, 1), (2, 7), (1025, 3)] {
        let n = steps * lanes;
        let mut r = vec![0.; n];
        r[n - 1] = 1e308;
        for (lambda, cut) in [(1., true), (0., false)] {
            let mut v = vec![0.; n];
            v[n - 1] = 1e308;
            let zero = vec![0.; n];
            let one = vec![1.; n];
            let flags = vec![cut; n];
            let data = VTraceColumns {
                lanes,
                rewards: &r,
                discounts: &one,
                values: &zero,
                next_values: &v,
                target: None,
                behavior: None,
                cuts: Some(&flags),
            };
            let expected = Err(Error::Numerical { row: n - 1 });
            assert_eq!(data.run(1., lambda), expected);
            let batch = data.prepare().unwrap();
            assert_eq!(batch.run(1., lambda), expected);
            let recovered = batch.run(0.5, lambda).unwrap();
            assert_eq!(recovered[n - 1], 1.5e308);
            assert!(recovered[..n - 1].iter().all(|&x| x == 0.));
            #[cfg(feature = "cuda")]
            {
                let mut gpu = batch.into_cuda(0);
                assert_eq!(gpu.run(1., lambda), expected);
                assert_eq!(gpu.run(0.5, lambda).unwrap(), recovered);
            }
        }
    }
}

#[test]
fn extreme_ratios_keep_the_same_discount_order_as_a_frozen_edge() {
    let small = f64::from_bits(1);
    let p = [small, 1., 1., small];
    let mu = [1., small, 1., small];
    let data = VTraceColumns {
        lanes: 4,
        rewards: &[0.; 4],
        discounts: &[0.6; 4],
        values: &[0.; 4],
        next_values: &[1e308; 4],
        target: Some(&p),
        behavior: Some(&mu),
        cuts: None,
    };
    let prepared = data.prepare().unwrap();
    let expected = prepared.run(0.6, 0.).unwrap();
    assert_eq!(data.run(0.6, 0.).unwrap(), expected);
    assert_eq!(expected[0], small * 1e308);
    assert_eq!(data.advantages(0.6, 0.).unwrap(), expected);
    assert_eq!(
        data.advantage_edges(0.6).unwrap().run(1., 0.).unwrap(),
        expected
    );
    let mut next = Step::new(1, 0.);
    next.discount = 0.6;
    let stream = [Transition {
        observation: 0,
        action: 0,
        info: (),
        next,
    }];
    for i in 0..4 {
        let a = vtrace(
            &stream,
            0.6,
            0.,
            |_| VTrace {
                value: 0.,
                target: p[i],
                behavior: mu[i],
            },
            |_, _| 1e308,
        )
        .unwrap();
        assert_eq!(a[0].target, expected[i]);
        assert_eq!(a[0].advantage, expected[i]);
    }
    #[cfg(feature = "cuda")]
    assert_eq!(prepared.into_cuda(0).run(0.6, 0.).unwrap(), expected);
}

#[test]
fn a_ratio_one_ulp_below_one_keeps_a_small_reward() {
    let rho = f64::from_bits(1_f64.to_bits() - 1);
    let data = VTraceColumns {
        lanes: 5,
        rewards: &[-1.; 5],
        discounts: &[0.; 5],
        values: &[1e16; 5],
        next_values: &[0.; 5],
        target: Some(&[rho; 5]),
        behavior: Some(&[1.; 5]),
        cuts: None,
    };
    let expected = (1. - rho) * 1e16 - rho;
    let direct = data.run(0.75, 0.5).unwrap();
    assert!(
        (direct[0] - expected).abs() < 3e-16,
        "{direct:?} vs {expected}"
    );
    assert_eq!(direct, data.prepare().unwrap().run(0.75, 0.5).unwrap());
}

#[test]
fn a_full_weight_path_preserves_the_reward_below_a_large_baseline() {
    let data = VTraceColumns {
        lanes: 1,
        rewards: &[0., 1.],
        discounts: &[1., 0.],
        values: &[0., 1e16],
        next_values: &[1e16, 0.],
        target: None,
        behavior: None,
        cuts: None,
    };
    let expected = [0.5, 1.];
    assert_eq!(data.run(0.5, 1.).unwrap(), expected);
    assert_eq!(data.prepare().unwrap().run(0.5, 1.).unwrap(), expected);
    #[cfg(feature = "cuda")]
    assert_eq!(
        data.prepare().unwrap().into_cuda(0).run(0.5, 1.).unwrap(),
        expected
    );
}

#[test]
fn resident_critic_and_current_baseline_interpolate_from_the_nearer_endpoint() {
    use arbolearn::root::Rule;
    use arbolearn_device::VTraceSteps;
    let mu = f64::from_bits(0.5_f64.to_bits() + 1);
    let rho = 0.5 / mu;
    let steps = VTraceSteps {
        bootstrap_roots: None,
        lanes: 1,
        rewards: &[-1.],
        discounts: &[0.],
        roots: None,
        actions: &[1],
        behavior: &[mu],
        cuts: None,
        bootstrap: None,
    };
    let values = [1e16; 2];
    let cpu = steps
        .from_scores(2, &values, None, None, Rule::Visits, 1)
        .unwrap()
        .run(1., 1.)
        .unwrap();
    assert!((cpu[0] - ((1. - rho) * 1e16 - rho)).abs() < 4e-16);
    #[cfg(feature = "cuda")]
    {
        let mut table =
            arbolearn_device::cuda::CudaRootBatch::from_scores(2, &values, None, None, 0).unwrap();
        let gpu = table
            .vtrace(steps, Rule::Visits)
            .unwrap()
            .run(1., 1.)
            .unwrap();
        assert!((gpu[0] - cpu[0]).abs() < 4e-16);
    }
}

#[test]
fn a_nearly_full_trace_keeps_the_remaining_share_of_its_next_baseline() {
    let lambda = f64::from_bits(1_f64.to_bits() - 1);
    let data = VTraceColumns {
        lanes: 1,
        rewards: &[0., -1.],
        discounts: &[1., 0.],
        values: &[0., 1e16],
        next_values: &[1e16, 0.],
        target: None,
        behavior: None,
        cuts: None,
    };
    let expected = (1. - lambda) * 1e16 - lambda;
    let check = |x: f64| assert!((x - expected).abs() < 3e-16, "{x} vs {expected}");
    let stream = [
        Transition {
            observation: 0,
            action: (),
            info: (),
            next: Step::new(1, 0.),
        },
        Transition {
            observation: 1,
            action: (),
            info: (),
            next: Step::terminal(2, -1.),
        },
    ];
    let target = vtrace(
        &stream,
        1.,
        lambda,
        |row| VTrace::on_policy(data.values[row.observation]),
        |_, _| panic!(),
    )
    .unwrap();
    check(target[0].target);
    check(data.run(1., lambda).unwrap()[0]);
    check(data.prepare().unwrap().run(1., lambda).unwrap()[0]);
    #[cfg(feature = "cuda")]
    check(
        data.prepare()
            .unwrap()
            .into_cuda(0)
            .run(1., lambda)
            .unwrap()[0],
    );
}

#[test]
fn centered_scans_preserve_tiny_rewards_and_validate_only_live_bootstraps() {
    let data = VTraceColumns {
        lanes: 2,
        rewards: &[1., -1., 1., 2.],
        discounts: &[1., 1., 1., 0.],
        values: &[1e16, -1e16, 1e16, 1.],
        next_values: &[1e16, -1e16, 1e16, f64::NAN],
        target: None,
        behavior: None,
        cuts: Some(&[false, true, false, false]),
    };
    let expected = [1.5, -1., 1., 1.];
    assert_eq!(data.advantages(1., 0.5).unwrap(), expected);
    assert_eq!(
        data.advantage_edges(1.).unwrap().run(1., 0.5).unwrap(),
        expected
    );
    let invalid = VTraceColumns {
        next_values: &[1., f64::NAN, 0., 1.],
        ..data
    };
    assert_eq!(
        invalid.advantages(1., 0.),
        Err(Error::Transition { row: 1 })
    );
    assert!(invalid.advantages(0., 1.).is_ok());
    assert_eq!(data.advantages(1., 1.5), Err(Error::Config));
    assert!(matches!(data.advantage_edges(-0.1), Err(Error::Config)));
}
