use super::*;

#[test]
fn stripes_match_one_lane_including_closed_edges_and_a_short_tail() {
    for lanes in [1, 2, 4, 8, 64, 67, 128] {
        let n = 1025 * lanes;
        let rewards = (0..n)
            .map(|i| (i % 151) as f64 / 17. - 3.)
            .collect::<Vec<_>>();
        let values = (0..n)
            .map(|i| (i % 829) as f64 / 211. - 2.)
            .collect::<Vec<_>>();
        let discounts = (0..n)
            .map(|i| if i % 13 == 0 { 0. } else { 0.93 })
            .collect::<Vec<_>>();
        let cuts = (0..n).map(|i| i % 71 == 1).collect::<Vec<_>>();
        let next = (0..n)
            .map(|i| {
                if discounts[i] == 0. {
                    f64::NAN
                } else {
                    values[(i + lanes) % n]
                }
            })
            .collect::<Vec<_>>();
        let p = (0..n).map(|i| (i % 8) as f64 / 8.).collect::<Vec<_>>();
        let mu = vec![0.5; n];
        let input = VTraceColumns {
            lanes,
            rewards: &rewards,
            discounts: &discounts,
            values: &values,
            next_values: &next,
            target: None,
            behavior: None,
            cuts: None,
        };
        for off in [false, true] {
            for cut in [false, true] {
                let data = VTraceColumns {
                    target: off.then_some(p.as_slice()),
                    behavior: off.then_some(mu.as_slice()),
                    cuts: cut.then_some(cuts.as_slice()),
                    ..input
                };
                let serial = data.run(0.97, 0.85).unwrap();
                let advantages = data.advantages(0.97, 0.85).unwrap();
                for workers in [1, 3, 4] {
                    assert_eq!(data.run_parallel(0.97, 0.85, workers).unwrap(), serial);
                    assert_eq!(
                        data.advantages_parallel(0.97, 0.85, workers).unwrap(),
                        advantages
                    );
                }
                // Decode each lane separately. A tail cannot read the
                // following row from a different strip.
                for lane in [0, lanes / 2, lanes - 1] {
                    let select = |xs: &[f64]| {
                        xs[lane..]
                            .iter()
                            .copied()
                            .step_by(lanes)
                            .collect::<Vec<_>>()
                    };
                    let flags = cuts[lane..]
                        .iter()
                        .copied()
                        .step_by(lanes)
                        .collect::<Vec<_>>();
                    let (pi, behavior) = (select(&p), select(&mu));
                    let single = VTraceColumns {
                        lanes: 1,
                        rewards: &select(&rewards),
                        discounts: &select(&discounts),
                        values: &select(&values),
                        next_values: &select(&next),
                        cuts: cut.then_some(flags.as_slice()),
                        target: off.then_some(pi.as_slice()),
                        behavior: off.then_some(behavior.as_slice()),
                    };
                    let bits =
                        |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
                    assert_eq!(bits(single.run(0.97, 0.85).unwrap()), bits(select(&serial)));
                    assert_eq!(
                        bits(single.advantages(0.97, 0.85).unwrap()),
                        bits(select(&advantages))
                    );
                }
            }
        }
    }
}

#[test]
fn parallel_errors_use_time_order_and_open_edges_require_successors() {
    let lanes = 67;
    let n = lanes * 1024;
    let z = vec![0.; n];
    let d = vec![1.; n];
    let mut next = z.clone();
    next[lanes - 1] = f64::NAN;
    next[lanes] = f64::INFINITY;
    let data = VTraceColumns {
        lanes,
        rewards: &z,
        discounts: &d,
        values: &z,
        next_values: &next,
        target: None,
        behavior: None,
        cuts: None,
    };
    assert_eq!(data.run_parallel(1., 1., 0), Err(Error::Config));
    assert_eq!(data.advantages_parallel(1., 1., 0), Err(Error::Config));
    for gamma in [0., 1.] {
        assert_eq!(data.run_parallel(gamma, 0.85, 4), data.run(gamma, 0.85));
        assert_eq!(
            data.advantages_parallel(gamma, 0.85, 4),
            data.advantages(gamma, 0.85)
        );
    }
    assert!(data.run_parallel(1., 0.85, 4).is_err());
}

#[test]
fn invalid_later_rows_survive_earlier_cuts_and_terminal_discounts() {
    let lanes = 128;
    let n = 512 * lanes;
    let z = vec![0.; n];
    let mut d = vec![0.; n];
    let cuts = vec![true; n];
    let mut next = vec![f64::NAN; n];
    let row = n - 2 * lanes + 113;
    d[row] = 1.;
    next[row] = f64::INFINITY;
    let input = VTraceColumns {
        lanes,
        rewards: &z,
        discounts: &d,
        values: &z,
        next_values: &next,
        target: None,
        behavior: None,
        cuts: Some(&cuts),
    };
    for workers in [1, 4] {
        for decay in [0., 1.] {
            let error = Err(Error::Transition { row });
            assert_eq!(input.run_parallel(1., decay, workers), error);
            assert_eq!(input.advantages_parallel(1., decay, workers), error);
        }
    }
}

#[test]
fn bad_current_estimates_and_rewards_survive_zero_advantage_weights() {
    for lanes in [2, 4, 8, 128] {
        let n = 1025 * lanes;
        let z = vec![0.; n];
        let one = vec![1.; n];
        let mut dirty = z.clone();
        let row = n - 1;
        let cuts = vec![true; n];
        for invalid in [f64::NEG_INFINITY, f64::NAN, f64::INFINITY] {
            dirty[row] = invalid;
            for reward in [true, false] {
                for off in [true, false] {
                    let input = VTraceColumns {
                        lanes,
                        rewards: if reward { &dirty } else { &z },
                        discounts: &z,
                        values: if reward { &z } else { &dirty },
                        next_values: &z,
                        target: off.then_some(&z),
                        behavior: off.then_some(&one),
                        cuts: Some(&cuts),
                    };
                    for workers in [1, 3] {
                        assert_eq!(
                            input.advantages_parallel(0., 0., workers),
                            Err(Error::Transition { row })
                        );
                        assert_eq!(
                            input.run_parallel(0., 0., workers),
                            Err(Error::Transition { row })
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn repeated_writes_ignore_previous_outputs_and_initialise_the_last_continuation() {
    for lanes in [1, 8, 127, 128, 129, 513] {
        for steps in [1, 7] {
            let n = lanes * steps;
            let d = vec![1.; n];
            let r = vec![0.5; n];
            let v = vec![32.; n + lanes];
            let input = VTraceColumns::from_path(lanes, &r, &d, &v).unwrap();
            let mut data = vec![f64::NAN; n + 1];
            assert_eq!(
                input.write_advantages(0.9, 1., &mut data),
                Err(Error::Dimensions)
            );
            assert_eq!(
                input.write_into(0.9, 1., &mut data[..n - 1]),
                Err(Error::Dimensions)
            );
            assert!(data.iter().all(|x| x.is_nan()));
            let out = &mut data[..n];
            for (gamma, decay) in [(1., 1.), (0.9, 0.), (0., 0.5)] {
                input.write_into(gamma, decay, out).unwrap();
                assert_eq!(out, input.prepare().unwrap().run(gamma, decay).unwrap());
                input.write_advantages(gamma, decay, out).unwrap();
                assert_eq!(
                    out,
                    input
                        .advantage_edges(gamma)
                        .unwrap()
                        .run(1., decay)
                        .unwrap()
                );
            }
            assert!(data[n].is_nan());
        }
    }
}

#[test]
fn the_last_possible_internal_cut_never_disappears() {
    for lanes in [1, 8, 64, 129] {
        let n = lanes * 257;
        let mut r = vec![0.; n];
        r[n - 1] = 1.;
        let d = vec![1.; n];
        let v = vec![0.; n + lanes];
        let mut cuts = vec![false; n];
        cuts[n - 1] = true;
        let path = VTraceColumns::from_path(lanes, &r, &d, &v).unwrap();
        for cut in [false, true] {
            cuts[n - lanes - 1] = cut;
            let data = VTraceColumns {
                cuts: Some(&cuts),
                ..path
            };
            let expected = if cut { 0. } else { 1. };
            assert_eq!(data.run(1., 1.).unwrap()[lanes - 1], expected);
            assert_eq!(data.advantages(1., 1.).unwrap()[lanes - 1], expected);
        }
    }
}
