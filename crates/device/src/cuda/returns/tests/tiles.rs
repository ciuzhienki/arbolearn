//! Exact boundary conditions and timing of long regular trajectories.

use super::*;

#[test]
fn a_negative_zero_crosses_a_tile_boundary() -> Result<(), Error> {
    let n = 1024;
    let mut rewards = vec![-0.; n];
    // The serial suffix is already -0 after the first underflow. A
    // prediction initialized from +0 sees the opposite sign throughout.
    *rewards.last_mut().ok_or(Error::Dimensions)? = -f64::from_bits(1);
    let trace = TraceBatch::from_edge_columns(1, &rewards, &vec![1.; n], |x| *x)?;
    let mut gpu = trace.into_cuda(0);
    let serial = gpu.sweep::<false>(0.25, 1., 0)?;
    assert_eq!(
        serial.as_slice().first().map(|x| x.to_bits()),
        Some((-0_f64).to_bits())
    );
    assert!(matches!(
        gpu.verify::<false, false>(0.25, 1., 64),
        Err(Error::Numerical { .. })
    ));
    for _ in 0..2 {
        let values = gpu.read(0.25, 1.)?;
        assert!(
            serial
                .as_slice()
                .iter()
                .zip(values.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    Ok(())
}

#[test]
#[ignore = "compare staged loads on unbroken CUDA traces"]
fn compare_trace_loads() -> Result<(), Error> {
    for (lanes, steps) in [
        (1, 2048),
        (4, 32768),
        (15, 8193),
        (32, 4096),
        (64, 2048),
        (128, 1024),
    ] {
        let mut gpu = data(lanes, steps, usize::MAX).into_cuda(0);
        let serial = gpu.sweep::<false>(0.97, 0.85, 0)?;
        let width = prediction_tile::<false>(steps, lanes, 0.97 * 0.85).ok_or(Error::Config)?;
        for fresh in [true, false] {
            let mut timings: [Vec<f64>; 4] = Default::default();
            for round in 0..=37 {
                let mut order = [1, 2, 4, 8];
                order.rotate_left(round % 4);
                for group in order {
                    if fresh {
                        gpu.predicted = None;
                    }
                    let start = Instant::now();
                    let result = gpu.verify_group::<false, true>(0.97, 0.85, width, group)?;
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(result.as_slice(), serial.as_slice());
                    if round > 0 {
                        timings
                            .get_mut(group.ilog2() as usize)
                            .ok_or(Error::Config)?
                            .push(ms);
                    }
                }
            }
            for (i, mut samples) in timings.into_iter().enumerate() {
                samples.sort_unstable_by(f64::total_cmp);
                let med = samples.get(18).ok_or(Error::Config)?;
                let p95 = samples.get(35).ok_or(Error::Config)?;
                eprintln!(
                    "loads {lanes}x{steps} fresh={fresh} group={} median={med:.4} p95={p95:.4}",
                    1 << i
                );
            }
        }
    }
    Ok(())
}

#[test]
fn overlapping_predictions_use_only_verified_boundaries() -> Result<(), Error> {
    for (lanes, steps) in [(1, 1031), (5, 2157), (103, 1024)] {
        let mut gpu = data(lanes, steps, usize::MAX).into_cuda(0);
        for precise in [false, true] {
            let serial = if precise {
                gpu.sweep::<true>(0.97, 0.85, 0)?
            } else {
                gpu.sweep::<false>(0.97, 0.85, 0)?
            };
            for (width, horizon) in [(61, 256), (128, 512), (72, 7)] {
                for _ in 0..2 {
                    let actual = if precise {
                        gpu.verify_horizon::<true, true>(0.97, 0.85, width, horizon, 8)?
                    } else {
                        gpu.verify_horizon::<false, true>(0.97, 0.85, width, horizon, 8)?
                    };
                    assert!(
                        actual
                            .as_slice()
                            .iter()
                            .zip(serial.as_slice())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "compare a fixed prediction horizon with several output tile lengths"]
fn compare_trace_horizons() -> Result<(), Error> {
    const OPTIONS: [(usize, usize); 6] = [
        (256, 256),
        (128, 256),
        (64, 256),
        (32, 256),
        (128, 224),
        (64, 224),
    ];
    for (lanes, steps) in [
        (4, 32768),
        (8, 16384),
        (32, 4096),
        (64, 2048),
        (128, 1024),
        (128, 2048),
    ] {
        let mut gpu = data(lanes, steps, usize::MAX).into_cuda(0);
        let serial = gpu.sweep::<false>(0.97, 0.85, 0)?;
        let mut times: [[Vec<f64>; 2]; OPTIONS.len()] = Default::default();
        for round in 0..=43 {
            let mut order = [0, 1, 5, 2, 4, 3];
            for i in &mut order {
                *i = (*i + round) % OPTIONS.len();
            }
            for i in order {
                let (width, horizon) = OPTIONS[i];
                gpu.predicted = None;
                for samples in &mut times[i] {
                    let start = Instant::now();
                    let actual =
                        gpu.verify_horizon::<false, true>(0.97, 0.85, width, horizon, 8)?;
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(actual.as_slice(), serial.as_slice());
                    if round > 0 {
                        samples.push(ms);
                    }
                }
            }
        }
        for ((width, horizon), row) in OPTIONS.into_iter().zip(times) {
            for (position, mut samples) in row.into_iter().enumerate() {
                samples.sort_unstable_by(f64::total_cmp);
                eprintln!(
                    "horizon {lanes}x{steps} width={width} span={horizon} fresh={} median={:.4} p95={:.4}",
                    position == 0,
                    samples[21],
                    samples[40]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a_continuation_equal_to_its_prediction_gives_no_correction() -> Result<(), Error> {
    for steps in [2, 1025] {
        let mut rewards = vec![0.; steps];
        let mut discounts = vec![1.; steps];
        let values = vec![1e16; steps];
        let mut weights = vec![1.; steps - 1];
        rewards[steps - 2] = -1e16;
        rewards[steps - 1] = 1e16;
        discounts[steps - 1] = 0.;
        for rate in [0.1, 0.9, 1.] {
            weights.fill(rate);
            let mut batch = TraceBatch::from_columns(
                1,
                &rewards,
                &discounts,
                &values,
                &values[..steps - 1],
                &weights,
                None,
            )?
            .into_cuda(0);
            for _ in 0..2 {
                assert_eq!(batch.read(1., 0.9)?.as_slice()[steps - 2], 0.);
            }
            assert_eq!(batch.read_compensated(1., 0.9)?.as_slice()[steps - 2], 0.);
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::indexing_slicing)]
fn shared_intercepts_preserve_exact_cancellation_at_every_group_offset() -> Result<(), Error> {
    // A folded pair would compute 2.7 + 0.1 * 3 - 3 with a rounded
    // intermediate, and would have lost the prediction needed to repair it.
    const LANES: usize = 8;
    const STEPS: usize = 65;
    let n = STEPS * LANES;
    let mut data = vec![0.; 3 * n];
    for j in 0..LANES {
        let i = (32 + j) * LANES + j;
        data[i] = -3.;
        data[i + LANES] = 3.;
        data[n + i] = 1.;
        data[2 * n + i] = 3.;
    }
    let mut batch = CudaTraceBatch::upload(0, LANES, n, data);
    for lambda in [0.1, 0.5, 0.75, 0.9] {
        let expected = batch.sweep_group::<false>(1., lambda, 0, 1)?;
        for j in 0..LANES {
            assert_eq!(expected.as_slice()[(32 + j) * LANES + j], 0.);
        }
        for group in [4, 8] {
            let actual = batch.sweep_group::<false>(1., lambda, 0, group)?;
            assert_eq!(actual.as_slice(), expected.as_slice());
        }
    }
    // The intercept overflows, but the full return is exactly MAX.
    let mut large = vec![0.; 3 * n];
    large[LANES] = f64::MAX;
    large[LANES * 2] = -f64::MAX;
    large[n + LANES] = 1.;
    large[n * 2 + LANES] = f64::MAX;
    let mut batch = CudaTraceBatch::upload(0, LANES, n, large);
    let ordinary = batch.sweep_group::<false>(1., 0.5, 0, 1)?;
    assert_eq!(ordinary.as_slice()[LANES], f64::MAX);
    let grouped = batch.sweep_group::<false>(1., 0.5, 0, 8)?;
    assert_eq!(grouped.as_slice(), ordinary.as_slice());
    Ok(())
}

// A correction crosses a tile whose prediction matched. At the cut
// the input to the preceding tile matches again. Leave a canary in
// that tile to detect even a numerically harmless whole-lane replay.
#[test]
fn repair_stops_at_the_first_unchanged_continuation() -> Result<(), Error> {
    let mut rewards = [0.; 10];
    rewards[8] = 1.;
    let mut discounts = [1.; 10];
    discounts[2] = 0.;
    let mut gpu = TraceBatch::from_edge_columns(1, &rewards, &discounts, |x| *x)?.into_cuda(0);
    let client = &gpu.client;
    for precise in [true, false] {
        let mut heads = vec![0., 0., 0., 0., 1.];
        if precise {
            heads.resize(10, 0.);
        }
        let guesses = Buffer::owned(client, heads);
        gpu.targets = Buffer::owned(client, vec![0., 42., 0., 0., 0., 0., f64::NAN, 1., 1., 0.]);
        kernels::repair::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(client, 64),
            1,
            2,
            1.,
            1.,
            gpu.inputs.arg(),
            guesses.arg(),
            gpu.targets.arg(),
            f64::MAX,
            gpu.planes,
            precise,
        );
        assert_eq!(
            gpu.download()?.as_slice(),
            &[0., 42., 0., 1., 1., 1., 1., 1., 1., 0.]
        );
    }
    Ok(())
}

#[test]
fn a_wrong_continuation_can_overflow_inside_a_tile_with_a_correct_head() -> Result<(), Error> {
    let mut rewards = [0.; 12];
    rewards[4..6].fill(f64::MAX);
    rewards[9] = -f64::MAX;
    let mut discounts = [1.; 12];
    discounts[3] = 0.;
    let mut gpu = TraceBatch::from_edge_columns(1, &rewards, &discounts, |x| *x)?.into_cuda(0);
    // A zero prediction at 6 makes row 4 overflow. The cut at 3
    // hides that error at the head. The true continuation cancels
    // the reward at 5 and yields a finite MAX at 4.
    let serial = gpu.sweep::<false>(1., 1., 0)?;
    assert_eq!(serial.as_slice().get(4), Some(&f64::MAX));
    for _ in 0..2 {
        for _ in 0..2 {
            let result = gpu.verify_horizon::<false, true>(1., 1., 3, 3, 8)?;
            assert!(
                result
                    .as_slice()
                    .iter()
                    .zip(serial.as_slice())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        // A smaller discount leaves the overflow in the true result.
        for result in [
            gpu.sweep::<false>(0.5, 1., 0),
            gpu.verify_horizon::<false, true>(0.5, 1., 3, 3, 8),
        ] {
            assert!(matches!(result, Err(Error::Numerical { row: 4 })));
        }
        assert!(gpu.predicted.is_none());
    }
    Ok(())
}
