use super::*;
use std::time::Instant;

mod cuts;
mod groups;
mod tiles;

fn data(lanes: usize, steps: usize, gap: usize) -> TraceBatch {
    let n = lanes * steps;
    let m = n - lanes;
    let column = |k| {
        (0..n)
            .map(|i| ((i * k % 127) as f64 - 63.) / 32.)
            .collect::<Vec<_>>()
    };
    let r = column(17);
    let v = column(23);
    let q = column(31);
    let d = vec![1.; n];
    let pi = (0..m)
        .map(|i| {
            let j = (i % lanes) * steps + i / lanes + 1;
            if gap == 0 {
                (j * 13 % 33) as f64 / 32.
            } else {
                f64::from(!j.is_multiple_of(gap))
            }
        })
        .collect::<Vec<_>>();
    TraceBatch::from_columns(lanes, &r, &d, &v, &q[..m], &pi, None).unwrap()
}

#[test]
fn cuts_inside_tiles_leave_no_gaps_or_overlapping_scans() {
    for (lanes, steps, gap, split) in [
        (1, 1, 1, false),
        (1, 2048, 101, true),
        (7, 500, 32, false),
        (7, 517, 16, true),
        (7, 517, 17, true),
        (65, 513, 0, true),
        (65, 513, 512, false),
        (128, 1024, usize::MAX, false),
        (257, 512, 32, false),
    ] {
        let batch = data(lanes, steps, gap);
        let mut cuda = batch.cuda(0);
        assert_eq!(cuda.split, split);
        for (gamma, lambda) in [(1., 1.), (0.97, 0.85), (0., 0.5), (0.5, 0.)] {
            let cpu = batch.run(gamma, lambda).unwrap();
            // Give every output a different previous value to detect an unwritten row.
            cuda.sweep::<false>(0.25, 0.2, 0).unwrap().into_vec();
            let parallel = cuda.sweep::<false>(gamma, lambda, TILE).unwrap().into_vec();
            let serial = cuda.sweep::<false>(gamma, lambda, 0).unwrap().into_vec();
            assert_eq!(parallel, serial);
            assert_eq!(cuda.run(gamma, lambda).unwrap(), serial);
            let precise = cuda.sweep::<true>(gamma, lambda, TILE).unwrap().into_vec();
            let full = cuda.sweep::<true>(gamma, lambda, 0).unwrap().into_vec();
            assert_eq!(precise, full);
            assert_eq!(cuda.run_compensated(gamma, lambda).unwrap(), full);
            for (x, y) in full
                .iter()
                .zip(batch.run_compensated(gamma, lambda).unwrap())
            {
                assert!((x - y).abs() < 1e-12);
            }
            for (actual, expected) in serial.iter().zip(cpu) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn one_unbroken_lane_prevents_the_split_but_discount_cuts_count() {
    let mut batch = data(5, 513, usize::MAX);
    let n = batch.len;
    let (discount, _) = batch.data.split_at_mut(4 * n);
    for i in (0..n).step_by(5 * 16) {
        discount[n + i..n + i + 4].fill(0.);
    }
    assert!(!can_split(5, n, &batch.data));
    for v in batch.data[4 * n..].iter_mut().skip(4).step_by(5 * 16) {
        *v = 0.;
    }
    let mut cuda = batch.cuda(0);
    assert!(cuda.split);
    assert_eq!(
        cuda.run(0.97, 0.85).unwrap(),
        cuda.sweep::<false>(0.97, 0.85, 0).unwrap().into_vec()
    );
}

#[test]
#[ignore = "timing sweep on a dedicated CUDA device"]
fn compare_split_schedules() {
    const WIDTHS: [usize; 7] = [0, 8, 16, 32, 64, 128, 256];
    for (lanes, steps) in [
        (1, 2048),
        (4, 32768),
        (15, 8193),
        (32, 4096),
        (64, 2048),
        (128, 1024),
        (256, 512),
        (512, 256),
        (1024, 128),
        (1, 32001),
        (7, 500),
        (65, 513),
    ] {
        for gap in [0, 32, 101, 512, usize::MAX] {
            let batch = data(lanes, steps, gap);
            let cpu = batch.run(0.97, 0.85).unwrap();
            let mut cuda = batch.into_cuda(0);
            let serial = cuda.sweep::<false>(0.97, 0.85, 0).unwrap().into_vec();
            for (a, b) in cpu.iter().zip(&serial) {
                assert!((a - b).abs() < 1e-12);
            }
            let mut times: [Vec<f64>; 7] = Default::default();
            for round in 0..=14 {
                for j in 0..WIDTHS.len() {
                    let k = (j + round) % WIDTHS.len();
                    let t = Instant::now();
                    let out = cuda
                        .sweep::<false>(0.97, 0.85, WIDTHS[k])
                        .unwrap()
                        .into_vec();
                    let dur = t.elapsed().as_secs_f64() * 1e3;
                    if round > 0 {
                        times[k].push(dur);
                    }
                    assert_eq!(out, serial);
                }
            }
            let medians = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                (v[6] + v[7]) / 2.
            });
            println!("Cuts {lanes}x{steps} stride {} {medians:.4?}", gap as i64);
        }
    }
}

#[test]
fn verified_tile_boundaries_produce_the_serial_return_at_every_step() {
    let batch = data(9, 4097, usize::MAX);
    let mut cuda = batch.cuda(0);
    for (gamma, lambda) in [(0.97, 0.85), (0.75, 0.5), (0.95, 0.95), (1., 1.)] {
        let reference = cuda.sweep::<false>(gamma, lambda, 0).unwrap().into_vec();
        let actual = cuda.run(gamma, lambda).unwrap();
        assert_eq!(actual, reference);
        for (a, b) in actual.iter().zip(batch.run(gamma, lambda).unwrap()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
    assert!(cuda.guesses.is_some());
    assert_eq!(prediction_tile::<false>(4097, 9, 1.), None);
    assert_eq!(prediction_tile::<false>(4097, 9, 0.97 * 0.85), Some(256));
    assert_eq!(
        cuda.verify::<false, false>(0.75, 0.5, 128)
            .unwrap()
            .into_vec(),
        cuda.sweep::<false>(0.75, 0.5, 0).unwrap().into_vec()
    );
    assert_eq!(cuda.run(f64::NAN, 1.), Err(Error::Config));
}

#[test]
fn overlapping_predictions_match_serial_and_cache_the_output_stride() {
    let factor = 0.97 * 0.85;
    assert_eq!(prediction_tile::<false>(1024, 128, factor), Some(256));
    assert_eq!(prediction_tile::<false>(1023, 128, factor), None);
    assert_eq!(prediction_tile::<false>(1024, 129, factor), None);
    assert_eq!(prediction_tile::<false>(1024, 128, 1.), None);
    assert_eq!(prediction_tile::<true>(1024, 128, factor), None);
    // The prediction horizon can span several output tiles. Reusing
    // this plan requires the stride that indexes the verified heads.
    for (lanes, steps, stride) in [
        (128, 1024, 64),
        (67, 1025, 64),
        (1, 1111, 64),
        (128, 2048, 128),
        (128, 4096, 256),
    ] {
        let mut gpu = data(lanes, steps, usize::MAX).cuda(0);
        for (g, l) in [(0.97, 0.85), (0.97, 0.85), (0.7, 0.8), (1., 1.)] {
            let reference = gpu.sweep::<false>(g, l, 0).unwrap();
            assert_eq!(gpu.read(g, l).unwrap().as_slice(), reference.as_slice());
            if let Some(horizon) = prediction_tile::<false>(steps, lanes, g * l) {
                let width = stride.min(horizon);
                assert_eq!(gpu.predicted, Some((g, l, width, false)));
                assert_eq!(
                    gpu.verify::<false, false>(g, l, horizon)
                        .unwrap()
                        .as_slice(),
                    reference.as_slice()
                );
            }
        }
        assert!(gpu.guesses.is_some());
    }
}

#[test]
fn a_tiny_nonzero_tail_rejects_the_prediction_without_a_tolerance() {
    let n = 2048;
    let mut r = vec![0.; n];
    r[n - 1] = 1.;
    let zeros = vec![0.; n];
    let ones = vec![1.; n];
    let batch =
        TraceBatch::from_columns(1, &r, &ones, &zeros, &zeros[1..], &ones[1..], None).unwrap();
    let mut cuda = batch.cuda(0);
    assert!(!cuda.split);
    let parameters = (0.97, 0.85);
    let (gamma, lambda) = parameters;
    let serial = cuda.sweep::<false>(gamma, lambda, 0).unwrap().into_vec();
    assert!(0. < serial[0] && serial[0] < 1e-150);
    assert!(matches!(
        cuda.verify::<false, false>(gamma, lambda, 256),
        Err(Error::Numerical { .. })
    ));
    assert_eq!(cuda.run(gamma, lambda).unwrap(), serial);
    // The same previously rejected heads now pass without a repair.
    assert_eq!(
        cuda.verify::<false, false>(gamma, lambda, 256)
            .unwrap()
            .as_slice(),
        serial
    );
    assert_eq!(cuda.run(gamma, lambda).unwrap(), serial);
    assert_eq!(cuda.run(1., 1.).unwrap(), ones);
}

#[test]
#[ignore = "timing sweep on a dedicated CUDA device"]
fn compare_unbroken_lanes() {
    for (lanes, steps) in [
        (1, 2048),
        (4, 32768),
        (15, 8193),
        (32, 4096),
        (64, 2048),
        (128, 1024),
        (67, 1025),
        (1, 1024),
    ] {
        let batch = data(lanes, steps, usize::MAX);
        let mut gpu = batch.cuda(0);
        for (gamma, lambda) in [(0.97, 0.85), (0.95, 0.95), (1., 1.)] {
            let cpu = batch.run(gamma, lambda).unwrap();
            let reference = gpu.sweep::<false>(gamma, lambda, 0).unwrap().into_vec();
            for (a, b) in reference.iter().zip(cpu) {
                assert!((a - b).abs() < 1e-12);
            }
            let mut times: [Vec<f64>; 2] = Default::default();
            for round in 0..=14 {
                for index in 0..2 {
                    let k = (round + index) % 2;
                    let start = Instant::now();
                    let result = if k == 0 {
                        gpu.sweep::<false>(gamma, lambda, 0).unwrap().into_vec()
                    } else {
                        gpu.run(gamma, lambda).unwrap()
                    };
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    if round > 0 {
                        times[k].push(ms);
                    }
                    assert_eq!(result, reference);
                }
            }
            let medians = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                (v[6] + v[7]) / 2.
            });
            let width = prediction_tile::<false>(steps, lanes, gamma * lambda);
            println!(
                "Unbroken {lanes}x{steps} {gamma} {lambda} width {width:?} serial/auto {medians:.4?}"
            );
        }
    }
}

#[test]
fn earlier_host_transfers_are_independent_of_the_last_scan() {
    let batch = data(5, 513, 7);
    let mut gpu = batch.cuda(0);
    let first = gpu.read(0.5, 0.25).unwrap();
    let last = gpu.read(1., 0.).unwrap();
    drop(gpu);
    assert_eq!(first.as_slice(), batch.run(0.5, 0.25).unwrap());
    assert_eq!(last.as_slice(), batch.run(1., 0.).unwrap());
}

#[test]
fn a_matching_high_word_cannot_hide_an_incorrect_boundary_correction() {
    let n = 2048;
    let m = 2f64.powi(54);
    let width = 128;
    assert_eq!(prediction_tile::<true>(n, 1, 0.5), Some(width));
    let mut r = vec![0.; n];
    r[width - 1] = -m * 0.5;
    r[width] = m;
    r[2 * width] = 2f64.powi(128);
    let d = vec![1.; n];
    let zeros = vec![0.; n];
    for batch in [
        TraceBatch::from_edge_columns(1, &r, &d, |x| *x).unwrap(),
        TraceBatch::from_columns(1, &r, &d, &zeros, &zeros[1..], &d[1..], None).unwrap(),
    ] {
        let mut cuda = batch.cuda(0);
        // At step 128 the tile predicts m. The complete value m+1 has the same high word.
        let full = batch.run_compensated(0.5, 1.).unwrap();
        assert_eq!(full[width], m);
        assert_eq!(full[width - 1], 0.5);
        assert!(
            matches!(cuda.verify::<true, false>(0.5,1.,width),Err(Error::Numerical { row }) if row == width)
        );
        assert_eq!(cuda.run_compensated(0.5, 1.).unwrap(), full);
        assert_eq!(
            cuda.verify::<true, false>(0.5, 1., width)
                .unwrap()
                .as_slice(),
            full
        );
        assert_eq!(cuda.run(0.5, 1.).unwrap()[width - 1], 0.);
        assert_eq!(cuda.run_compensated(0.5, 1.).unwrap(), full);
    }
}

#[test]
fn switching_precision_rebuilds_the_right_heads_and_preserves_previous_results() {
    let batch = data(7, 4099, usize::MAX);
    let mut gpu = batch.cuda(0);
    let first = gpu.read_compensated(0.97, 0.85).unwrap();
    for (gamma, lambda) in [(0.97, 0.85), (0.75, 0.5), (0.99, 0.8), (0.97, 0.85)] {
        for _ in 0..2 {
            let serial = gpu.sweep::<true>(gamma, lambda, 0).unwrap().into_vec();
            assert_eq!(gpu.run_compensated(gamma, lambda).unwrap(), serial);
        }
        let serial = gpu.sweep::<false>(gamma, lambda, 0).unwrap().into_vec();
        assert_eq!(gpu.run(gamma, lambda).unwrap(), serial);
    }
    assert_eq!(
        first.as_slice(),
        gpu.sweep::<true>(0.97, 0.85, 0).unwrap().as_slice()
    );
}

#[test]
#[ignore = "paired timings on a dedicated CUDA device"]
fn compare_compensated_schedules() {
    for (lanes, steps) in [(8, 8192), (128, 2048)] {
        let len = lanes * steps;
        for gap in [23, usize::MAX] {
            let full = data(lanes, steps, gap);
            let d = (0..len)
                .map(|i| f64::from(!((i % lanes) * steps + i / lanes + 1).is_multiple_of(gap)))
                .collect::<Vec<_>>();
            let edges =
                TraceBatch::from_edge_columns(lanes, &full.data[..len], &d, |v| *v).unwrap();
            for batch in [full, edges] {
                let mut gpu = batch.cuda(0);
                let (gamma, lambda) = (0.97, 0.85);
                let serial = gpu.sweep::<true>(gamma, lambda, 0).unwrap();
                for (a, b) in serial
                    .as_slice()
                    .iter()
                    .zip(batch.run_compensated(gamma, lambda).unwrap())
                {
                    assert!((a - b).abs() < 1e-12);
                }
                let mut times: [Vec<f64>; 3] = Default::default();
                for round in 0..24 {
                    for index in 0..3 {
                        let k = (round + index) % 3;
                        if k == 1 {
                            gpu.predicted = None;
                        }
                        let start = Instant::now();
                        let actual = if k == 0 {
                            gpu.sweep::<true>(gamma, lambda, 0).unwrap()
                        } else {
                            gpu.read_compensated(gamma, lambda).unwrap()
                        };
                        let elapsed = start.elapsed().as_secs_f64() * 1e3;
                        if round >= 3 {
                            times[k].push(elapsed);
                        }
                        assert_eq!(actual.as_slice(), serial.as_slice());
                    }
                }
                let medians = times.map(|mut t| {
                    t.sort_by(f64::total_cmp);
                    t[t.len() / 2]
                });
                println!(
                    "Paired {steps}x{lanes} edges={} split={} serial/rebuild/repeat {medians:.4?}",
                    gpu.planes == 2,
                    gpu.split
                );
            }
        }
    }
}

#[test]
fn pooled_columns_reuse_the_payload_but_never_an_old_tail() {
    use crate::{TraceColumns, cuda::RootStaging};
    let pool = RootStaging::with_capacity(0, 8 << 20, 2);
    let n = 32768;
    let mut earlier = Vec::new();
    for (trial, lanes) in [1, 128, 16384, 32, 32768, 1024].into_iter().enumerate() {
        let r = vec![trial as f32; n];
        let d = vec![1f32; n];
        let v = vec![0.5f32; n];
        let q = vec![if trial == 1 { 0.5 } else { 0.25 }; n - lanes];
        let pi = vec![0.25; n - lanes];
        let mu = vec![0.5; n - lanes];
        let inputs = TraceColumns {
            lanes,
            rewards: &r,
            discounts: &d,
            values: &v,
            q: &q,
            target: &pi,
            behavior: (trial % 2 == 0).then_some(mu.as_slice()),
        };
        let number = |x: &f32| f64::from(*x);
        let transfer = pool.traces(inputs, number).unwrap();
        let cpu = inputs.prepare_with(number).unwrap();
        let mut gpu = transfer.upload().unwrap();
        assert_eq!(gpu.input_bytes(), cpu.input_bytes());
        let expected = cpu.run(1., 0.5).unwrap();
        assert_eq!(gpu.run(1., 0.5).unwrap(), expected);
        earlier.push((gpu, expected));
        assert!(pool.idle_bytes() <= 8 << 20);
    }
    drop(pool);
    for (mut batch, expected) in earlier {
        assert_eq!(batch.run(1., 0.5).unwrap(), expected);
    }
}

#[test]
fn repair_only_the_affected_lanes_and_reuse_the_corrected_heads() {
    // Cross the block boundary. All but three lanes have constant
    // rewards. The remaining ones need the tail beyond the first tile.
    let (lanes, steps) = (67, 1025);
    let mut reward = vec![1.; steps * lanes];
    let discount = vec![1.; steps * lanes];
    for row in [0, 63, 66] {
        for time in 0..steps - 1 {
            reward[time * lanes + row] = 0.;
        }
    }
    let mut gpu = TraceBatch::from_edge_columns(lanes, &reward, &discount, |x| *x)
        .unwrap()
        .cuda(0);
    let reference = gpu.sweep::<false>(0.97, 0.85, 0).unwrap();
    assert!(matches!(
        gpu.verify::<false, false>(0.97, 0.85, 256),
        Err(Error::Numerical { .. })
    ));
    assert_eq!(
        gpu.read(0.97, 0.85).unwrap().as_slice(),
        reference.as_slice()
    );
    assert_eq!(
        gpu.verify::<false, false>(0.97, 0.85, 256)
            .unwrap()
            .as_slice(),
        reference.as_slice()
    );
}

#[test]
fn numerical_errors_after_a_repair_keep_the_serial_time_index() {
    let mut rewards = vec![0.; 3 * 1024];
    let mut discounts = vec![1.; rewards.len()];
    discounts[3 * 550 + 2] = 0.;
    rewards[3 * 551 + 2] = f64::MAX;
    rewards[3 * 552 + 2] = f64::MAX;
    let mut gpu = TraceBatch::from_edge_columns(3, &rewards, &discounts, |x| *x)
        .unwrap()
        .cuda(0);
    let expected = gpu.sweep::<false>(0.97, 0.85, 0).err().unwrap();
    assert_eq!(expected, Error::Numerical { row: 3 * 551 + 2 });
    assert_eq!(gpu.read(0.97, 0.85).err(), Some(expected));
    assert!(gpu.predicted.is_none());
}
